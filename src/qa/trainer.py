"""Huấn luyện và thẩm định mô hình đọc hiểu trích xuất XLM-RoBERTa-base / PhoBERT-base-v2 (T035).

Người sở hữu: Hà Huy Hưng

Đầu vào là các feature (cửa sổ trượt) do `src/qa/sliding_window.py` (T032) tạo, mỗi feature gồm:
    input_ids, attention_mask       : list[int] độ dài ≤ max_len
    start_positions, end_positions  : chỉ số token đầu/cuối của đáp án trong cửa sổ, (0, 0) nếu không có
    offset_mapping, example_id      : dùng ở bước thẩm định qua `src/qa/postprocess.py` (T034)

Mô hình là `AutoModelForQuestionAnswering`: một lớp tuyến tính trên trạng thái ẩn cuối cho ra hai vector logit
start, end có chiều [B, L]. Hàm mất mát (do Transformers tính khi truyền nhãn) là trung bình hai cross-entropy:

    L = ( CE(softmax(start), start_positions) + CE(softmax(end), end_positions) ) / 2

Câu hỏi không có đáp án được gán nhãn (0, 0) nên mô hình học đẩy logit của token <s> lên, đó chính là điểm
s_null mà bước hậu xử lý dùng để quyết định từ chối.

Vòng lặp:
- Cố định seed (`src.runtime.set_seed`) trước khi nạp mô hình để phần đầu QA khởi tạo giống nhau giữa các lần chạy;
  thứ tự feature mỗi epoch trộn bằng `random.Random(seed)`.
- Tích lũy gradient qua `gradient_accumulation_steps` microbatch; mỗi microbatch được nhân trọng số
  b / (tổng số mẫu của cửa sổ) để gradient là trung bình đúng theo mẫu, kể cả cửa sổ cuối thiếu microbatch.
- fp16 bằng `torch.amp.autocast` + `GradScaler` khi có GPU (T4 không hỗ trợ bfloat16); scheduler chỉ tăng khi
  optimizer thực sự cập nhật (dùng chung hai hàm đã kiểm thử của `src/retrieval/dpr_trainer.py`).
- Thẩm định sau mỗi `eval_steps` bước cập nhật và cuối mỗi epoch: dự đoán logit trên Val nội bộ, hậu xử lý, dò
  τ_null trên lưới rồi tính EM/F1 tại τ đó. Chỉ khi `metric_for_best_model` (F1 overall) tăng mới lưu checkpoint,
  nên thư mục checkpoint luôn chứa mô hình tốt nhất cùng τ_null tương ứng trong `qa_meta.json`.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.qa_metrics import evaluate_qa
from src.qa.postprocess import apply_null_threshold, postprocess_qa_predictions, search_null_threshold

QA_META_FILENAME = "qa_meta.json"
REQUIRED_META_KEYS: tuple[str, ...] = (
    "model_name",
    "word_segment",
    "max_len",
    "stride",
    "n_best_size",
    "max_answer_len",
    "null_threshold",
)
VALID_METRICS: frozenset[str] = frozenset({"f1", "em"})
# Logit gán cho vị trí đệm khi ghép các lô có độ dài khác nhau; đủ nhỏ để không lọt vào n_best_size.
LOGIT_PAD_VALUE = -1.0e4
LABEL_KEYS = ("start_positions", "end_positions")


def _positive_int(value: Any, name: str) -> int:
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} phải >= 1, nhận {value!r}")
    return number


@dataclass(frozen=True)
class QATrainingConfig:
    """Siêu tham số huấn luyện reader, đọc từ `configs/qa_{xlmr,phobert}.yaml`."""

    model_name: str
    word_segment: bool
    segmenter: str | None
    max_len: int
    stride: int
    n_best_size: int
    max_answer_len: int
    null_threshold_grid: tuple[float, ...]
    seed: int
    learning_rate: float
    num_train_epochs: int
    train_batch_size: int
    eval_batch_size: int
    grad_accum: int
    warmup_ratio: float
    weight_decay: float
    fp16: bool
    max_grad_norm: float
    logging_steps: int
    eval_steps: int
    metric_for_best_model: str
    checkpoint_dir: Path
    question_max_len: int = 64
    vncorenlp_dir: str | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> QATrainingConfig:
        """Đọc mục `model` và `training` của config; báo lỗi nếu lưới τ_null rỗng hoặc chỉ số chọn mô hình lạ."""
        model = config["model"]
        training = config["training"]
        grid = tuple(float(t) for t in model["null_threshold_grid"])
        if not grid:
            raise ValueError("model.null_threshold_grid rỗng")
        metric = str(training.get("metric_for_best_model", "f1")).lower()
        if metric not in VALID_METRICS:
            raise ValueError(f"metric_for_best_model phải thuộc {sorted(VALID_METRICS)}, nhận {metric!r}")
        return cls(
            model_name=str(model["model_name"]),
            word_segment=bool(model["word_segment"]),
            segmenter=model.get("segmenter"),
            max_len=_positive_int(model["max_len"], "model.max_len"),
            stride=_positive_int(model["stride"], "model.stride"),
            n_best_size=_positive_int(model["n_best_size"], "model.n_best_size"),
            max_answer_len=_positive_int(model["max_answer_len"], "model.max_answer_len"),
            null_threshold_grid=grid,
            seed=int(config["experiment"]["seed"]),
            learning_rate=float(training["learning_rate"]),
            num_train_epochs=_positive_int(training["num_train_epochs"], "training.num_train_epochs"),
            train_batch_size=_positive_int(
                training["per_device_train_batch_size"], "training.per_device_train_batch_size"
            ),
            eval_batch_size=_positive_int(
                training["per_device_eval_batch_size"], "training.per_device_eval_batch_size"
            ),
            grad_accum=_positive_int(
                training.get("gradient_accumulation_steps", 1), "training.gradient_accumulation_steps"
            ),
            warmup_ratio=float(training.get("warmup_ratio", 0.0)),
            weight_decay=float(training.get("weight_decay", 0.0)),
            fp16=bool(training.get("fp16", False)),
            max_grad_norm=float(training.get("max_grad_norm", 1.0)),
            logging_steps=_positive_int(training.get("logging_steps", 50), "training.logging_steps"),
            eval_steps=_positive_int(training["eval_steps"], "training.eval_steps"),
            metric_for_best_model=metric,
            checkpoint_dir=Path(config["reader"]["checkpoint_dir"]),
            question_max_len=_positive_int(model.get("question_max_len", 64), "model.question_max_len"),
            vncorenlp_dir=model.get("vncorenlp_dir"),
        )


def pad_feature_batch(
    features: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    *,
    pad_token_id: int,
    with_labels: bool = True,
) -> dict[str, list]:
    """Đệm các feature được chọn về độ dài dài nhất của lô (đệm động, ít tốn bộ nhớ hơn đệm cố định max_len).

    `input_ids` đệm bằng `pad_token_id`, `attention_mask` (và `token_type_ids` nếu có) đệm bằng 0.
    `with_labels=True` thì kèm `start_positions`, `end_positions`; thiếu nhãn báo `KeyError`.
    """
    chosen = [features[i] for i in indices]
    width = max(len(f["input_ids"]) for f in chosen)
    batch: dict[str, list] = {
        "input_ids": [list(f["input_ids"]) + [pad_token_id] * (width - len(f["input_ids"])) for f in chosen],
        "attention_mask": [
            list(f["attention_mask"]) + [0] * (width - len(f["attention_mask"])) for f in chosen
        ],
    }
    if all("token_type_ids" in f for f in chosen):
        batch["token_type_ids"] = [
            list(f["token_type_ids"]) + [0] * (width - len(f["token_type_ids"])) for f in chosen
        ]
    if with_labels:
        for key in LABEL_KEYS:
            batch[key] = [int(f[key]) for f in chosen]
    return batch


def stack_ragged_logits(chunks: Sequence[np.ndarray]) -> np.ndarray:
    """Ghép các mảng logit [B_k, L_k] thành [ΣB_k, max L_k], vị trí thiếu điền `LOGIT_PAD_VALUE`."""
    width = max(chunk.shape[1] for chunk in chunks)
    out = np.full((sum(chunk.shape[0] for chunk in chunks), width), LOGIT_PAD_VALUE, dtype=np.float32)
    row = 0
    for chunk in chunks:
        out[row : row + chunk.shape[0], : chunk.shape[1]] = chunk
        row += chunk.shape[0]
    return out


def evaluate_span_logits(
    features: Sequence[Mapping[str, Any]],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    *,
    contexts: Mapping[str, str],
    samples: Sequence[Mapping[str, Any]],
    grid: Sequence[float],
    n_best_size: int,
    max_answer_len: int,
    metric: str = "f1",
) -> dict[str, float]:
    """Hậu xử lý logit Val, dò τ_null trên lưới rồi báo EM/F1 (overall, HasAns, NoAns) tại τ tốt nhất."""
    predictions = postprocess_qa_predictions(
        features, start_logits, end_logits, contexts, n_best_size=n_best_size, max_answer_len=max_answer_len
    )
    tau, _ = search_null_threshold(predictions, samples, grid, metric=metric)
    scores = evaluate_qa(apply_null_threshold(predictions, tau), samples)
    return {
        "null_threshold": tau,
        "em": scores["overall"]["em"],
        "f1": scores["overall"]["f1"],
        "count": scores["overall"]["count"],
        "has_ans_em": scores["has_ans"]["em"],
        "has_ans_f1": scores["has_ans"]["f1"],
        "has_ans_count": scores["has_ans"]["count"],
        "no_ans_em": scores["no_ans"]["em"],
        "no_ans_f1": scores["no_ans"]["f1"],
        "no_ans_count": scores["no_ans"]["count"],
    }


def _check_meta(meta: Mapping[str, Any], source: str) -> None:
    missing = [key for key in REQUIRED_META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{source} thiếu khóa {missing}")


def save_qa_checkpoint(checkpoint_dir: str | Path, *, model: Any, tokenizer: Any, meta: Mapping[str, Any]) -> Path:
    """Lưu mô hình, tokenizer và `qa_meta.json` (gồm τ_null) theo kiểu ghi tạm rồi hoán đổi.

    Ghi vào thư mục tạm cạnh `checkpoint_dir`, kiểm tra đủ tệp, rồi mới thay bản cũ. Lỗi giữa chừng thì bản cũ
    vẫn còn nguyên, nên phiên Kaggle bị ngắt lúc đang lưu cũng không làm hỏng checkpoint tốt nhất trước đó.
    """
    _check_meta(meta, "meta checkpoint")
    root = Path(checkpoint_dir).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    suffix = uuid.uuid4().hex[:8]
    staging = root.parent / f".{root.name}.staging_{suffix}"
    backup = root.parent / f".{root.name}.backup_{suffix}"
    try:
        staging.mkdir()
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        (staging / QA_META_FILENAME).write_text(
            json.dumps(dict(meta), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if not (staging / "config.json").is_file():
            raise OSError(f"Mô hình không ghi config.json vào {staging}")

        had_existing = root.exists()
        if had_existing:
            shutil.move(str(root), str(backup))
        try:
            shutil.move(str(staging), str(root))
        except Exception:
            if had_existing and backup.exists() and not root.exists():
                shutil.move(str(backup), str(root))
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return root


def load_qa_meta(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Đọc `qa_meta.json` của checkpoint reader (T038 dùng để dựng lại cửa sổ trượt và τ_null)."""
    path = Path(checkpoint_dir) / QA_META_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    _check_meta(meta, str(path))
    return meta


def _check_val_inputs(
    val_features: Sequence[Mapping[str, Any]],
    val_contexts: Mapping[str, str],
    val_samples: Sequence[Mapping[str, Any]],
) -> None:
    feature_qids = {str(f["example_id"]) for f in val_features}
    sample_qids = {str(s["qid"]) for s in val_samples}
    if sample_qids - feature_qids:
        raise ValueError(f"{len(sample_qids - feature_qids)} câu hỏi Val không có feature nào")
    if feature_qids - set(val_contexts):
        raise ValueError(f"{len(feature_qids - set(val_contexts))} câu hỏi Val thiếu ngữ cảnh gốc")


def _predict_logits(
    model: Any, features: Sequence[Mapping[str, Any]], *, batch_size: int, pad_token_id: int, device: Any, use_amp: bool
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    with torch.no_grad():
        for begin in range(0, len(features), batch_size):
            indices = range(begin, min(begin + batch_size, len(features)))
            batch = pad_feature_batch(features, indices, pad_token_id=pad_token_id, with_labels=False)
            inputs = {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**inputs)
            starts.append(out.start_logits.float().cpu().numpy())
            ends.append(out.end_logits.float().cpu().numpy())
    model.train()
    return stack_ragged_logits(starts), stack_ragged_logits(ends)


def train_extractive_qa(
    config: Mapping[str, Any],
    *,
    train_features: Sequence[Mapping[str, Any]],
    val_features: Sequence[Mapping[str, Any]],
    val_contexts: Mapping[str, str],
    val_samples: Sequence[Mapping[str, Any]],
    model: Any | None = None,
    tokenizer: Any | None = None,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Huấn luyện reader trên `train_features`, chọn checkpoint tốt nhất theo F1 trên Val nội bộ.

    Args:
        config: cấu hình `configs/qa_{xlmr,phobert}.yaml` (đã áp `--override`).
        train_features: feature có nhãn của tập Train (đã loại các bài viết Val/Test).
        val_features: feature của Val nội bộ, có `offset_mapping` và `example_id`.
        val_contexts: `qid -> ngữ cảnh gốc` của Val, để cắt chuỗi đáp án.
        val_samples: mẫu Val (`qid`, `answers`, `is_impossible`) để chấm EM/F1.
        model, tokenizer: truyền sẵn (kiểm thử); bỏ trống thì nạp `model.model_name` từ Hugging Face.
        wandb_run: phiên W&B (hoặc None) để ghi `train/*` và `val/*`.

    Returns:
        Thống kê: `best_metric`, `best_step`, `null_threshold`, `history` (mỗi lần thẩm định),
        `epoch_losses`, `global_steps`, `skipped_amp_steps`, `peak_vram_gb`, `checkpoint_dir`.
    """
    import torch
    from torch.optim import AdamW
    from transformers import get_linear_schedule_with_warmup

    from src.retrieval.dpr_trainer import build_accumulation_windows, step_optimizer_and_scheduler_amp
    from src.runtime import set_seed

    cfg = QATrainingConfig.from_config(config)
    if not train_features:
        raise ValueError("train_features rỗng")
    for key in LABEL_KEYS:
        if key not in train_features[0]:
            raise KeyError(f"Feature huấn luyện thiếu nhãn {key!r}")
    _check_val_inputs(val_features, val_contexts, val_samples)

    set_seed(cfg.seed)
    if model is None:
        from transformers import AutoModelForQuestionAnswering

        model = AutoModelForQuestionAnswering.from_pretrained(cfg.model_name)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.fp16 and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.to(device)
    model.train()

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = AdamW(
        [
            {"params": [p for n, p in named if not n.endswith(no_decay)], "weight_decay": cfg.weight_decay},
            {"params": [p for n, p in named if n.endswith(no_decay)], "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
    )
    params = [p for _, p in named]
    microbatches_per_epoch = math.ceil(len(train_features) / cfg.train_batch_size)
    total_steps = math.ceil(microbatches_per_epoch / cfg.grad_accum) * cfg.num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg.warmup_ratio), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(cfg.seed)
    history: list[dict[str, Any]] = []
    epoch_losses: list[float] = []
    best: dict[str, Any] | None = None
    global_step = 0
    skipped_amp_steps = 0

    def _evaluate(epoch: int) -> None:
        nonlocal best
        start, end = _predict_logits(
            model, val_features, batch_size=cfg.eval_batch_size, pad_token_id=pad_token_id,
            device=device, use_amp=use_amp,
        )
        report = evaluate_span_logits(
            val_features, start, end, contexts=val_contexts, samples=val_samples,
            grid=cfg.null_threshold_grid, n_best_size=cfg.n_best_size, max_answer_len=cfg.max_answer_len,
            metric=cfg.metric_for_best_model,
        )
        entry = {"step": global_step, "epoch": epoch, **report}
        history.append(entry)
        if wandb_run is not None:
            wandb_run.log({f"val/{k}": v for k, v in report.items()} | {"train/step": global_step})
        score = report[cfg.metric_for_best_model]
        if best is None or score > best[cfg.metric_for_best_model]:
            best = entry
            save_qa_checkpoint(
                cfg.checkpoint_dir,
                model=model,
                tokenizer=tokenizer,
                meta={
                    "model_name": cfg.model_name,
                    "word_segment": cfg.word_segment,
                    "segmenter": cfg.segmenter,
                    "vncorenlp_dir": cfg.vncorenlp_dir,
                    "question_max_len": cfg.question_max_len,
                    "max_len": cfg.max_len,
                    "stride": cfg.stride,
                    "n_best_size": cfg.n_best_size,
                    "max_answer_len": cfg.max_answer_len,
                    "null_threshold": report["null_threshold"],
                    "metric_for_best_model": cfg.metric_for_best_model,
                    "best_metric": score,
                    "global_step": global_step,
                    "epoch": epoch,
                    "seed": cfg.seed,
                    "val": report,
                },
            )

    for epoch in range(1, cfg.num_train_epochs + 1):
        order = list(range(len(train_features)))
        rng.shuffle(order)
        windows = build_accumulation_windows(order, batch_size=cfg.train_batch_size, grad_accum=cfg.grad_accum)
        optimizer.zero_grad(set_to_none=True)
        loss_sum, sample_count = 0.0, 0
        last_eval_step = -1

        for window in windows:
            window_size = sum(len(mb) for mb in window)
            window_loss = 0.0
            for indices in window:
                batch = pad_feature_batch(train_features, indices, pad_token_id=pad_token_id)
                inputs = {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = model(**inputs).loss
                weight = len(indices) / window_size
                scaler.scale(loss * weight).backward()
                value = float(loss.item())
                window_loss += value * weight
                loss_sum += value * len(indices)
                sample_count += len(indices)

            stepped = step_optimizer_and_scheduler_amp(
                optimizer=optimizer, scheduler=scheduler, scaler=scaler, params=params,
                max_grad_norm=cfg.max_grad_norm, use_amp=use_amp,
            )
            if not stepped:
                skipped_amp_steps += 1
                continue
            global_step += 1
            if wandb_run is not None and global_step % cfg.logging_steps == 0:
                wandb_run.log({"train/loss": window_loss, "train/lr": float(scheduler.get_last_lr()[0]),
                               "train/epoch": epoch, "train/step": global_step})
            if global_step % cfg.eval_steps == 0:
                _evaluate(epoch)
                last_eval_step = global_step

        epoch_losses.append(loss_sum / max(1, sample_count))
        if wandb_run is not None:
            wandb_run.log({"train/epoch_loss": epoch_losses[-1], "train/epoch": epoch})
        if last_eval_step != global_step:
            _evaluate(epoch)

    assert best is not None  # mỗi epoch kết thúc bằng một lần thẩm định
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / 1024**3, 3) if device.type == "cuda" else 0.0
    )
    return {
        "checkpoint_dir": str(cfg.checkpoint_dir),
        "best_metric": best[cfg.metric_for_best_model],
        "best_step": best["step"],
        "null_threshold": best["null_threshold"],
        "history": history,
        "epoch_losses": epoch_losses,
        "global_steps": global_step,
        "skipped_amp_steps": skipped_amp_steps,
        "peak_vram_gb": peak_vram_gb,
    }
