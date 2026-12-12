"""Huấn luyện reader Extractive QA (XLM-R / PhoBERT) và hiệu chỉnh ngưỡng no-answer τ_null trên Val nội bộ (T037).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo (cần `data/raw/viquad/` của `scripts/download_data.py --only viquad` và `data/splits/`):

    # Chạy thử vài phút để kiểm tra luồng (ít câu, một epoch, không ghi W&B)
    python scripts/train_qa.py --config configs/qa_phobert.yaml --limit-train 500 --limit-val 200 \
        --override training.num_train_epochs=1 training.eval_steps=20 wandb.enabled=false
    # Huấn luyện đầy đủ trên 1 GPU T4 (Kaggle): mô hình chính và baseline đa ngôn ngữ
    python scripts/train_qa.py --config configs/qa_phobert.yaml
    python scripts/train_qa.py --config configs/qa_xlmr.yaml
    # Trên Kaggle ghi checkpoint ra /kaggle/working để tải về
    python scripts/train_qa.py --config configs/qa_phobert.yaml --override reader.checkpoint_dir=/kaggle/working/qa-phobert

Luồng:

1. Kiểm tra cấu hình **trước** khi nạp dữ liệu: cửa sổ `max_len` không vượt số vị trí của mô hình (RoBERTa dành
   2 vị trí cho đệm, nên PhoBERT với 258 vị trí chỉ nhận `max_len ≤ 256`), và với PhoBERT bộ tách từ thật sự tách
   (thiếu cả `py_vncorenlp` lẫn `underthesea` thì `segment_vietnamese_words` trả nguyên văn, mô hình sẽ học trên văn
   bản sai định dạng mà không báo lỗi).
2. Nạp Train / Val nội bộ bằng bộ nạp chống rò rỉ của T033 (`src/qa/data_utils.py`); Val đọc từ
   `data/splits/wiki_val_titles.txt`, Test (validation gốc) không dùng ở đây.
3. Tạo feature cửa sổ trượt có nhãn span bằng T032 (`src/qa/sliding_window.py`), mỗi đoạn văn mã hóa một lần.
   Thống kê căn nhãn (`ok`, `relocated`, `*_mid_word`, `unaligned`, `no_answer`) được in ra và ghi lại.
4. `train_extractive_qa` (T035): sau mỗi `eval_steps` bước và cuối mỗi epoch, hậu xử lý logit Val, dò τ_null trên
   `model.null_threshold_grid` (chọn τ cho F1 overall cao nhất), và chỉ lưu checkpoint khi F1 tăng. Vì vậy
   `qa_meta.json` trong checkpoint luôn chứa τ_null đã hiệu chỉnh của đúng mô hình tốt nhất, cùng cửa sổ trượt
   và cách tách từ để `scripts/eval_qa.py` / `ExtractiveReader.from_pretrained` dựng lại y hệt.
5. Ghi `<experiment.output_dir>/train_summary.json`: τ_null, F1 tốt nhất, lịch sử thẩm định, số feature, thống kê
   căn nhãn, báo cáo chia tập và W&B run ID. τ_null rơi đúng mép lưới thì in cảnh báo và đặt
   `null_threshold_at_grid_edge = true`: τ tốt nhất có thể nằm ngoài lưới, nên mở rộng lưới.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.qa.trainer as trainer_mod  # noqa: E402  (tra train_extractive_qa lúc chạy để kiểm thử thay được)
from src.qa import data_utils, encoding  # noqa: E402
from src.qa import sliding_window as sw  # noqa: E402
from src.qa.reader import check_segmenter  # noqa: E402
from src.runtime import init_wandb, load_config, set_seed  # noqa: E402

# Họ RoBERTa đánh số vị trí từ padding_idx + 1 = 2, nên dùng được max_position_embeddings − 2 vị trí.
ROBERTA_FAMILY = frozenset({"roberta", "xlm-roberta", "camembert", "phobert"})


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- kiểm tra trước khi nạp dữ liệu
def check_max_len(max_len: int, backbone_config: Any) -> None:
    """Báo lỗi nếu cửa sổ dài hơn số vị trí mô hình dùng được (RoBERTa: `max_position_embeddings − 2`).

    Raises:
        ValueError: `max_len` vượt giới hạn; nếu chạy tiếp, lỗi chỉ hiện ra giữa lúc huấn luyện trên GPU.
    """
    positions = int(backbone_config.max_position_embeddings)
    usable = positions - 2 if str(backbone_config.model_type) in ROBERTA_FAMILY else positions
    if int(max_len) > usable:
        raise ValueError(f"model.max_len={max_len} vượt {usable} vị trí dùng được của mô hình "
                         f"({backbone_config.model_type}, max_position_embeddings={positions})")


# ---------------------------------------------------------------- nạp dữ liệu và mô hình (thay được khi kiểm thử)
def load_splits(config: Mapping[str, Any]) -> data_utils.QADataSplits:
    """Train / Val nội bộ / Test theo khối `data` của config, bằng bộ nạp chống rò rỉ của T033."""
    return data_utils.load_viquad_splits(config["data"], seed=int(config["experiment"]["seed"]),
                                         val_ratio=float(config["data"].get("val_ratio", 0.10)), root=ROOT)


def load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def load_backbone_config(model_name: str) -> Any:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_name)


def limit_samples(samples: Sequence[Mapping[str, Any]], n: int | None) -> list[dict[str, Any]]:
    """N mẫu đầu (giữ thứ tự tệp, nên các câu cùng bài viết đi cùng nhau); None hoặc 0 thì giữ cả."""
    return [dict(s) for s in (samples[:n] if n else samples)]


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/qa_phobert.yaml",
                        help="configs/qa_phobert.yaml (mô hình chính) hoặc configs/qa_xlmr.yaml (baseline)")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--limit-train", type=int, help="Chỉ dùng N câu Train đầu tiên (chạy thử)")
    parser.add_argument("--limit-val", type=int, help="Chỉ dùng N câu Val đầu tiên (chạy thử)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(_resolve(args.config), args.override)
    config["reader"]["checkpoint_dir"] = str(_resolve(config["reader"]["checkpoint_dir"]))
    cfg = trainer_mod.QATrainingConfig.from_config(config)       # siêu tham số sai báo lỗi ngay
    set_seed(cfg.seed)

    check_max_len(cfg.max_len, load_backbone_config(cfg.model_name))
    segmenter = encoding.make_segmenter(cfg.word_segment, cfg.segmenter or "auto", cfg.vncorenlp_dir)
    check_segmenter(segmenter)

    splits = load_splits(config)
    train = limit_samples(splits.train, args.limit_train)
    val = limit_samples(splits.val, args.limit_val)
    print(f"[train_qa] {config['experiment']['name']}: Train {len(train)}/{len(splits.train)} câu, "
          f"Val {len(val)}/{len(splits.val)} câu (Val: {splits.report.get('val_titles_source')})")

    tokenizer = load_tokenizer(cfg.model_name)
    encoder = encoding.make_encoder(tokenizer)
    layout = encoding.layout_from_tokenizer(tokenizer)
    window = {"max_len": cfg.max_len, "stride": cfg.stride, "segmenter": segmenter,
              "question_max_len": cfg.question_max_len}
    train_features, _, train_stats = sw.build_dataset_features(train, encoder, layout, **window)
    val_features, val_contexts, val_stats = sw.build_dataset_features(val, encoder, layout, **window)
    print(f"[train_qa] feature: Train {len(train_features)}, Val {len(val_features)} "
          f"(max_len {cfg.max_len}, stride {cfg.stride}); căn nhãn Train {dict(train_stats)}")

    run = init_wandb(config, run_name=f"train-{config['experiment']['name']}", tags=["train-qa", cfg.model_name])
    result = trainer_mod.train_extractive_qa(
        config, train_features=train_features, val_features=val_features, val_contexts=val_contexts,
        val_samples=val, tokenizer=tokenizer, wandb_run=run,
    )

    grid = sorted(cfg.null_threshold_grid)
    at_edge = float(result["null_threshold"]) in (grid[0], grid[-1])
    if at_edge:
        print(f"[train_qa] CẢNH BÁO: τ_null = {result['null_threshold']} nằm ở mép lưới [{grid[0]}, {grid[-1]}]; "
              "τ tốt nhất có thể nằm ngoài lưới, nên mở rộng model.null_threshold_grid rồi chấm lại Val")
    summary = {
        "experiment": config["experiment"]["name"],
        "model_name": cfg.model_name,
        "word_segment": cfg.word_segment,
        "max_len": cfg.max_len,
        "stride": cfg.stride,
        "null_threshold": result["null_threshold"],
        "null_threshold_at_grid_edge": at_edge,
        "best_metric": result["best_metric"],
        "metric_for_best_model": cfg.metric_for_best_model,
        "checkpoint_dir": result["checkpoint_dir"],
        "splits": {**splits.report, "used_train": len(train), "used_val": len(val)},
        "num_features": {"train": len(train_features), "val": len(val_features)},
        "alignment": {"train": dict(Counter(train_stats)), "val": dict(Counter(val_stats))},
        "training": result,
        "wandb_run_id": getattr(run, "id", None),
    }
    out_dir = _resolve(config["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    if run is not None:
        run.summary.update({"best_val_f1": result["best_metric"], "null_threshold": result["null_threshold"]})
        run.finish()
    print(f"[train_qa] F1 Val tốt nhất {result['best_metric']:.4f} tại bước {result['best_step']}, "
          f"τ_null = {result['null_threshold']}; checkpoint {result['checkpoint_dir']}, "
          f"tóm tắt {out_dir / 'train_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
