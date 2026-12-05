"""Tinh chỉnh QLoRA cho Qwen3-4B trên 1 GPU Tesla T4 15 GB (T046).

Người sở hữu: Hà Huy Hưng

Ba kỹ thuật tiết kiệm bộ nhớ (dùng thư viện, không tự cài):

1. Lượng tử hóa 4-bit NF4 + double quantization (`bitsandbytes`). Trọng số gốc bị đóng băng, lưu 4-bit.
   NF4 đặt 16 mức lượng tử theo phân vị của phân phối chuẩn, hợp với trọng số mạng nơ-ron vốn gần
   phân phối chuẩn. Double quantization lượng tử hóa tiếp hằng số scale của từng khối trọng số
   (tiết kiệm thêm khoảng 0,37 bit mỗi tham số theo bài QLoRA). Khi nhân ma trận, trọng số được giải nén
   về `bnb_4bit_compute_dtype = float16` (T4 không hỗ trợ bfloat16).
2. LoRA (`peft`): mỗi lớp chiếu attention được cộng thêm W' = W + (alpha / r) * B @ A, chỉ A và B được
   huấn luyện. B khởi tạo bằng 0 nên lúc đầu mô hình giữ nguyên hành vi pretrained.
3. Gradient checkpointing (tính lại activation khi backward thay vì lưu) + optimizer `paged_adamw_8bit`
   (trạng thái Adam 8-bit, phân trang sang RAM CPU khi VRAM tăng đột biến).

Phần tự cài: mặt nạ nhãn (loss masking), xem `mask_prompt_labels` và `tokenize_record`.

    chuỗi đầy đủ = render(system, user, assistant)             ← token đưa vào mô hình
    chuỗi prompt = render(system, user) + mở đầu lượt assistant ← phần mô hình chỉ đọc, không học
    labels       = input_ids, nhưng gán -100 cho len(prompt) token đầu

`torch.nn.CrossEntropyLoss` mặc định `ignore_index = -100`: vị trí mang nhãn này không góp vào loss và
không sinh gradient. Như vậy mô hình chỉ học sinh câu trả lời (gồm cả token kết thúc `<|im_end|>`, nhờ đó
học được khi nào dừng), không phải học chép lại system prompt và tài liệu, vốn dài gấp nhiều lần câu trả lời.

Lưu ý: mô hình causal LM của `transformers` tự dịch nhãn một vị trí bên trong (logit ở vị trí t so với
nhãn ở vị trí t + 1), nên ở đây `labels` có cùng độ dài với `input_ids` và không dịch thủ công.

`torch`, `transformers`, `peft`, `bitsandbytes` chỉ được nạp bên trong hàm, để kiểm thử đơn vị chạy được
trên máy không có GPU.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.generation.prompts import PromptConfig, build_messages, render_prompt

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------- mặt nạ nhãn (tự cài)
def mask_prompt_labels(input_ids: Sequence[int], prompt_length: int) -> list[int]:
    """Sao chép `input_ids` làm nhãn rồi gán -100 cho `prompt_length` token đầu (phần prompt).

    >>> mask_prompt_labels([11, 12, 13, 14, 15], prompt_length=3)
    [-100, -100, -100, 14, 15]
    """
    if not 0 <= prompt_length <= len(input_ids):
        raise ValueError(f"prompt_length={prompt_length} nằm ngoài [0, {len(input_ids)}]")
    labels = list(input_ids)
    labels[:prompt_length] = [IGNORE_INDEX] * prompt_length
    return labels


def tokenize_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    prompt: PromptConfig,
    *,
    max_seq_len: int,
    enable_thinking: bool = False,
) -> dict[str, list[int]]:
    """Biến một `ContextualTrainingRecord` thành `input_ids`, `attention_mask`, `labels`.

    Hai kiểm tra bảo đảm mặt nạ đặt đúng chỗ:
    - Chuỗi prompt phải là tiền tố của chuỗi đầy đủ (đã kiểm với chat template của Qwen3-4B: khi tắt
      thinking, cả hai đều chứa khối `<think>` rỗng trước câu trả lời).
    - Sau khi tokenize, dãy token của prompt cũng phải là tiền tố của dãy token đầy đủ. Nếu tokenizer gộp
      token qua ranh giới thì `prompt_length` sẽ sai, nên báo lỗi thay vì âm thầm che lệch.
    """
    question, contexts = record["question"], record["contexts"]
    full_text = render_prompt(
        tokenizer,
        build_messages(question, contexts, prompt, target_response=record["target_response"]),
        enable_thinking=enable_thinking,
        add_generation_prompt=False,
    )
    prompt_text = render_prompt(
        tokenizer,
        build_messages(question, contexts, prompt),
        enable_thinking=enable_thinking,
        add_generation_prompt=True,
    )
    if not full_text.startswith(prompt_text):
        raise ValueError(f"{record.get('sample_id')}: chuỗi prompt không phải tiền tố của chuỗi đầy đủ")

    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{record.get('sample_id')}: token của prompt không khớp phần đầu chuỗi đầy đủ")
    if len(full_ids) > max_seq_len:
        # T045 đã bỏ bớt đoạn nhiễu cho vừa; tới đây vẫn dài là dữ liệu và config lệch nhau.
        raise ValueError(f"{record.get('sample_id')}: {len(full_ids)} token > max_seq_len={max_seq_len}")
    if len(full_ids) == len(prompt_ids):
        raise ValueError(f"{record.get('sample_id')}: không có token nào của câu trả lời để tính loss")

    return {
        "input_ids": list(full_ids),
        "attention_mask": [1] * len(full_ids),
        "labels": mask_prompt_labels(full_ids, len(prompt_ids)),
    }


def pad_batch(features: Sequence[Mapping[str, list[int]]], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Đệm bên phải cho bằng mẫu dài nhất: input bằng `pad_token_id`, attention 0, nhãn -100."""
    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = width - len(f["input_ids"])
        batch["input_ids"].append(list(f["input_ids"]) + [pad_token_id] * pad)
        batch["attention_mask"].append(list(f["attention_mask"]) + [0] * pad)
        batch["labels"].append(list(f["labels"]) + [IGNORE_INDEX] * pad)
    return batch


class CausalLMCollator:
    """Data collator cho `Trainer`: đệm bằng `pad_batch` rồi đổi sang tensor."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Mapping[str, list[int]]]) -> dict[str, Any]:
        import torch

        batch = pad_batch(features, self.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


# ---------------------------------------------------------------------------- mô hình
def build_quantization_config(config: Mapping[str, Any]) -> Any:
    """Tạo `BitsAndBytesConfig` từ khối `quantization` của YAML."""
    import torch
    from transformers import BitsAndBytesConfig

    q = config["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=bool(q["load_in_4bit"]),
        bnb_4bit_quant_type=str(q["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(q["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, str(q["bnb_4bit_compute_dtype"])),
    )


def load_quantized_model(config: Mapping[str, Any]) -> tuple[Any, Any]:
    """Nạp tokenizer và mô hình nền 4-bit. Dùng chung cho huấn luyện (T046) và suy luận (T047)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = str(config["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=build_quantization_config(config),
        # Ép toàn bộ lên GPU 0. Với Kaggle T4 x2, "auto" chia các lớp ra hai GPU: chậm hơn và Trainer
        # coi đó là song song mô hình. GPU 1 để trống cho retriever hoặc mô hình NLI.
        device_map={"": 0},
        dtype=getattr(torch, str(config["quantization"]["bnb_4bit_compute_dtype"])),
    )
    return model, tokenizer


def attach_lora(model: Any, config: Mapping[str, Any]) -> Any:
    """Chuẩn bị mô hình 4-bit để huấn luyện và gắn LoRA theo khối `lora` của YAML."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    use_gc = bool(config["training"]["gradient_checkpointing"])
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora = config["lora"]
    lora_config = LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["lora_alpha"]),
        lora_dropout=float(lora["lora_dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def count_parameters(model: Any) -> tuple[int, int]:
    """(số tham số huấn luyện, tổng số tham số). Với 4-bit, `numel` đếm theo phần tử đã đóng gói của
    bitsandbytes nên tổng có thể thấp hơn số tham số thật; số tham số LoRA thì chính xác."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def gradient_accumulation_for(per_device_batch: int, config_accumulation: int, n_gpu: int) -> tuple[int, int]:
    """Giữ batch hiệu dụng cố định khi số GPU thay đổi.

    Config ghi batch theo 1 GPU: batch hiệu dụng = per_device_batch * config_accumulation (1 * 16 = 16).
    Khi máy có nhiều GPU (Kaggle T4 x2), `Trainer` tính batch mỗi lượt của bộ nạp dữ liệu là
    per_device_batch * n_gpu (`TrainingArguments.train_batch_size`). Với mô hình 4-bit, `Trainer` lại không bọc
    DataParallel ("quantized models do not support DP"), nên cả lượt 2 mẫu đều chạy trên GPU 0, GPU 1 bỏ trống
    (lần chạy thử thứ hai đo `peak_vram_gb_gpu1 = 0`). Hệ quả: một bước tối ưu xử lý
    per_device_batch * n_gpu * accumulation mẫu; lần chạy thử đầu có batch thật là 2 * 16 = 32. Hàm này chia
    lại số bước tích lũy để batch hiệu dụng vẫn là 16 trên cả Kaggle lẫn Colab.

    Returns:
        (số bước tích lũy dùng thật, batch hiệu dụng).

    >>> gradient_accumulation_for(1, 16, n_gpu=2)
    (8, 16)
    """
    target = per_device_batch * config_accumulation
    per_step = per_device_batch * max(n_gpu, 1)
    if target % per_step:
        raise ValueError(
            f"Batch hiệu dụng {target} không chia hết cho {per_step} mẫu mỗi lượt ({max(n_gpu, 1)} GPU); "
            "sửa training.gradient_accumulation_steps"
        )
    return target // per_step, target


def _training_arguments(
    config: Mapping[str, Any],
    output_dir: str,
    has_eval: bool,
    report_to_wandb: bool,
    run_name: str,
    gradient_accumulation_steps: int,
) -> Any:
    """Tạo `TrainingArguments` từ khối `training` của YAML."""
    from transformers import TrainingArguments

    t = config["training"]
    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": float(t["num_train_epochs"]),
        "max_steps": int(t.get("max_steps", -1)),  # > 0 thì dừng sau số bước này (chạy thử đo tốc độ)
        "per_device_train_batch_size": int(t["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(t["per_device_train_batch_size"]),
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": float(t["learning_rate"]),
        "logging_steps": int(t["logging_steps"]),
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": int(t["eval_steps"]) if has_eval else None,
        "save_strategy": "steps",
        "save_steps": int(t.get("save_steps", t["eval_steps"])),
        "save_total_limit": t.get("save_total_limit"),
        "fp16": bool(t["fp16"]),
        "gradient_checkpointing": bool(t["gradient_checkpointing"]),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": str(t["optim"]),
        "seed": int(config["experiment"]["seed"]),
        "report_to": ["wandb"] if report_to_wandb else "none",
        "run_name": run_name,
        "remove_unused_columns": False,  # bản ghi đã tokenize sẵn, không có cột thừa
    }
    # transformers 5 bỏ `warmup_ratio`, thay bằng `warmup_steps` nhận số thực trong [0, 1).
    field_names = {f.name for f in dataclasses.fields(TrainingArguments)}
    warmup_key = "warmup_ratio" if "warmup_ratio" in field_names else "warmup_steps"
    kwargs[warmup_key] = float(t["warmup_ratio"])
    return TrainingArguments(**kwargs)


# ---------------------------------------------------------------------------- huấn luyện
def train_qlora(
    config: Mapping[str, Any],
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]] | None = None,
    *,
    run_name: str | None = None,
    resume_from_checkpoint: bool | str | None = None,
) -> dict[str, Any]:
    """Huấn luyện QLoRA và lưu adapter vào `lora.adapter_dir`.

    Seed được đặt ở script gọi (`scripts/train_qlora.py`) trước khi đọc dữ liệu.

    Args:
        run_name: tên run W&B; mặc định `experiment.name`.
        resume_from_checkpoint: `True` để chạy tiếp từ checkpoint mới nhất trong `adapter_dir`
            (khi phiên Kaggle/Colab bị ngắt), hoặc đường dẫn một checkpoint cụ thể.

    Returns:
        Tóm tắt: số mẫu, số tham số huấn luyện, VRAM đỉnh, loss cuối, đường dẫn adapter.
    """
    import torch
    from transformers import Trainer

    from src.runtime import init_wandb

    prompt = PromptConfig.from_config(config)
    max_seq_len = int(config["training"]["max_seq_len"])
    enable_thinking = bool(config.get("enable_thinking", False))
    adapter_dir = str(config["lora"]["adapter_dir"])

    run_name = run_name or str(config["experiment"]["name"])
    # init_wandb đã ghi toàn bộ config và mã commit git (Constitution III).
    run = init_wandb(config, run_name=run_name, tags=["qlora", str(config["base_model"])])

    model, tokenizer = load_quantized_model(config)
    model = attach_lora(model, config)
    model.print_trainable_parameters()
    trainable, total = count_parameters(model)

    def encode(records: Sequence[Mapping[str, Any]]) -> list[dict[str, list[int]]]:
        return [
            tokenize_record(r, tokenizer, prompt, max_seq_len=max_seq_len, enable_thinking=enable_thinking)
            for r in records
        ]

    train_features = encode(train_records)
    val_features = encode(val_records) if val_records else None
    answer_tokens = sum(sum(1 for x in f["labels"] if x != IGNORE_INDEX) for f in train_features)
    total_tokens = sum(len(f["input_ids"]) for f in train_features)

    n_gpu = torch.cuda.device_count()
    t = config["training"]
    grad_accum, effective_batch = gradient_accumulation_for(
        int(t["per_device_train_batch_size"]), int(t["gradient_accumulation_steps"]), n_gpu
    )
    print(f"{n_gpu} GPU → gradient_accumulation_steps = {grad_accum}, batch hiệu dụng = {effective_batch}")
    if run is not None:
        run.config.update({"n_gpu": n_gpu, "effective_gradient_accumulation_steps": grad_accum,
                           "effective_batch_size": effective_batch}, allow_val_change=True)

    class _Trainer(Trainer):
        """Thêm VRAM đỉnh vào mỗi lần log, để W&B và log console đều thấy."""

        def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
            for i in range(n_gpu):  # GPU 1 bằng 0 nghĩa là chỉ GPU 0 làm việc (mô hình 4-bit không chạy DataParallel)
                logs["peak_vram_gb" if i == 0 else f"peak_vram_gb_gpu{i}"] = round(
                    torch.cuda.max_memory_allocated(i) / 1024**3, 3
                )
            super().log(logs, *args, **kwargs)

    trainer = _Trainer(
        model=model,
        args=_training_arguments(
            config, adapter_dir, bool(val_features), run is not None, run_name, grad_accum
        ),
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
        train_dataset=train_features,
        eval_dataset=val_features,
        processing_class=tokenizer,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    Path(adapter_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)  # chỉ lưu trọng số LoRA (vài chục MB), không lưu mô hình nền
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "train_samples": len(train_features),
        "val_samples": len(val_features) if val_features else 0,
        "trainable_params": trainable,
        "total_params_reported": total,
        "answer_token_ratio": answer_tokens / total_tokens if total_tokens else 0.0,
        "train_loss": float(result.training_loss),
        "train_runtime_s": float(result.metrics.get("train_runtime", 0.0)),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None,
        "adapter_dir": adapter_dir,
        "n_gpu": n_gpu,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": effective_batch,
    }
    if val_features:
        summary["eval_loss"] = float(trainer.evaluate()["eval_loss"])
    if run is not None:
        run.summary.update(summary)
        run.finish()
    return summary
