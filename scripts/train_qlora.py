"""Tinh chỉnh QLoRA Qwen3-4B trên 1 GPU T4 (T050, gọi T046).

Người sở hữu: Hà Huy Hưng

Cần GPU CUDA (bitsandbytes 4-bit). Chạy trên Kaggle hoặc Colab, từ thư mục gốc repo:

    # 1. Chạy thử 30 bước để đo giây/bước và VRAM đỉnh, không lưu W&B
    python scripts/train_qlora.py --max-steps 30 --override wandb.mode=disabled

    # 2. Chạy thật
    python scripts/train_qlora.py

    # 3. Phiên bị ngắt: chạy tiếp từ checkpoint mới nhất trong lora.adapter_dir
    python scripts/train_qlora.py --resume

Đọc `qlora_data.train_path`, `qlora_data.val_path` (tạo bằng scripts/build_qlora_data.py), lưu adapter vào
`lora.adapter_dir` và tóm tắt vào `<experiment.output_dir>/train_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime import load_config, load_jsonl, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/generation_qlora.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--max-steps", type=int, help="Dừng sau số bước này (chạy thử đo tốc độ)")
    parser.add_argument("--resume", action="store_true", help="Chạy tiếp từ checkpoint mới nhất")
    parser.add_argument("--run-name", help="Tên run W&B; mặc định tự đặt theo mô hình và LoRA")
    return parser.parse_args()


def default_run_name(config: dict) -> str:
    """Tên run cho biết thành phần và thay đổi chính (Constitution III), ví dụ qlora-qwen3-4b-r16-attn."""
    model = str(config["base_model"]).split("/")[-1].lower()
    lora = config["lora"]
    layers = "mlp" if "gate_proj" in lora["target_modules"] else "attn"
    name = f"qlora-{model}-r{lora['r']}-{layers}"
    if int(config["training"].get("max_steps", -1)) > 0:
        name += f"-test{config['training']['max_steps']}steps"
    return name


def main() -> None:
    args = parse_args()
    overrides = list(args.override)
    if args.max_steps:
        overrides.append(f"training.max_steps={args.max_steps}")
    config = load_config(ROOT / args.config, overrides)
    set_seed(int(config["experiment"]["seed"]))

    data_cfg = config["qlora_data"]
    train_path, val_path = ROOT / data_cfg["train_path"], ROOT / data_cfg["val_path"]
    if not train_path.is_file():
        sys.exit(f"Thiếu {train_path}. Chạy trước: python scripts/build_qlora_data.py ...")
    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path) if val_path.is_file() else None
    print(f"train {len(train_records)} mẫu, val {len(val_records) if val_records else 0} mẫu")

    import torch

    if not torch.cuda.is_available():
        sys.exit("Không thấy GPU CUDA. QLoRA 4-bit cần GPU (Kaggle/Colab T4).")

    from src.generation.qlora_trainer import train_qlora

    run_name = args.run_name or default_run_name(config)
    summary = train_qlora(
        config,
        train_records,
        val_records,
        run_name=run_name,
        resume_from_checkpoint=True if args.resume else None,
    )
    summary.update({"run_name": run_name, "gpu": torch.cuda.get_device_name(0)})
    if summary["train_runtime_s"] and int(config["training"].get("max_steps", -1)) > 0:
        summary["seconds_per_step"] = summary["train_runtime_s"] / int(config["training"]["max_steps"])

    out_dir = ROOT / config["experiment"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
