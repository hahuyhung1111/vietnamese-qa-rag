"""Khởi chạy Chatbot Demo Gradio (T051, giao diện ở src/demo/app.py, T049).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    # Chạy thử trên máy không có GPU / chưa có kho và retriever thật: dùng bản giả lập trong tests/mocks.py
    python scripts/run_demo.py --override use_mock_fallback=true

    # Chạy thật (cần data/processed/corpus.jsonl, retriever của US1 và GPU cho Qwen3-4B)
    python scripts/run_demo.py

    # Trên Kaggle/Colab: tạo đường link công khai tạm thời của Gradio, trỏ tới adapter QLoRA
    python scripts/run_demo.py --override share=true adapter_dir=/kaggle/input/.../checkpoints/qlora

Mở http://127.0.0.1:<server_port> (mặc định 7860).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demo.app import build_ui, create_backend_from_config, launch_kwargs  # noqa: E402
from src.runtime import load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config, args.override)
    set_seed(int(config["experiment"]["seed"]))
    backend = create_backend_from_config(config)
    for notice in backend.startup_notices:
        print("[demo]", notice)
    ui = build_ui(backend, config)
    ui.launch(**launch_kwargs(config))


if __name__ == "__main__":
    main()
