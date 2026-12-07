"""Khởi chạy Chatbot Demo (T051): giao diện Chainlit `src/demo/chainlit_app.py` (mặc định, T060) hoặc bản Gradio
`src/demo/app.py` (`--ui gradio`, dự phòng). Hai bản dùng chung phần xử lý `DemoBackend`.

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    # Máy không có GPU / chưa có kho và retriever thật: dùng bản giả lập trong tests/mocks.py
    python scripts/run_demo.py --override use_mock_fallback=true

    # Chạy thật (cần data/processed/corpus.jsonl, retriever của US1 và GPU cho Qwen3-4B)
    python scripts/run_demo.py

    # Kaggle/Colab: link công khai tạm thời qua Cloudflare (trycloudflare, không cần tài khoản), trỏ tới adapter
    python scripts/run_demo.py --override share=true adapter_dir=/kaggle/input/.../checkpoints/qlora

Mở http://127.0.0.1:<server_port> (mặc định 7860).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime import load_config, set_seed  # noqa: E402

CHAINLIT_APP = ROOT / "src" / "demo" / "chainlit_app.py"
CHAINLIT_UI_DIR = ROOT / "src" / "demo" / "chainlit_ui"  # .chainlit/config.toml, bản dịch tiếng Việt, chainlit.md


def join_overrides(overrides: Sequence[str]) -> str:
    """Ghép override để truyền qua biến môi trường; mỗi dòng một override nên đường dẫn có dấu cách vẫn giữ nguyên."""
    return "\n".join(overrides)


def split_overrides(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.strip()]


def chainlit_command(config_path: Path, overrides: Sequence[str], *, port: int) -> tuple[list[str], dict[str, str]]:
    """Lệnh `chainlit run` và biến môi trường cho tiến trình con (app đọc DEMO_CONFIG, DEMO_OVERRIDES)."""
    cmd = [sys.executable, "-m", "chainlit", "run", str(CHAINLIT_APP),
           "--host", "127.0.0.1", "--port", str(port), "--headless"]
    env = {**os.environ,
           "CHAINLIT_APP_ROOT": str(CHAINLIT_UI_DIR),
           "DEMO_CONFIG": str(Path(config_path).resolve()),
           "DEMO_OVERRIDES": join_overrides(overrides),
           "PYTHONIOENCODING": "utf-8"}
    return cmd, env


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--ui", choices=("chainlit", "gradio"), default="chainlit",
                        help="giao diện: chainlit (mặc định) hoặc gradio (bản cũ, dự phòng)")
    return parser.parse_args(argv)


def _open_tunnel(port: int) -> None:
    try:
        from pycloudflared import try_cloudflare
    except ImportError:
        print("[demo] share=true cần gói pycloudflared: pip install pycloudflared", file=sys.stderr)
        return
    url = try_cloudflare(port=port).tunnel
    print(f"[demo] Link công khai tạm thời: {url}", flush=True)


def run_chainlit(config_path: Path, overrides: Sequence[str], config: dict) -> int:
    port = int(config.get("server_port", 7860))
    cmd, env = chainlit_command(config_path, overrides, port=port)
    print(f"[demo] Chainlit: http://127.0.0.1:{port}", flush=True)
    proc = subprocess.Popen(cmd, env=env, cwd=str(ROOT))
    try:
        if config.get("share"):
            _open_tunnel(port)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


def run_gradio(config: dict) -> int:
    from src.demo.app import build_ui, create_backend_from_config, launch_kwargs

    backend = create_backend_from_config(config)
    for notice in backend.startup_notices:
        print("[demo]", notice)
    build_ui(backend, config).launch(**launch_kwargs(config))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = ROOT / args.config
    config = load_config(config_path, args.override)
    set_seed(int(config["experiment"]["seed"]))
    if args.ui == "gradio":
        return run_gradio(config)
    return run_chainlit(config_path, args.override, config)


if __name__ == "__main__":
    raise SystemExit(main())
