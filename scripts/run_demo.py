"""Khởi chạy Chatbot Demo (T051): giao diện Chainlit `src/demo/chainlit_app.py` (T060) trên phần xử lý
`DemoBackend` của `src/demo/app.py`.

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
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from urllib.parse import urlparse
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
    return parser.parse_args(argv)


DNS_TIMEOUT_SEC = 600  # trycloudflare có lúc 3-4 phút sau khi đường hầm kết nối mới có bản ghi DNS
DNS_INTERVAL_SEC = 10


def tunnel_host(url: str) -> str:
    """Tên miền của link đường hầm (bỏ https:// và đường dẫn)."""
    return urlparse(url).hostname or url


def wait_for_dns(
    host: str,
    *,
    timeout: float = DNS_TIMEOUT_SEC,
    interval: float = DNS_INTERVAL_SEC,
    resolve: Callable[[str], str] = socket.gethostbyname,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> bool:
    """Chờ tới khi `host` có bản ghi DNS (tối đa `timeout` giây, thử lại mỗi `interval` giây).

    pycloudflared trả link ngay khi Cloudflare cấp tên, trước khi tên đó có DNS; mở link sớm sẽ gặp
    DNS_PROBE_FINISHED_NXDOMAIN. Trả True khi đã phân giải được, False khi hết thời gian.
    """
    start = clock()
    while True:
        try:
            resolve(host)
            return True
        except OSError:
            waited = clock() - start
            if waited >= timeout:
                return False
            log(f"[demo] Đang chờ DNS của link ({waited:.0f}s), CHƯA mở link...")
            sleep(interval)


def _open_tunnel(port: int) -> None:
    try:
        from pycloudflared import try_cloudflare
    except ImportError:
        print("[demo] share=true cần gói pycloudflared: pip install pycloudflared", file=sys.stderr)
        return
    url = try_cloudflare(port=port).tunnel
    print(f"[demo] Đã tạo link {url}, đang chờ DNS (có thể mất vài phút)", flush=True)
    if wait_for_dns(tunnel_host(url), log=lambda msg: print(msg, flush=True)):
        print(f"[demo] Link công khai SẴN SÀNG: {url}", flush=True)
    else:
        print(f"[demo] Sau {DNS_TIMEOUT_SEC // 60} phút link vẫn chưa có DNS: bấm Stop rồi chạy lại ô này để lấy "
              f"link mới. Link: {url}", flush=True)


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


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = ROOT / args.config
    config = load_config(config_path, args.override)
    set_seed(int(config["experiment"]["seed"]))
    return run_chainlit(config_path, args.override, config)


if __name__ == "__main__":
    raise SystemExit(main())
