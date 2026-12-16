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
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from urllib.parse import urlparse
from urllib.request import Request, urlopen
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


def _resolve_host_doh(host: str) -> str:
    """Phân giải DNS qua Cloudflare DoH (1.1.1.1) để tránh cache NXDOMAIN của DNS nội bộ Kaggle/Colab."""
    req = Request(
        f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
        headers={"Accept": "application/dns-json"},
    )
    try:
        with urlopen(req, timeout=5) as resp:  # noqa: S310 (URL cố định tới cloudflare-dns.com)
            payload = json.loads(resp.read().decode("utf-8"))
    except OSError:
        return socket.gethostbyname(host)
    if payload.get("Status") == 0:
        for answer in payload.get("Answer") or ():
            data = answer.get("data")
            if data:
                return str(data)
    raise OSError(f"DNS chưa sẵn sàng (Status={payload.get('Status')})")


def wait_for_dns(
    host: str,
    *,
    timeout: float = DNS_TIMEOUT_SEC,
    interval: float = DNS_INTERVAL_SEC,
    initial_delay: float = 0.0,
    resolve: Callable[[str], str] = _resolve_host_doh,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> bool:
    """Chờ tới khi `host` có bản ghi DNS (tối đa `timeout` giây, thử lại mỗi `interval` giây).

    pycloudflared trả link ngay khi Cloudflare cấp tên, trước khi tên đó có DNS; mở link sớm sẽ gặp
    DNS_PROBE_FINISHED_NXDOMAIN. Trả True khi đã phân giải được, False khi hết thời gian.
    """
    start = clock()
    if initial_delay > 0:
        sleep(initial_delay)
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


SERVER_TIMEOUT_SEC = 600  # Chainlit nạp kho 121.234 đoạn trước khi mở cổng


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """True nếu đã có tiến trình nghe ở `host:port` (ví dụ một Chainlit khác đang chạy nền)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def _http_status(url: str) -> int:
    with urlopen(url, timeout=5) as resp:  # noqa: S310 (chỉ gọi 127.0.0.1)
        return int(resp.status)


def wait_for_http(
    url: str,
    *,
    timeout: float = SERVER_TIMEOUT_SEC,
    interval: float = 5,
    fetch: Callable[[str], int] = _http_status,
    alive: Callable[[], bool] = lambda: True,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> bool:
    """Chờ tới khi server ở `url` trả lời (tối đa `timeout` giây). Trả False nếu hết giờ hoặc tiến trình server
    đã thoát (`alive()` False), để không mở đường hầm tới một cổng không có ai phục vụ (lỗi 502)."""
    start = clock()
    while True:
        try:
            fetch(url)
            return True
        except OSError:
            waited = clock() - start
            if not alive() or waited >= timeout:
                return False
            log(f"[demo] Chainlit đang khởi động ({waited:.0f}s)...")
            sleep(interval)


def _open_ngrok_tunnel(port: int, token: str) -> str:
    """Mở đường hầm ngrok bằng `NGROK_AUTHTOKEN` (link sẵn sàng ngay sau ~2 giây, không cần chờ DNS)."""
    from pyngrok import conf, ngrok

    ngrok.kill()  # tắt phiên ngrok cũ (nếu chạy lại ô) để tránh lỗi vượt giới hạn 1 phiên của gói miễn phí
    cfg = conf.PyngrokConfig(auth_token=token)
    tunnel = ngrok.connect(port, "http", pyngrok_config=cfg)
    return str(tunnel.public_url)


def _open_tunnel(port: int) -> None:
    ngrok_token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if ngrok_token:
        try:
            url = _open_ngrok_tunnel(port, ngrok_token)
            print(f"[demo] Link công khai SẴN SÀNG (ngrok): {url}", flush=True)
            return
        except ImportError:
            print("[demo] Có NGROK_AUTHTOKEN nhưng chưa cài pyngrok (`pip install pyngrok`) -> dùng Cloudflare.",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[demo] Mở ngrok thất bại ({exc}) -> chuyển sang Cloudflare.", file=sys.stderr, flush=True)

    try:
        from pycloudflared import try_cloudflare
    except ImportError:
        print("[demo] share=true cần gói pycloudflared hoặc pyngrok", file=sys.stderr)
        return
    url = try_cloudflare(port=port).tunnel
    print(f"[demo] Đã tạo link {url}, chờ 10s rồi kiểm tra DNS qua Cloudflare 1.1.1.1...", flush=True)
    if wait_for_dns(tunnel_host(url), initial_delay=10, log=lambda msg: print(msg, flush=True)):
        print(f"[demo] Link công khai SẴN SÀNG: {url}", flush=True)
    else:
        print(f"[demo] Sau {DNS_TIMEOUT_SEC // 60} phút link vẫn chưa có DNS: bấm Stop rồi chạy lại ô này để lấy "
              f"link mới (hoặc thử mở trực tiếp link trên trình duyệt). Link: {url}", flush=True)


def run_chainlit(config_path: Path, overrides: Sequence[str], config: dict) -> int:
    port = int(config.get("server_port", 7860))
    if port_in_use(port):
        print(f"[demo] LỖI: cổng {port} đang có tiến trình khác (thường là một Chainlit chạy nền từ ô khác). Tắt nó "
              "trước (ví dụ `demo.terminate()`, hoặc Restart phiên) rồi chạy lại ô này.", file=sys.stderr, flush=True)
        return 1
    cmd, env = chainlit_command(config_path, overrides, port=port)
    print(f"[demo] Chainlit: http://127.0.0.1:{port}", flush=True)
    proc = subprocess.Popen(cmd, env=env, cwd=str(ROOT))
    try:
        if config.get("share"):
            ready = wait_for_http(f"http://127.0.0.1:{port}", alive=lambda: proc.poll() is None,
                                  log=lambda msg: print(msg, flush=True))
            if not ready:
                print("[demo] LỖI: Chainlit không khởi động được (xem log phía trên), không mở link.",
                      file=sys.stderr, flush=True)
                proc.terminate()
                return proc.wait() or 1
            _open_tunnel(port)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0
    finally:
        if "pyngrok.ngrok" in sys.modules:
            sys.modules["pyngrok.ngrok"].kill()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = ROOT / args.config
    config = load_config(config_path, args.override)
    set_seed(int(config["experiment"]["seed"]))
    return run_chainlit(config_path, args.override, config)


if __name__ == "__main__":
    raise SystemExit(main())
