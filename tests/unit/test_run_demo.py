"""Kiểm thử `scripts/run_demo.py`: dựng lệnh chạy Chainlit và biến môi trường, không khởi động server.

Người sở hữu: Hà Huy Hưng
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("run_demo_script", ROOT / "scripts" / "run_demo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rd = _load_script()


def test_chainlit_command_runs_app_on_configured_port():
    cmd, env = rd.chainlit_command(ROOT / "configs" / "demo.yaml", ["use_mock_fallback=true"], port=7861)
    assert cmd[:4] == [sys.executable, "-m", "chainlit", "run"]
    assert Path(cmd[4]) == ROOT / "src" / "demo" / "chainlit_app.py"
    assert cmd[cmd.index("--port") + 1] == "7861" and "--headless" in cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"


def test_chainlit_env_points_to_repo_ui_dir_config_and_overrides():
    _, env = rd.chainlit_command(ROOT / "configs" / "demo.yaml", ["use_mock_fallback=true", "top_k=3"], port=7860)
    assert Path(env["CHAINLIT_APP_ROOT"]) == ROOT / "src" / "demo" / "chainlit_ui"
    assert (Path(env["CHAINLIT_APP_ROOT"]) / ".chainlit" / "config.toml").is_file()
    assert Path(env["DEMO_CONFIG"]) == ROOT / "configs" / "demo.yaml"
    assert rd.split_overrides(env["DEMO_OVERRIDES"]) == ["use_mock_fallback=true", "top_k=3"]


def test_split_overrides_handles_empty_and_paths_with_spaces():
    assert rd.split_overrides("") == []
    joined = rd.join_overrides(["adapter_dir=/kaggle/input/my run/checkpoints/qlora", "share=true"])
    assert rd.split_overrides(joined) == ["adapter_dir=/kaggle/input/my run/checkpoints/qlora", "share=true"]


def test_parse_args_has_no_gradio_option():
    args = rd.parse_args(["--override", "share=true"])
    assert args.override == ["share=true"] and not hasattr(args, "ui")
    with pytest.raises(SystemExit):
        rd.parse_args(["--ui", "gradio"])


def test_vietnamese_translation_shipped_for_default_locale():
    import json

    ui = ROOT / "src" / "demo" / "chainlit_ui" / ".chainlit" / "translations"
    for name in ("vi-VN.json", "en-US.json"):  # trình duyệt tiếng Anh cũng thấy giao diện tiếng Việt
        data = json.loads((ui / name).read_text(encoding="utf-8"))
        assert data["chat"]["input"]["placeholder"] == "Nhập câu hỏi tiếng Việt..."


class _FakeClock:
    """Đồng hồ giả: `sleep` chỉ cộng thời gian, không chờ thật."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_for_dns_returns_true_once_host_resolves():
    clock, calls = _FakeClock(), []

    def resolve(host):
        calls.append(host)
        if clock.now < 200:  # trycloudflare: DNS có thể lên chậm vài phút
            raise OSError("Name or service not known")
        return "104.16.230.132"

    ok = rd.wait_for_dns("abc.trycloudflare.com", timeout=600, interval=10, resolve=resolve,
                               sleep=clock.sleep, clock=clock.time, log=lambda *_: None)
    assert ok is True
    assert 200 <= clock.now < 600 and set(calls) == {"abc.trycloudflare.com"}


def test_wait_for_dns_gives_up_after_timeout():
    clock = _FakeClock()

    def resolve(host):
        raise OSError("Name or service not known")

    ok = rd.wait_for_dns("abc.trycloudflare.com", timeout=120, interval=10, resolve=resolve,
                               sleep=clock.sleep, clock=clock.time, log=lambda *_: None)
    assert ok is False and 120 <= clock.now <= 130


def test_tunnel_host_strips_scheme_and_path():
    assert rd.tunnel_host("https://jon-came-releases-flag.trycloudflare.com/") == \
        "jon-came-releases-flag.trycloudflare.com"


def test_wait_for_http_returns_true_once_server_answers():
    clock, calls = _FakeClock(), []

    def fetch(url):
        calls.append(url)
        if clock.now < 40:  # Chainlit còn đang nạp kho tài liệu
            raise OSError("Connection refused")
        return 200

    ok = rd.wait_for_http("http://127.0.0.1:7860", timeout=300, interval=5, fetch=fetch, alive=lambda: True,
                          sleep=clock.sleep, clock=clock.time, log=lambda *_: None)
    assert ok is True and 40 <= clock.now < 300 and set(calls) == {"http://127.0.0.1:7860"}


def test_wait_for_http_stops_when_server_process_died():
    clock = _FakeClock()

    def fetch(url):
        raise OSError("Connection refused")

    ok = rd.wait_for_http("http://127.0.0.1:7860", timeout=300, interval=5, fetch=fetch,
                          alive=lambda: clock.now < 20, sleep=clock.sleep, clock=clock.time, log=lambda *_: None)
    assert ok is False and clock.now < 30


def test_port_in_use_detects_listening_socket():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert rd.port_in_use(port) is True
    assert rd.port_in_use(port) is False


def test_resolve_host_doh_parses_cloudflare_json_and_raises_on_nxdomain(monkeypatch):
    import io
    import json

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        rd,
        "urlopen",
        lambda req, timeout=5: _FakeResp(json.dumps({"Status": 0, "Answer": [{"data": "104.16.1.1"}]}).encode()),
    )
    assert rd._resolve_host_doh("ok.trycloudflare.com") == "104.16.1.1"

    monkeypatch.setattr(
        rd,
        "urlopen",
        lambda req, timeout=5: _FakeResp(json.dumps({"Status": 3}).encode()),
    )
    with pytest.raises(OSError):
        rd._resolve_host_doh("missing.trycloudflare.com")


def test_wait_for_dns_respects_initial_delay():
    clock = _FakeClock()
    seen_times = []

    def resolve(host):
        seen_times.append(clock.now)
        return "104.16.1.1"

    ok = rd.wait_for_dns("ok.trycloudflare.com", initial_delay=10, resolve=resolve,
                         sleep=clock.sleep, clock=clock.time, log=lambda *_: None)
    assert ok is True and seen_times == [10.0]


def test_open_tunnel_prefers_ngrok_when_authtoken_is_set(monkeypatch, capsys):
    called = []
    monkeypatch.setenv("NGROK_AUTHTOKEN", "fake-token")
    monkeypatch.setattr(rd, "_open_ngrok_tunnel", lambda port, token: called.append((port, token)) or "https://abc.ngrok-free.app")

    rd._open_tunnel(7860)
    out = capsys.readouterr().out
    assert called == [(7860, "fake-token")]
    assert "Link công khai SẴN SÀNG (ngrok): https://abc.ngrok-free.app" in out
