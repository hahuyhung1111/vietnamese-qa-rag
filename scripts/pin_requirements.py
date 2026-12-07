"""Ghim phiên bản chính xác (`==`) cho `requirements.txt` theo một môi trường đã chạy được pipeline (T055).

Người sở hữu: Hà Huy Hưng

Nguồn phiên bản, theo thứ tự ưu tiên:
  1. `--freeze TỆP`: danh sách `tên==phiên_bản`, ví dụ `requirements.txt` mà W&B lưu trong mục Files của run
     huấn luyện trên Kaggle, hoặc kết quả `pip list --format=freeze`. Không có `--freeze` thì lấy môi trường
     Python đang chạy làm nguồn chính.
  2. `--fallback-env`: gói nào tệp freeze không có thì lấy từ môi trường đang chạy (ví dụ gói chỉ dùng cho
     truy hồi/demo, không cài trên Kaggle).

Nhãn bản dựng sau dấu `+` (ví dụ `torch==2.5.1+cu121`) bị bỏ để `pip install` từ PyPI cài được trên máy khác.
Dòng chú thích, dòng trống, extras `[..]` và điều kiện môi trường `; ...` được giữ nguyên.

    python scripts/pin_requirements.py --freeze <tệp freeze> --fallback-env           # in ra để xem trước
    python scripts/pin_requirements.py --freeze <tệp freeze> --fallback-env --write   # ghi đè requirements.txt

Còn gói không tìm được phiên bản thì báo lỗi (mã 1) và không ghi tệp, trừ khi có `--allow-missing`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_REQ_LINE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?P<extras>\[[^\]]*\])?"
    r"\s*(?P<spec>[^;#]*?)"
    r"\s*(?P<marker>;[^#]*?)?"
    r"\s*(?P<comment>#.*)?$"
)
_FREEZE_LINE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*(?P<version>\S+)$")


def canonical_name(name: str) -> str:
    """Tên chuẩn hóa theo PEP 503: chữ thường, chuỗi `-`, `_`, `.` gộp thành một `-`."""
    return re.sub(r"[-_.]+", "-", name).lower()


def strip_local_version(version: str) -> str:
    return version.split("+", 1)[0]


def parse_freeze(text: str) -> dict[str, str]:
    """Đọc các dòng `tên==phiên_bản`; bỏ chú thích, dòng `-e`, dòng `tên @ url` (không có số phiên bản).

    Tên trùng thì giữ lần đầu: tệp của W&B liệt kê theo thứ tự `sys.path`, gói trong site-packages (bản
    Python thực sự nạp) đứng trước gói hệ thống bị che ở cuối tệp.
    """
    versions: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-")):
            continue
        match = _FREEZE_LINE.match(line)
        if match:
            versions.setdefault(canonical_name(match["name"]), match["version"])
    return versions


def installed_versions(names: Iterable[str]) -> dict[str, str]:
    """Phiên bản các gói trong môi trường Python đang chạy; gói chưa cài thì không có trong kết quả."""
    from importlib.metadata import PackageNotFoundError, version

    found: dict[str, str] = {}
    for name in names:
        try:
            found[canonical_name(name)] = version(name)
        except PackageNotFoundError:
            continue
    return found


@dataclass(frozen=True)
class Pin:
    name: str
    version: str
    source: str  # "chính" hoặc "dự phòng"
    original: str  # phiên bản đầy đủ trong nguồn, kể cả nhãn `+...`


@dataclass
class PinResult:
    text: str
    pinned: list[Pin] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def requirement_names(text: str) -> list[str]:
    names = []
    for raw in text.splitlines():
        line = raw.strip()
        if line and not line.startswith(("#", "-")):
            match = _REQ_LINE.match(line)
            if match:
                names.append(match["name"])
    return names


def pin_requirements(
    text: str,
    versions: Mapping[str, str],
    fallback: Mapping[str, str] | None = None,
) -> PinResult:
    """Thay ràng buộc phiên bản của mỗi dòng bằng `==<phiên bản trong nguồn>`.

    `versions` và `fallback` dùng khóa là tên chuẩn hóa (`canonical_name`).
    """
    fallback = fallback or {}
    result = PinResult(text="")
    out_lines = []
    for raw in text.splitlines():
        line = raw.strip()
        match = _REQ_LINE.match(line) if line and not line.startswith(("#", "-")) else None
        if match is None:
            out_lines.append(raw)
            continue
        key = canonical_name(match["name"])
        if key in versions:
            original, source = versions[key], "chính"
        elif key in fallback:
            original, source = fallback[key], "dự phòng"
        else:
            result.missing.append(match["name"])
            out_lines.append(raw)
            continue
        pinned = strip_local_version(original)
        result.pinned.append(Pin(match["name"], pinned, source, original))
        new_line = f"{match['name']}{match['extras'] or ''}=={pinned}"
        if match["marker"]:
            new_line += f" {match['marker'].strip()}"
        if match["comment"]:
            new_line += f"  {match['comment']}"
        out_lines.append(new_line)
    result.text = "\n".join(out_lines) + "\n"
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ghim phiên bản == cho requirements.txt (T055).")
    parser.add_argument("--requirements", default=str(ROOT / "requirements.txt"))
    parser.add_argument("--freeze", help="tệp tên==phiên_bản (W&B requirements.txt hoặc pip list --format=freeze)")
    parser.add_argument(
        "--fallback-env", action="store_true", help="gói không có trong tệp freeze thì lấy từ môi trường đang chạy"
    )
    parser.add_argument("--write", action="store_true", help="ghi đè tệp requirements thay vì in ra")
    parser.add_argument("--allow-missing", action="store_true", help="vẫn ghi khi còn gói chưa có phiên bản")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    req_path = Path(args.requirements)
    text = req_path.read_text(encoding="utf-8")
    names = requirement_names(text)

    if args.freeze:
        primary = parse_freeze(Path(args.freeze).read_text(encoding="utf-8"))
        fallback = installed_versions(names) if args.fallback_env else {}
    else:
        primary, fallback = installed_versions(names), {}

    result = pin_requirements(text, primary, fallback)

    for pin in result.pinned:
        note = f" (bỏ nhãn: {pin.original})" if pin.original != pin.version else ""
        print(f"  {pin.name}=={pin.version}  [{pin.source}]{note}", file=sys.stderr)
    for name in result.missing:
        print(f"  THIẾU {name}: không có trong nguồn phiên bản nào", file=sys.stderr)

    if result.missing and not args.allow_missing:
        print(f"Còn {len(result.missing)} gói chưa có phiên bản; không ghi tệp.", file=sys.stderr)
        return 1

    if args.write:
        req_path.write_text(result.text, encoding="utf-8", newline="\n")
        print(f"Đã ghi {req_path} ({len(result.pinned)} gói).", file=sys.stderr)
    else:
        sys.stdout.write(result.text)
    return 0


if __name__ == "__main__":
    # Console Windows mặc định cp1252: không ghi được chú thích tiếng Việt khi chuyển hướng ra tệp.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", newline="\n")
    raise SystemExit(main())
