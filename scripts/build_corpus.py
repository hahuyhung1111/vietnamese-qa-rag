"""Kịch bản CLI chuẩn hóa kho tài liệu đa miền `corpus.jsonl`, chia tập cố định và kiểm định chống rò rỉ (T023).

Người sở hữu: Nguyễn Bảo Duy

Cách chạy (từ thư mục gốc của repo):
    # Kiểm định nhanh trên dữ liệu mẫu giả lập (tests/fixtures/)
    python scripts/build_corpus.py --config configs/corpus.yaml --mock

    # Chuẩn hóa đầy đủ kho thật từ data/raw/ và xuất data/processed/ + data/splits/
    python scripts/build_corpus.py --config configs/corpus.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.corpus_builder import build_corpus_pipeline  # noqa: E402
from src.runtime import init_wandb, load_config, set_seed  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chuẩn hóa kho tài liệu đa miền (wiki, law, edu) và kiểm định chống rò rỉ dữ liệu.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/corpus.yaml",
        help="Đường dẫn tới tệp cấu hình YAML (mặc định: configs/corpus.yaml).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy kiểm định nhanh bằng tests/fixtures/ thay cho dữ liệu thật trong data/raw/.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Ghi đè tham số cấu hình dạng key.subkey=value (ví dụ: chunk_size=256).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config, overrides=args.override)

    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)

    wandb_run = None if args.mock else init_wandb(config)
    try:
        stats = build_corpus_pipeline(config, mock_mode=args.mock)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if wandb_run is not None:
            numeric_stats = {
                k: v for k, v in stats.items() if isinstance(v, (int, float, bool))
            }
            wandb_run.log(numeric_stats)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
