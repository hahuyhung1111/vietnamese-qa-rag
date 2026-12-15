"""Tải UIT-ViQuAD 2.0 và Zalo Legal từ HuggingFace, lưu ra data/raw/ dạng JSONL.

Người sở hữu: Hà Huy Hưng

Cách chạy (từ thư mục gốc của repo):
    python scripts/download_data.py              # tải cả hai bộ
    python scripts/download_data.py --only viquad
    python scripts/download_data.py --only zalo

Kết quả:
    data/raw/viquad/{train,validation,test}.jsonl
    data/raw/zalo_legal/{corpus,queries,qrels_train,qrels_test}.jsonl
"""

import argparse
import json
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

VIQUAD_ID = "taidng/UIT-ViQuAD2.0"
ZALO_ID = "GreenNode/zalo-ai-legal-text-retrieval-vn"
ZALO_FILES = ["corpus.jsonl", "queries.jsonl", "qrels/train.jsonl", "qrels/test.jsonl"]


def save_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> int:
    """Ghi từng dòng dict ra file JSONL (giữ nguyên tiếng Việt), trả về số dòng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def download_viquad() -> None:
    print(f"== {VIQUAD_ID}")
    ds = load_dataset(VIQUAD_ID)
    out_dir = RAW_DIR / "viquad"
    for split, data in ds.items():
        n = save_jsonl(data, out_dir / f"{split}.jsonl")
        n_impossible = sum(bool(x) for x in data["is_impossible"])
        # Split không có nhãn (test của bản này) thì answers = None
        n_unlabeled = sum(ans is None for ans in data["answers"])
        note = " -> KHÔNG CÓ NHÃN, không dùng để đánh giá" if n_unlabeled == n else ""
        print(f"  {split:<11} {n:>6} dòng | không có đáp án: {n_impossible} | thiếu nhãn: {n_unlabeled}{note}")
    print(f"  cột: {ds[next(iter(ds))].column_names}")


def download_zalo() -> None:
    # Config "default" của repo này có file parquet hỏng, nên tải thẳng các file JSONL gốc.
    print(f"== {ZALO_ID}")
    out_dir = RAW_DIR / "zalo_legal"
    out_dir.mkdir(parents=True, exist_ok=True)
    for remote in ZALO_FILES:
        local = Path(hf_hub_download(ZALO_ID, remote, repo_type="dataset"))
        target = out_dir / remote.replace("/", "_")
        shutil.copyfile(local, target)
        with target.open(encoding="utf-8") as f:
            first = json.loads(f.readline())
            n = 1 + sum(1 for _ in f)
        print(f"  {target.name:<18} {n:>6} dòng | cột: {list(first)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["viquad", "zalo"], help="chỉ tải một bộ")
    args = parser.parse_args()

    if args.only in (None, "viquad"):
        download_viquad()
    if args.only in (None, "zalo"):
        download_zalo()
    print(f"Xong. Dữ liệu nằm ở {RAW_DIR}")


if __name__ == "__main__":
    main()
