"""Kịch bản CLI huấn luyện Bi-encoder DPR (`vinai/phobert-base-v2`) từ cấu hình YAML (T024, T069, T073).

Người sở hữu: Nguyễn Bảo Duy

Cách chạy (từ thư mục gốc của repo):
    # Kiểm định nhanh quy trình mining BM25 hard negatives & InfoNCE trên tests/fixtures/
    python scripts/train_dpr.py --config configs/retrieval.yaml --mock

    # Huấn luyện đầy đủ trên dữ liệu chuẩn hóa (tự động loại mọi đoạn Wiki val/test khỏi kho âm)
    python scripts/train_dpr.py --config configs/retrieval.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.dpr_trainer import (  # noqa: E402
    filter_training_corpus_for_negatives,
    train_dpr_biencoder,
)
from src.retrieval.tokenizers import normalize_nfc  # noqa: E402
from src.runtime import init_wandb, load_config, load_jsonl, set_seed  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện Bi-encoder DPR (PhoBERT-base-v2) với InfoNCE + BM25 hard negatives.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/retrieval.yaml",
        help="Đường dẫn tới tệp cấu hình YAML (mặc định: configs/retrieval.yaml).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy kiểm định nhanh bằng tests/fixtures/ mà không tải mô hình PhoBERT.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Ghi đè tham số cấu hình dạng key.subkey=value (ví dụ: dpr.num_epochs=1).",
    )
    return parser.parse_args(argv)


def collect_eval_exclusions(
    config: Mapping[str, Any],
    corpus: Mapping[str, Mapping[str, Any]],
    *,
    splits_dir: str | Path | None = None,
    raw_viquad_val_path: str | Path | None = None,
    require_wiki_holdout_info: bool = False,
) -> tuple[set[str], set[str]]:
    """Thu thập toàn bộ tiêu đề Wiki và `chunk_id` thuộc tập val/test cần loại khỏi kho âm (T069, T073).

    Hoạt động an toàn cả khi có `data/raw/` lẫn khi chỉ có dữ liệu đã xử lý `data/processed/`:
        1. Đọc `wiki_val_titles.txt` (từ `data.splits_dir` hoặc `splits_dir`).
        2. Đọc `data/raw/viquad/validation.jsonl` nếu tồn tại (bắt trọn tiêu đề 100% bài `wiki_test`).
        3. Đọc các tệp `val_paths` và `eval_paths` theo cấu hình `config["data"]` để lấy
           `positive_ids` và tiêu đề tương ứng trong `corpus`.
        4. Nếu `require_wiki_holdout_info=True` mà thiếu thông tin đủ để xác định cả tập giữ lại
           `wiki_val` lẫn `wiki_test`, ném `ValueError` ngay trước khi huấn luyện.
    """
    excluded_wiki_titles: set[str] = set()
    excluded_chunk_ids: set[str] = set()

    data_cfg = config.get("data", {})
    resolved_splits_dir = Path(splits_dir or data_cfg.get("splits_dir", ROOT / "data" / "splits"))
    resolved_raw_val = (
        Path(raw_viquad_val_path)
        if raw_viquad_val_path is not None
        else Path(data_cfg.get("raw_viquad_val_path", ROOT / "data" / "raw" / "viquad" / "validation.jsonl"))
    )

    has_wiki_val_info = False
    has_wiki_test_info = False

    val_titles_file = resolved_splits_dir / "wiki_val_titles.txt"
    if val_titles_file.is_file():
        for line in val_titles_file.read_text(encoding="utf-8").splitlines():
            t = normalize_nfc(line)
            if t:
                excluded_wiki_titles.add(t)
                has_wiki_val_info = True

    if resolved_raw_val.is_file():
        for row in load_jsonl(resolved_raw_val):
            t = normalize_nfc(str(row.get("title", "")))
            if t:
                excluded_wiki_titles.add(t)
                has_wiki_test_info = True

    for group_key in ("val_paths", "eval_paths"):
        group = data_cfg.get(group_key, {})
        if not isinstance(group, Mapping):
            continue
        for domain_key, path_str in group.items():
            path = Path(path_str)
            if not path.is_file():
                continue
            rows = load_jsonl(path)
            if domain_key == "wiki" and rows:
                if group_key == "val_paths":
                    has_wiki_val_info = True
                elif group_key == "eval_paths":
                    has_wiki_test_info = True
            for sample in rows:
                for pid in sample.get("positive_ids", []):
                    pid_str = str(pid)
                    excluded_chunk_ids.add(pid_str)
                    if domain_key == "wiki" and pid_str in corpus:
                        title = normalize_nfc(str(corpus[pid_str].get("title", "")))
                        if title:
                            excluded_wiki_titles.add(title)

    if require_wiki_holdout_info and (not has_wiki_val_info or not has_wiki_test_info):
        raise ValueError(
            "Thiếu thông tin tập giữ lại Wiki val/test để bảo vệ chống rò rỉ trước khi huấn luyện DPR "
            f"(has_wiki_val_info={has_wiki_val_info}, has_wiki_test_info={has_wiki_test_info}). "
            "Cần có data/splits/wiki_val_titles.txt (hoặc data.val_paths.wiki) và data.eval_paths.wiki."
        )

    return excluded_wiki_titles, excluded_chunk_ids


def _load_training_inputs(
    config: dict[str, Any],
    *,
    mock_mode: bool,
    splits_dir: str | Path | None = None,
    raw_viquad_val_path: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Nạp `corpus`, `negative_corpus` sạch (đã loại 100% Wiki val/test) và gộp tập train sạch."""
    if mock_mode:
        fixtures = ROOT / "tests" / "fixtures"
        corpus = {c["id"]: c for c in load_jsonl(fixtures / "mock_corpus.jsonl")}
        samples = load_jsonl(fixtures / "mock_wiki_eval.jsonl") + load_jsonl(
            fixtures / "mock_law_eval.jsonl"
        )
        return corpus, dict(corpus), samples

    data_cfg = config.get("data", {})
    corpus_path = Path(data_cfg.get("corpus_path", "data/processed/corpus.jsonl"))
    corpus = {c["id"]: c for c in load_jsonl(corpus_path)}

    train_paths = data_cfg.get("train_paths", {})
    samples: list[dict[str, Any]] = []
    for domain_key, path_str in train_paths.items():
        path = Path(path_str)
        if path.is_file():
            samples.extend(load_jsonl(path))
        else:
            print(
                f"[Cảnh báo] Bỏ qua tập train miền '{domain_key}' chưa tồn tại: {path}",
                file=sys.stderr,
            )

    train_positive_ids = {
        str(pid)
        for s in samples
        if not bool(s.get("is_impossible", False))
        for pid in s.get("positive_ids", [])
    }
    train_wiki_positive_ids = {
        str(pid)
        for s in samples
        if str(s.get("domain", "")) == "wiki" and not bool(s.get("is_impossible", False))
        for pid in s.get("positive_ids", [])
    }
    allowed_viquad_train_titles = {
        normalize_nfc(str(corpus[pid].get("title", "")))
        for pid in train_wiki_positive_ids
        if pid in corpus and normalize_nfc(str(corpus[pid].get("title", "")))
    }

    has_wiki_train = bool(train_wiki_positive_ids)
    excluded_wiki_titles, excluded_chunk_ids = collect_eval_exclusions(
        config,
        corpus,
        splits_dir=splits_dir,
        raw_viquad_val_path=raw_viquad_val_path,
        require_wiki_holdout_info=has_wiki_train,
    )
    negative_corpus = filter_training_corpus_for_negatives(
        corpus,
        excluded_wiki_titles=excluded_wiki_titles,
        excluded_chunk_ids=excluded_chunk_ids,
        keep_chunk_ids=train_positive_ids,
        train_wiki_positive_ids=train_wiki_positive_ids,
        allowed_viquad_train_titles=allowed_viquad_train_titles if has_wiki_train else None,
    )
    return corpus, negative_corpus, samples


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config, overrides=args.override)

    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)

    corpus, negative_corpus, train_samples = _load_training_inputs(config, mock_mode=args.mock)

    wandb_run = None if args.mock else init_wandb(config)
    try:
        summary = train_dpr_biencoder(
            config,
            train_samples=train_samples,
            corpus=corpus,
            negative_corpus=negative_corpus,
            wandb_run=wandb_run,
            mock_mode=args.mock,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
