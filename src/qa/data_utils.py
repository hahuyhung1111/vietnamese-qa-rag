"""Nạp và chia UIT-ViQuAD 2.0 chống rò rỉ cho Extractive QA (T033).

Người sở hữu: Nguyễn Bảo Duy

Ba tập, theo `contracts/data-schemas.md` mục 4:
    - Train: `train.jsonl` trừ các bài thuộc Val nội bộ, dùng để huấn luyện.
    - Val nội bộ: các bài có tiêu đề nằm trong `data/splits/wiki_val_titles.txt` (do `src/retrieval/corpus_builder.py`
      ghi, T017), dùng để chọn checkpoint và dò τ_null. Tệp chưa có thì tính trong bộ nhớ bằng đúng thuật toán của
      US1 (`split_wiki_titles`: NFC, `sorted(set(titles))`, `random.Random(seed).shuffle`), **không ghi ra đĩa**.
    - Test: nguyên `validation.jsonl` gốc (bản `test.jsonl` của ViQuAD 2.0 không có nhãn), chỉ dùng chấm cuối.

Chia theo tiêu đề bài viết (không theo câu hỏi) vì nhiều câu hỏi dùng chung một ngữ cảnh; chia theo câu sẽ đưa cùng
một đoạn văn vào cả Train và Val.

Mỗi mẫu trả về là dict gồm các trường `EvaluationSample` (`qid`, `question`, `answers`, `positive_ids`,
`is_impossible`, `domain`) cộng `title`, `context`, `answer_starts` mà `src/qa/sliding_window.py` cần. `positive_ids`
để rỗng vì bước đọc hiểu không dùng kho truy hồi; id đoạn thật nằm ở `wiki_*.jsonl` của US1.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.runtime import load_jsonl


def _nfc(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def load_id_list(path: str | Path) -> list[str]:
    """Đọc danh sách cố định, chuẩn hóa NFC; chặn tệp rỗng hoặc mục trùng sau chuẩn hóa."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    items = [_nfc(line) for line in lines if line.strip()]
    if not items or len(items) != len(set(items)):
        raise ValueError(f"Danh sách chia tập {path} rỗng hoặc có mục trùng sau chuẩn hóa NFC")
    return items


def viquad_row_to_sample(row: Mapping[str, Any]) -> dict[str, Any]:
    """Chuyển một dòng ViQuAD thô (`title, context, question, id, answers{text, answer_start}, is_impossible`).

    Câu `is_impossible` có `answers = []`. Dòng có `answers = None` (tập test không nhãn) báo `ValueError`.
    """
    impossible = bool(row["is_impossible"])
    raw_answers = row.get("answers")
    if raw_answers is None:
        raise ValueError(f"Mẫu {row.get('id')!r} không có nhãn (answers=None): không dùng để huấn luyện hoặc chấm")
    texts = [] if impossible else [str(t) for t in raw_answers["text"]]
    starts = [] if impossible else [int(s) for s in raw_answers["answer_start"]]
    if len(texts) != len(starts):
        raise ValueError(f"Mẫu {row.get('id')!r}: {len(texts)} đáp án nhưng {len(starts)} vị trí bắt đầu")
    return {
        "qid": str(row["id"]),
        "question": str(row["question"]),
        "answers": texts,
        "answer_starts": starts,
        "positive_ids": [],
        "is_impossible": impossible,
        "domain": "wiki",
        "title": _nfc(str(row["title"])),
        "context": str(row["context"]),
    }


def load_viquad_samples(path: str | Path) -> list[dict[str, Any]]:
    """Nạp một tệp `data/raw/viquad/*.jsonl` thành danh sách mẫu; qid trùng báo `ValueError`."""
    samples = [viquad_row_to_sample(row) for row in load_jsonl(path)]
    seen: set[str] = set()
    for sample in samples:
        if sample["qid"] in seen:
            raise ValueError(f"qid trùng trong {path}: {sample['qid']!r}")
        seen.add(sample["qid"])
    return samples


def compute_val_titles(titles: Iterable[str], *, val_ratio: float = 0.10, seed: int = 42) -> list[str]:
    """Tiêu đề Val nội bộ tính trong bộ nhớ, dùng lại `split_wiki_titles` của US1 để hai bên không bao giờ lệch nhau."""
    from src.retrieval.corpus_builder import split_wiki_titles

    _, val_titles = split_wiki_titles(list(titles), val_ratio=val_ratio, seed=seed)
    return val_titles


def split_train_val(
    samples: Sequence[Mapping[str, Any]], val_titles: Iterable[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách mẫu thành (train, val) theo tiêu đề bài; kiểm tra hai tập không chung bài viết và val không rỗng."""
    val_set = {_nfc(t) for t in val_titles}
    available = {_nfc(str(s["title"])) for s in samples}
    if not val_set & available:
        raise ValueError("Không tiêu đề Val nào xuất hiện trong dữ liệu train: danh sách chia tập không khớp bản tải")
    missing = val_set - available
    if missing:
        raise ValueError(f"{len(missing)} tiêu đề Val không có trong dữ liệu: {sorted(missing)[:3]!r}")
    train = [dict(s) for s in samples if _nfc(str(s["title"])) not in val_set]
    val = [dict(s) for s in samples if _nfc(str(s["title"])) in val_set]
    shared = {_nfc(str(s["title"])) for s in train} & {_nfc(str(s["title"])) for s in val}
    assert not shared, f"Train và Val chung bài viết: {sorted(shared)[:3]}"
    if not train or not val:
        raise ValueError(f"Chia tập rỗng: train={len(train)}, val={len(val)}")
    return train, val


def check_no_leakage(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Kiểm tra chống rò rỉ giữa ba tập theo `contracts/data-schemas.md` mục 4.2.

    `train` và `val` cùng tách từ `train.jsonl` nên không được chung `qid`, tiêu đề hay ngữ cảnh.
    `test` lấy từ `validation.jsonl` gốc vốn đánh số `id` độc lập với `train.jsonl` (trùng 1.223 `qid`
    của các bài khác nhau trên UIT-ViQuAD 2.0 thật), nên chỉ kiểm tra rời nhau theo tiêu đề và ngữ cảnh
    chuẩn hóa giữa `train`/`val` với `test`.

    Raises:
        AssertionError: `train`/`val` chung `qid`, hoặc bất kỳ cặp tập nào chung tiêu đề/ngữ cảnh chuẩn hóa.
    """
    train_qids = {str(s["qid"]) for s in train}
    val_qids = {str(s["qid"]) for s in val}
    assert not (train_qids & val_qids), "Train và Val chung qid"

    def contexts(part: Sequence[Mapping[str, Any]]) -> set[str]:
        return {_nfc(str(s["context"])) for s in part}

    def titles(part: Sequence[Mapping[str, Any]]) -> set[str]:
        return {_nfc(str(s["title"])) for s in part}

    train_titles, val_titles, test_titles = titles(train), titles(val), titles(test)
    train_contexts, val_contexts, test_contexts = contexts(train), contexts(val), contexts(test)

    assert not (train_titles & val_titles), "Train và Val chung tiêu đề"
    assert not (train_contexts & val_contexts), "Train và Val chung ngữ cảnh"
    assert not (train_titles & test_titles), "Train và Test chung tiêu đề"
    assert not (val_titles & test_titles), "Val và Test chung tiêu đề"
    assert not (train_contexts & test_contexts), "Train và Test chung ngữ cảnh"
    assert not (val_contexts & test_contexts), "Val và Test chung ngữ cảnh"

    return {
        "test_train_shared_titles": len(test_titles & train_titles),
        "test_val_shared_titles": len(test_titles & val_titles),
        "test_train_shared_contexts": len(test_contexts & train_contexts),
        "test_val_shared_contexts": len(test_contexts & val_contexts),
    }


@dataclass
class QADataSplits:
    """Ba tập mẫu và báo cáo kiểm tra (nguồn danh sách Val, số mẫu, số giao nhau với test)."""

    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    report: dict[str, Any] = field(default_factory=dict)


def load_viquad_splits(
    data_cfg: Mapping[str, Any],
    *,
    seed: int = 42,
    val_ratio: float = 0.10,
    root: str | Path = ".",
) -> QADataSplits:
    """Nạp ViQuAD theo khối `data` của `configs/qa_*.yaml` và chia Train/Val/Test.

    Args:
        data_cfg: cần `raw_dir`, `train_file`, `test_file`; tùy chọn `wiki_val_titles_path`, `wiki_test_qids_path`.
            `strict_splits=True` (nghiệm thu) bắt buộc cả hai danh sách tồn tại. Mặc định False
            (phát triển) cho phép tính Val trong bộ nhớ khi chưa có danh sách theo T033.
            Nếu đã cấu hình đường dẫn danh sách Test thì file luôn phải tồn tại ở cả hai chế độ.
        seed, val_ratio: dùng khi tính Val trong bộ nhớ (phải khớp `configs/corpus.yaml` của US1).
        root: thư mục gốc để suy ra đường dẫn tương đối.

    Raises:
        ValueError: danh sách không hợp lệ/không khớp, hoặc chế độ strict thiếu cấu hình danh sách.
        FileNotFoundError: danh sách Test đã cấu hình bị thiếu, hoặc strict thiếu file danh sách Val.
    """
    root_path = Path(root)
    strict = data_cfg.get("strict_splits", False)
    if not isinstance(strict, bool):
        raise ValueError("data.strict_splits phải là bool")
    for key in ("wiki_val_titles_path", "wiki_test_qids_path"):
        path = data_cfg.get(key)
        if strict and not path:
            raise ValueError(f"data.{key} bắt buộc khi strict_splits=True")
        if path and (strict or key == "wiki_test_qids_path") and not (root_path / path).is_file():
            raise FileNotFoundError(f"data.{key}: không tìm thấy file {root_path / path}")
    raw_dir = root_path / data_cfg["raw_dir"]
    train_all = load_viquad_samples(raw_dir / data_cfg["train_file"])
    test = load_viquad_samples(raw_dir / data_cfg["test_file"])

    titles_path = data_cfg.get("wiki_val_titles_path")
    titles_file = root_path / titles_path if titles_path else None
    if titles_file is not None and titles_file.is_file():
        val_titles, source = load_id_list(titles_file), str(titles_path)
    else:
        val_titles = compute_val_titles((s["title"] for s in train_all), val_ratio=val_ratio, seed=seed)
        source = f"tính trong bộ nhớ (seed={seed}, val_ratio={val_ratio})"
    train, val = split_train_val(train_all, val_titles)

    qids_path = data_cfg.get("wiki_test_qids_path")
    qids_file = root_path / qids_path if qids_path else None
    if qids_file is not None and qids_file.is_file():
        expected = set(load_id_list(qids_file))
        actual = {s["qid"] for s in test}
        if expected != actual:
            raise ValueError(
                f"{qids_path} ({len(expected)} qid) khác tập qid của {data_cfg['test_file']} ({len(actual)} qid)"
            )

    overlap = check_no_leakage(train, val, test)
    report = {
        "val_titles_source": source,
        "num_train": len(train),
        "num_val": len(val),
        "num_test": len(test),
        "num_val_titles": len({s["title"] for s in val}),
        "strict_splits": strict,
        **overlap,
    }
    return QADataSplits(train=train, val=val, test=test, report=report)
