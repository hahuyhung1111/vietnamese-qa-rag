"""Pipeline xây dựng kho tài liệu đa miền `corpus.jsonl`, các tập đánh giá và kiểm định chống rò rỉ (T017).

Người sở hữu: Nguyễn Bảo Duy

Đây là **nơi duy nhất** trong hệ thống thực hiện chia tập và xuất các tệp khóa danh sách ID
cố định vào `data/splits/` (`wiki_val_titles.txt`, `wiki_test_qids.txt`, `law_val_qids.txt`,
`law_test_qids.txt`) để commit vào Git theo Nguyên tắc II & VI của Hiến pháp.

Tuân thủ đầy đủ đặc tả tại:
- `specs/001-vietnamese-qa-rag/data-model.md` (`CorpusChunk`, `EvaluationSample`)
- `specs/001-vietnamese-qa-rag/contracts/data-schemas.md` (mục 1, 2, 4)
"""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.retrieval.chunker import (
    chunk_document,
    chunk_legal_article,
    parse_vnu_regulation_articles,
)
from src.retrieval.tokenizers import normalize_nfc
from src.runtime import (
    load_jsonl,
    save_jsonl,
    validate_corpus_chunk,
    validate_evaluation_sample,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


def normalize_question_key(question: str) -> str:
    """Chuẩn hóa câu hỏi (Unicode NFC + chữ thường + gộp khoảng trắng) để khử trùng lặp và kiểm rò rỉ."""
    return normalize_nfc(question).lower()


def split_wiki_titles(
    titles: Sequence[str],
    *,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Tách tập tiêu đề bài viết Wikipedia/ViQuAD tất định không rò rỉ ngữ cảnh.

    Thuật toán cố định dùng chung giữa US1 và US2 (`contracts/data-schemas.md` mục 4.1):
        1. Chuẩn hóa Unicode NFC toàn bộ `title` và loại chuỗi rỗng.
        2. Lấy `unique_titles = sorted(set(cleaned))`.
        3. Xáo tại chỗ bằng `random.Random(seed).shuffle(unique_titles)`.
        4. Chọn `n_val = max(1, int(len(unique_titles) * val_ratio))` (nếu có ít nhất 2 bài).
        5. `val_titles = unique_titles[:n_val]`, `train_titles = unique_titles[n_val:]`.

    Args:
        titles: Danh sách tiêu đề bài viết trong `UIT-ViQuAD 2.0 train`.
        val_ratio: Tỷ lệ tách tập thẩm định nội bộ (mặc định `0.10`).
        seed: Hạt giống ngẫu nhiên cố định (mặc định `42`).

    Returns:
        Cặp `(train_titles, val_titles)` rời nhau hoàn toàn.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong (0, 1), nhận được {val_ratio!r}")

    cleaned = [normalize_nfc(t) for t in titles if isinstance(t, str) and normalize_nfc(t)]
    unique_titles = sorted(set(cleaned))
    if len(unique_titles) < 2:
        raise ValueError(
            f"Cần ít nhất 2 tiêu đề bài viết duy nhất để tách train/val, nhận được {len(unique_titles)}"
        )

    rng = random.Random(seed)
    rng.shuffle(unique_titles)

    n_val = max(1, int(len(unique_titles) * val_ratio))
    n_val = min(n_val, len(unique_titles) - 1)
    val_titles = unique_titles[:n_val]
    train_titles = unique_titles[n_val:]
    return train_titles, val_titles


def _deduplicate_or_validate_qids(
    samples: Sequence[dict[str, Any]],
    split_name: str,
) -> list[dict[str, Any]]:
    """Kiểm định tính duy nhất của `EvaluationSample.qid` trong một tập dữ liệu (T064).

    - Nếu gặp hai bản ghi trùng `qid` nhưng hoàn toàn giống nhau: giữ lại bản đầu tiên.
    - Nếu gặp hai bản ghi trùng `qid` nhưng khác nội dung/nhãn: ném `ValueError` ngay lập tức.
    """
    seen: dict[str, dict[str, Any]] = {}
    deduped: list[dict[str, Any]] = []
    for sample in samples:
        qid = str(sample["qid"])
        if qid in seen:
            if seen[qid] == sample:
                continue
            raise ValueError(
                f"Phát hiện qid trùng lặp nhưng khác nội dung/nhãn trong tập {split_name!r}: qid={qid!r}"
            )
        seen[qid] = sample
        deduped.append(sample)
    return deduped


def assert_no_data_leakage(
    *,
    wiki_train_titles: Iterable[str],
    wiki_val_titles: Iterable[str],
    law_train_questions: Iterable[str],
    law_val_questions: Iterable[str],
    law_test_questions: Iterable[str],
    eval_positive_ids: Iterable[str],
    corpus_ids: set[str] | frozenset[str],
    wiki_test_titles: Iterable[str] | None = None,
    wiki_train_positive_ids: Iterable[str] | None = None,
    wiki_test_positive_ids: Iterable[str] | None = None,
    wiki_train_contexts: Iterable[str] | None = None,
    wiki_val_contexts: Iterable[str] | None = None,
    wiki_test_contexts: Iterable[str] | None = None,
    strict_wiki_test_titles: bool = True,
) -> None:
    """Kiểm định tự động toàn bộ bất biến chống rò rỉ dữ liệu theo `contracts/data-schemas.md` mục 4.2.

    Các bất biến bắt buộc:
        1. `set(wiki_train_titles)` và `set(wiki_val_titles)` (chuẩn hóa NFC) rời nhau hoàn toàn.
        2. Khi có `wiki_test_titles` (mặc định `strict_wiki_test_titles=True`):
           `wiki_train_titles` và `wiki_val_titles` đều phải rời nhau với `wiki_test_titles`.
        3. Khi có `wiki_train_positive_ids` và `wiki_test_positive_ids`:
           tập `positive_ids` huấn luyện và kiểm thử cuối phải rời nhau hoàn toàn.
        4. Khi có `wiki_test_contexts` (T066): ngữ cảnh chuẩn hóa của `wiki_train` và `wiki_val`
           phải rời nhau với `wiki_test_contexts`, kể cả khi mang tiêu đề khác nhau.
        5. `law_test_questions` không chứa câu hỏi trùng lặp sau chuẩn hóa `normalize_question_key`.
        6. `law_train_questions` và `law_test_questions` rời nhau sau chuẩn hóa.
        7. `law_val_questions` và `law_test_questions` rời nhau sau chuẩn hóa.
        8. Mọi `pid` trong `eval_positive_ids` phải tồn tại trong `corpus_ids`.

    Raises:
        AssertionError: Nếu phát hiện bất kỳ vi phạm rò rỉ hoặc tham chiếu không tồn tại nào.
    """
    norm_wiki_train = {normalize_nfc(t) for t in wiki_train_titles if normalize_nfc(t)}
    norm_wiki_val = {normalize_nfc(t) for t in wiki_val_titles if normalize_nfc(t)}
    overlap_wiki_tv = norm_wiki_train & norm_wiki_val
    assert not overlap_wiki_tv, (
        f"Phát hiện rò rỉ tiêu đề giữa wiki_train và wiki_val ({len(overlap_wiki_tv)} bài): "
        f"{sorted(overlap_wiki_tv)[:5]}"
    )

    if strict_wiki_test_titles and wiki_test_titles is not None:
        norm_wiki_test = {normalize_nfc(t) for t in wiki_test_titles if normalize_nfc(t)}
        overlap_wiki_train_test = norm_wiki_train & norm_wiki_test
        assert not overlap_wiki_train_test, (
            f"Phát hiện rò rỉ tiêu đề giữa wiki_train và wiki_test ({len(overlap_wiki_train_test)} bài): "
            f"{sorted(overlap_wiki_train_test)[:5]}"
        )
        overlap_wiki_val_test = norm_wiki_val & norm_wiki_test
        assert not overlap_wiki_val_test, (
            f"Phát hiện rò rỉ tiêu đề giữa wiki_val và wiki_test ({len(overlap_wiki_val_test)} bài): "
            f"{sorted(overlap_wiki_val_test)[:5]}"
        )

    if wiki_train_positive_ids is not None and wiki_test_positive_ids is not None:
        train_pos = set(wiki_train_positive_ids)
        test_pos = set(wiki_test_positive_ids)
        overlap_pos = train_pos & test_pos
        assert not overlap_pos, (
            f"Phát hiện rò rỉ positive_ids giữa wiki_train và wiki_test ({len(overlap_pos)} đoạn): "
            f"{sorted(overlap_pos)[:5]}"
        )

    if wiki_test_contexts is not None:
        norm_test_ctx = {
            normalize_question_key(c) for c in wiki_test_contexts if normalize_nfc(c)
        }
        if wiki_train_contexts is not None:
            norm_train_ctx = {
                normalize_question_key(c) for c in wiki_train_contexts if normalize_nfc(c)
            }
            overlap_tr_ctx = norm_train_ctx & norm_test_ctx
            assert not overlap_tr_ctx, (
                f"Phát hiện rò rỉ ngữ cảnh trùng giữa wiki_train và wiki_test ({len(overlap_tr_ctx)} đoạn)"
            )
        if wiki_val_contexts is not None:
            norm_val_ctx = {
                normalize_question_key(c) for c in wiki_val_contexts if normalize_nfc(c)
            }
            overlap_va_ctx = norm_val_ctx & norm_test_ctx
            assert not overlap_va_ctx, (
                f"Phát hiện rò rỉ ngữ cảnh trùng giữa wiki_val và wiki_test ({len(overlap_va_ctx)} đoạn)"
            )

    norm_law_test_list = [normalize_question_key(q) for q in law_test_questions if normalize_nfc(q)]
    norm_law_test_set = set(norm_law_test_list)
    assert len(norm_law_test_list) == len(norm_law_test_set), (
        f"law_test còn chứa câu hỏi trùng lặp: tổng {len(norm_law_test_list)} vs "
        f"duy nhất {len(norm_law_test_set)}"
    )

    norm_law_train_set = {
        normalize_question_key(q) for q in law_train_questions if normalize_nfc(q)
    }
    overlap_law_tr_te = norm_law_train_set & norm_law_test_set
    assert not overlap_law_tr_te, (
        f"Phát hiện rò rỉ câu hỏi giữa law_train và law_test ({len(overlap_law_tr_te)} câu): "
        f"{sorted(overlap_law_tr_te)[:5]}"
    )

    norm_law_val_set = {normalize_question_key(q) for q in law_val_questions if normalize_nfc(q)}
    overlap_law_va_te = norm_law_val_set & norm_law_test_set
    assert not overlap_law_va_te, (
        f"Phát hiện rò rỉ câu hỏi giữa law_val và law_test ({len(overlap_law_va_te)} câu): "
        f"{sorted(overlap_law_va_te)[:5]}"
    )

    missing_pids = sorted({pid for pid in eval_positive_ids if pid not in corpus_ids})
    assert not missing_pids, (
        f"Phát hiện {len(missing_pids)} positive_ids không tồn tại trong corpus.jsonl: "
        f"{missing_pids[:10]}"
    )


def write_split_ids(path: str | Path, items: Sequence[str]) -> None:
    """Ghi danh sách ID/tiêu đề chia tập cố định (mỗi dòng 1 mục, UTF-8 NFC) để commit vào Git."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [normalize_nfc(str(item)).strip() for item in items if normalize_nfc(str(item)).strip()]
    file_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _extract_viquad_answers(raw_answers: Any) -> list[str]:
    """Chuẩn hóa cột `answers` của UIT-ViQuAD 2.0 (dạng dict `{'text': [...]}` hoặc `list[str]`)."""
    if raw_answers is None:
        return []
    if isinstance(raw_answers, Mapping):
        texts = raw_answers.get("text", [])
    elif isinstance(raw_answers, list):
        texts = raw_answers
    else:
        return []

    deduped: list[str] = []
    seen: set[str] = set()
    for ans in texts:
        cleaned = normalize_nfc(str(ans))
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


def _extract_boundary_preserving_window(
    context: str,
    answer: str,
    *,
    chunk_size: int,
) -> str:
    """Trích một cửa sổ văn bản lấy đáp án làm tâm để bảo toàn trọn vẹn đáp án vắt ranh giới chunk."""
    norm_ctx = normalize_nfc(context)
    norm_ans = normalize_nfc(answer)
    lower_ctx = norm_ctx.lower()
    lower_ans = norm_ans.lower()

    char_pos = lower_ctx.find(lower_ans)
    if char_pos < 0:
        raise ValueError(f"Không tìm thấy đáp án {answer!r} trong ngữ cảnh gốc")

    prefix_words = norm_ctx[:char_pos].split()
    ans_words = norm_ans.split()
    all_words = norm_ctx.split()

    ans_start_word = len(prefix_words)
    ans_end_word = min(len(all_words), ans_start_word + max(1, len(ans_words)))

    window_size = max(chunk_size, ans_end_word - ans_start_word + 2)
    extra = max(0, window_size - (ans_end_word - ans_start_word))
    left_pad = extra // 2
    start_word = max(0, ans_start_word - left_pad)
    end_word = min(len(all_words), start_word + window_size)
    if end_word < ans_end_word:
        end_word = ans_end_word
        start_word = max(0, end_word - window_size)

    window_text = " ".join(all_words[start_word:end_word])
    if lower_ans not in window_text.lower():
        # Phòng trường hợp đáp án dính liền dấu câu ở biên từ
        start_word = max(0, start_word - 2)
        end_word = min(len(all_words), end_word + 2)
        window_text = " ".join(all_words[start_word:end_word])

    if lower_ans not in window_text.lower():
        raise ValueError(
            f"Không thể tạo đoạn bảo toàn đáp án vắt ranh giới cho đáp án {answer!r}"
        )
    return window_text


def _match_answer_chunks(
    chunks: list[dict[str, Any]],
    answers: Sequence[str],
    *,
    full_context: str,
    chunk_size: int = 384,
    extra_chunks_sink: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Tìm các `chunk_id` thực sự chứa đáp án chuẩn (T063).

    Quy tắc nghiêm ngặt:
        1. Nếu có ít nhất một chunk hiện tại chứa đáp án -> chỉ trả về đúng các `chunk_id` đó.
        2. Nếu không chunk nào chứa đáp án nhưng đáp án có tồn tại trong `full_context`
           (đáp án vắt qua ranh giới giữa hai chunk) -> tạo thêm đúng một đoạn bảo toàn đáp án
           (giữ nguyên `title`, `domain`, `source`) và trả về `[new_chunk_id]`.
        3. Nếu đáp án hoàn toàn không tồn tại trong `full_context` -> ném `ValueError` thay vì
           gán bừa toàn bộ chunk làm `positive_ids`.
    """
    if not chunks:
        raise ValueError("Danh sách chunks rỗng, không thể gán positive_ids")
    if not answers:
        raise ValueError("Danh sách answers rỗng cho câu hỏi có đáp án")

    lowered_answers = [normalize_nfc(ans).lower() for ans in answers if normalize_nfc(ans)]
    if not lowered_answers:
        raise ValueError("Danh sách answers không chứa chuỗi hợp lệ")

    matched = [
        str(c["id"])
        for c in chunks
        if any(ans in str(c["text"]).lower() for ans in lowered_answers)
    ]
    if matched:
        return matched

    # Kiểm tra xem đáp án có nằm trong ngữ cảnh gốc nhưng bị cắt ngang ranh giới chunk không
    norm_full = normalize_nfc(full_context)
    norm_full_lower = norm_full.lower()
    spanning_answer = next(
        (ans for ans in answers if normalize_nfc(ans).lower() in norm_full_lower),
        None,
    )
    if spanning_answer is None:
        raise ValueError(
            f"Không tìm thấy bằng chứng cho bất kỳ đáp án nào {list(answers)!r} trong ngữ cảnh gốc"
        )

    # Tạo đoạn bảo toàn đáp án vắt ranh giới (tái sử dụng nếu đã từng tạo đoạn y hệt)
    window_text = _extract_boundary_preserving_window(
        norm_full,
        spanning_answer,
        chunk_size=chunk_size,
    )
    for existing in chunks:
        if existing["text"] == window_text:
            return [str(existing["id"])]

    template = chunks[0]
    base_prefix = str(template["id"]).rsplit("_", 1)[0]
    new_chunk = validate_corpus_chunk(
        {
            "id": f"{base_prefix}_{len(chunks)}",
            "title": template["title"],
            "text": window_text,
            "domain": template["domain"],
            "source": template["source"],
        }
    )
    chunks.append(new_chunk)
    if extra_chunks_sink is not None:
        extra_chunks_sink.append(new_chunk)
    return [str(new_chunk["id"])]


def build_viquad_domain(
    viquad_dir: str | Path,
    *,
    source_name: str = "taidng/UIT-ViQuAD2.0",
    chunk_size: int = 384,
    chunk_overlap: int = 50,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Chuẩn hóa UIT-ViQuAD 2.0 thành các chunk `wiki` và 3 tập `wiki_{train_qa,val,test}`.

    - Tập `validation.jsonl` gốc được đóng băng nguyên vẹn làm `wiki_test` (không thay đổi nhãn).
    - Tập `train.jsonl` gốc được tách theo `title` bài viết (`split_wiki_titles`) thành
      `wiki_train_qa` (90%) và `wiki_val` (10%).
    - Kiểm định tính duy nhất của `qid` trên từng tập trước khi trả về.
    """
    base_dir = Path(viquad_dir)
    train_rows = load_jsonl(base_dir / "train.jsonl")
    val_orig_rows = load_jsonl(base_dir / "validation.jsonl")

    # Khử trùng lặp ngữ cảnh theo cặp (title_nfc, context_nfc) trên toàn bộ ViQuAD
    context_to_chunks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    all_chunks: list[dict[str, Any]] = []
    doc_counter = 0

    def _register_context(title: str, context: str) -> list[dict[str, Any]]:
        nonlocal doc_counter
        key = (normalize_nfc(title), normalize_nfc(context))
        if key not in context_to_chunks:
            doc_id = f"vq{doc_counter:06d}"
            doc_counter += 1
            chunks = chunk_document(
                doc_id=doc_id,
                title=key[0],
                text=key[1],
                domain="wiki",
                source=source_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            context_to_chunks[key] = chunks
            all_chunks.extend(chunks)
        return context_to_chunks[key]

    train_titles_raw = [
        normalize_nfc(str(row.get("title", "")))
        for row in train_rows
        if normalize_nfc(str(row.get("title", "")))
    ]
    wiki_train_titles, wiki_val_titles = split_wiki_titles(
        train_titles_raw, val_ratio=val_ratio, seed=seed
    )
    val_title_set = set(wiki_val_titles)

    wiki_train_qa: list[dict[str, Any]] = []
    wiki_val: list[dict[str, Any]] = []
    wiki_test: list[dict[str, Any]] = []
    wiki_test_titles: set[str] = set()
    wiki_train_contexts: set[str] = set()
    wiki_val_contexts: set[str] = set()
    wiki_test_contexts: set[str] = set()

    # T067: Theo dõi dấu vân tay bản ghi gốc (norm_title, norm_context, sample) theo từng tập
    # trước khi lược bỏ title/context để phát hiện xung đột qid kể cả khi is_impossible=True.
    seen_raw_by_split: dict[str, dict[str, tuple[str, str, dict[str, Any]]]] = {
        "wiki_train_qa": {},
        "wiki_val": {},
        "wiki_test": {},
    }

    def _row_to_sample(row: Mapping[str, Any], fallback_qid: str) -> tuple[str, str, dict[str, Any]] | None:
        title = normalize_nfc(str(row.get("title", "")))
        context = normalize_nfc(str(row.get("context", "")))
        question = normalize_nfc(str(row.get("question", "")))
        if not title or not context or not question:
            return None

        chunks = _register_context(title, context)
        if not chunks:
            return None

        qid = normalize_nfc(str(row.get("id", ""))) or fallback_qid
        is_impossible = bool(row.get("is_impossible", False))
        answers = [] if is_impossible else _extract_viquad_answers(row.get("answers"))
        if not is_impossible and not answers:
            raise ValueError(
                f"Mẫu ViQuAD qid={qid!r} có is_impossible=False nhưng thiếu đáp án chuẩn; "
                "không tự ý đổi nhãn mẫu."
            )

        positive_ids = (
            []
            if is_impossible
            else _match_answer_chunks(
                chunks,
                answers,
                full_context=context,
                chunk_size=chunk_size,
                extra_chunks_sink=all_chunks,
            )
        )

        sample = validate_evaluation_sample(
            {
                "qid": qid,
                "question": question,
                "answers": answers,
                "positive_ids": positive_ids,
                "is_impossible": is_impossible,
                "domain": "wiki",
            }
        )
        return title, context, sample

    def _append_checked(
        split_name: str,
        target_list: list[dict[str, Any]],
        context_sink: set[str],
        parsed: tuple[str, str, dict[str, Any]],
    ) -> None:
        title, context, sample = parsed
        qid = str(sample["qid"])
        fingerprint = (title, context, sample)
        registry = seen_raw_by_split[split_name]
        if qid in registry:
            if registry[qid] == fingerprint:
                return
            raise ValueError(
                f"Phát hiện qid trùng lặp nhưng khác ngữ cảnh/nội dung/nhãn trong tập "
                f"{split_name!r}: qid={qid!r}"
            )
        registry[qid] = fingerprint
        target_list.append(sample)
        context_sink.add(context)

    for idx, row in enumerate(train_rows):
        parsed = _row_to_sample(row, fallback_qid=f"viquad_train_{idx:06d}")
        if parsed is None:
            continue
        title = parsed[0]
        if title in val_title_set:
            _append_checked("wiki_val", wiki_val, wiki_val_contexts, parsed)
        else:
            _append_checked("wiki_train_qa", wiki_train_qa, wiki_train_contexts, parsed)

    for idx, row in enumerate(val_orig_rows):
        parsed = _row_to_sample(row, fallback_qid=f"viquad_test_{idx:06d}")
        if parsed is None:
            continue
        wiki_test_titles.add(parsed[0])
        _append_checked("wiki_test", wiki_test, wiki_test_contexts, parsed)

    return {
        "chunks": all_chunks,
        "wiki_train_qa": wiki_train_qa,
        "wiki_val": wiki_val,
        "wiki_test": wiki_test,
        "wiki_train_titles": wiki_train_titles,
        "wiki_val_titles": wiki_val_titles,
        "wiki_test_titles": sorted(wiki_test_titles),
        "wiki_train_contexts": wiki_train_contexts,
        "wiki_val_contexts": wiki_val_contexts,
        "wiki_test_contexts": wiki_test_contexts,
        "all_viquad_titles": set(wiki_train_titles) | set(wiki_val_titles) | wiki_test_titles,
    }


def build_wikipedia_distractors(
    *,
    num_articles: int,
    excluded_titles: set[str],
    dataset_name: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.vi",
    source_name: str = "wikimedia/wikipedia:20231101.vi",
    chunk_size: int = 384,
    chunk_overlap: int = 50,
    local_jsonl_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Nạp bài viết nhiễu từ Wikipedia tiếng Việt (lọc bỏ 100% bài trùng `title` với ViQuAD).

    Ưu tiên đọc từ `local_jsonl_path` nếu tồn tại; ngược lại dùng `datasets.load_dataset(..., streaming=True)`
    để chỉ lấy đúng `num_articles` bài viết cần thiết mà không tải toàn bộ dump.
    """
    if num_articles <= 0:
        return []

    excluded_norm = {normalize_nfc(t).lower() for t in excluded_titles}
    seen_titles: set[str] = set()

    if local_jsonl_path is not None and Path(local_jsonl_path).is_file():
        stream: Iterable[Mapping[str, Any]] = load_jsonl(local_jsonl_path)
    else:
        from datasets import load_dataset

        stream = load_dataset(dataset_name, dataset_config, split="train", streaming=True)

    chunks: list[dict[str, Any]] = []
    collected_articles = 0

    for row in stream:
        if collected_articles >= num_articles:
            break
        title = normalize_nfc(str(row.get("title", "")))
        text = normalize_nfc(str(row.get("text", "")))
        if not title or not text:
            continue

        title_key = title.lower()
        if title_key in excluded_norm or title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        article_chunks = chunk_document(
            doc_id=f"wp{collected_articles:06d}",
            title=title,
            text=text,
            domain="wiki",
            source=source_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if article_chunks:
            chunks.extend(article_chunks)
            collected_articles += 1

    if collected_articles < num_articles:
        raise ValueError(
            f"Nguồn Wikipedia chỉ cung cấp {collected_articles} bài viết nhiễu hợp lệ, "
            f"ít hơn yêu cầu cấu hình wiki_distractors={num_articles}"
        )

    return chunks


def _extract_zalo_qrels(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Gom bảng qrels Zalo Legal về ánh xạ `{qid: [raw_doc_id, ...]}` (chỉ giữ nhãn dương tính)."""
    qrels: dict[str, list[str]] = {}
    for row in rows:
        score = row.get("score", 1)
        if isinstance(score, (int, float)) and score <= 0:
            continue
        qid = normalize_nfc(str(row.get("query-id", row.get("qid", row.get("query_id", "")))))
        doc_id = normalize_nfc(
            str(row.get("corpus-id", row.get("doc_id", row.get("corpus_id", ""))))
        )
        if not qid or not doc_id:
            continue
        bucket = qrels.setdefault(qid, [])
        if doc_id not in bucket:
            bucket.append(doc_id)
    return qrels


def build_zalo_legal_domain(
    zalo_dir: str | Path,
    *,
    source_name: str = "GreenNode/zalo-ai-legal-text-retrieval-vn",
    chunk_size: int = 384,
    chunk_overlap: int = 50,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Chuẩn hóa Zalo AI Legal (>60.000 điều luật) kèm khử trùng lặp câu hỏi & loại bỏ 100% giao train/test."""
    base_dir = Path(zalo_dir)
    corpus_rows = load_jsonl(base_dir / "corpus.jsonl")
    query_rows = load_jsonl(base_dir / "queries.jsonl")
    qrels_train = _extract_zalo_qrels(load_jsonl(base_dir / "qrels_train.jsonl"))
    qrels_test = _extract_zalo_qrels(load_jsonl(base_dir / "qrels_test.jsonl"))

    # 1. Phân đoạn toàn bộ điều luật và lưu ánh xạ raw_doc_id -> danh sách chunk_id
    all_chunks: list[dict[str, Any]] = []
    doc_to_chunk_ids: dict[str, list[str]] = {}

    for idx, row in enumerate(corpus_rows):
        raw_id = normalize_nfc(str(row.get("_id", row.get("id", row.get("cid", f"{idx:06d}")))))
        title = normalize_nfc(str(row.get("title", ""))) or f"Điều luật {raw_id}"
        text = normalize_nfc(str(row.get("text", "")))
        if not text:
            continue

        safe_doc_id = raw_id.replace("/", "_").replace(" ", "_")
        doc_chunks = chunk_legal_article(
            doc_id=safe_doc_id,
            law_name=title,
            article_title="",
            text=text,
            source=source_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if doc_chunks:
            all_chunks.extend(doc_chunks)
            doc_to_chunk_ids[raw_id] = [str(c["id"]) for c in doc_chunks]

    # 2. Nạp queries.jsonl (khử trùng lặp theo qid và chuẩn hóa NFC)
    qid_to_question: dict[str, str] = {}
    for row in query_rows:
        qid = normalize_nfc(str(row.get("_id", row.get("qid", row.get("id", "")))))
        question = normalize_nfc(str(row.get("text", row.get("question", ""))))
        if qid and question and qid not in qid_to_question:
            qid_to_question[qid] = question

    # 3. Xác định tập câu hỏi giao giữa train và test (cả theo qid lẫn nội dung câu hỏi chuẩn hóa)
    train_norm_qs = {
        normalize_question_key(qid_to_question[qid])
        for qid in qrels_train
        if qid in qid_to_question
    }
    test_norm_qs = {
        normalize_question_key(qid_to_question[qid])
        for qid in qrels_test
        if qid in qid_to_question
    }
    leaked_norm_qs = train_norm_qs & test_norm_qs
    leaked_qids = set(qrels_train.keys()) & set(qrels_test.keys())

    def _build_clean_samples(qrels_map: Mapping[str, list[str]]) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        seen_norm_q: set[str] = set()
        for qid in sorted(qrels_map.keys()):
            if qid in leaked_qids or qid not in qid_to_question:
                continue
            question = qid_to_question[qid]
            norm_q = normalize_question_key(question)
            if norm_q in leaked_norm_qs or norm_q in seen_norm_q:
                continue

            pos_chunk_ids: list[str] = []
            for raw_doc_id in qrels_map[qid]:
                for cid in doc_to_chunk_ids.get(raw_doc_id, []):
                    if cid not in pos_chunk_ids:
                        pos_chunk_ids.append(cid)
            if not pos_chunk_ids:
                continue

            seen_norm_q.add(norm_q)
            samples.append(
                validate_evaluation_sample(
                    {
                        "qid": qid,
                        "question": question,
                        "answers": [],
                        "positive_ids": pos_chunk_ids,
                        "is_impossible": False,
                        "domain": "law",
                    }
                )
            )
        return samples

    clean_train_all = _build_clean_samples(qrels_train)
    law_test = _deduplicate_or_validate_qids(_build_clean_samples(qrels_test), "law_test")

    # 4. Tách tất định 10% law_val từ tập train sạch
    rng = random.Random(seed)
    train_indices = list(range(len(clean_train_all)))
    rng.shuffle(train_indices)

    if len(train_indices) >= 2:
        n_val = max(1, int(len(train_indices) * val_ratio))
        n_val = min(n_val, len(train_indices) - 1)
    else:
        n_val = 0

    val_idx_set = set(train_indices[:n_val])
    law_val = _deduplicate_or_validate_qids(
        [clean_train_all[i] for i in range(len(clean_train_all)) if i in val_idx_set],
        "law_val",
    )
    law_train = _deduplicate_or_validate_qids(
        [clean_train_all[i] for i in range(len(clean_train_all)) if i not in val_idx_set],
        "law_train",
    )

    return {
        "chunks": all_chunks,
        "law_train": law_train,
        "law_val": law_val,
        "law_test": law_test,
        "removed_overlap_questions": len(leaked_norm_qs),
    }


def build_edu_domain(
    input_path: str | Path,
    *,
    title_prefix: str = "Quy chế đào tạo ĐHQGHN (QĐ 3626)",
    source_name: str = "QĐ 3626/QĐ-ĐHQGHN",
    chunk_size: int = 384,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Đọc văn bản quy chế đào tạo ĐHQGHN (`.pdf`, `.html`, `.txt`) và phân đoạn theo Chương/Điều."""
    path = Path(input_path)
    if not path.is_file():
        logger.warning("Không tìm thấy tệp dữ liệu miền Giáo dục: %s; bỏ qua miền edu.", path)
        return []

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import fitz  # pymupdf

        with fitz.open(path) as doc:
            raw_text = "\n".join(page.get_text("text") for page in doc)
    elif suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        raw_text = soup.get_text(separator="\n")
    else:
        raw_text = path.read_text(encoding="utf-8")

    return parse_vnu_regulation_articles(
        raw_text,
        title_prefix=title_prefix,
        source=source_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def build_edu_eval_samples(
    eval_input_path: str | Path,
    *,
    edu_chunk_ids: set[str] | frozenset[str],
) -> list[dict[str, Any]]:
    """Nạp và kiểm định bộ câu hỏi đánh giá miền Giáo dục đã biên soạn (T065).

    Không tự tạo câu hỏi hoặc nhãn giả; mọi bản ghi phải tuân thủ `EvaluationSample`,
    mang `domain == "edu"`, `qid` duy nhất và mọi `positive_ids` đều thuộc `edu_chunk_ids`.
    """
    path = Path(eval_input_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp bộ câu hỏi đánh giá miền Giáo dục: {path}"
        )

    raw_rows = load_jsonl(path)
    validated: list[dict[str, Any]] = []
    for row in raw_rows:
        sample = validate_evaluation_sample(row, valid_chunk_ids=edu_chunk_ids)
        if sample["domain"] != "edu":
            raise ValueError(
                f"Mẫu đánh giá miền Giáo dục qid={sample['qid']!r} có domain={sample['domain']!r}, "
                "bắt buộc phải là 'edu'"
            )
        validated.append(sample)

    return _deduplicate_or_validate_qids(validated, "edu_eval")


def build_corpus_pipeline(
    config: Mapping[str, Any],
    *,
    mock_mode: bool = False,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline chuẩn hóa kho tài liệu, kiểm định chống rò rỉ và xuất tệp JSONL/splits.

    Args:
        config: Từ điển cấu hình nạp từ `configs/corpus.yaml`.
        mock_mode: Nếu `True`, chạy kiểm định nhanh trên `tests/fixtures/` và ghi ra `output_dir`
            (không ghi đè `data/processed/` và `data/splits/` thật).

    Returns:
        Từ điển thống kê số lượng chunk, số mẫu từng tập và trạng thái kiểm định chống rò rỉ.
    """
    exp_cfg = config.get("experiment", {})
    seed = int(exp_cfg.get("seed", 42))
    chunk_size = int(config.get("chunk_size", 384))
    chunk_overlap = int(config.get("chunk_overlap", 50))
    val_ratio = float(config.get("val_ratio", 0.10))
    wiki_distractors_n = int(config.get("wiki_distractors", 5000))

    if mock_mode:
        fixtures_dir = REPO_ROOT / "tests" / "fixtures"
        mock_corpus = [
            validate_corpus_chunk(r) for r in load_jsonl(fixtures_dir / "mock_corpus.jsonl")
        ]
        corpus_ids = {c["id"] for c in mock_corpus}
        mock_wiki = _deduplicate_or_validate_qids(
            [
                validate_evaluation_sample(r, valid_chunk_ids=corpus_ids)
                for r in load_jsonl(fixtures_dir / "mock_wiki_eval.jsonl")
            ],
            "mock_wiki_eval",
        )
        mock_law = _deduplicate_or_validate_qids(
            [
                validate_evaluation_sample(r, valid_chunk_ids=corpus_ids)
                for r in load_jsonl(fixtures_dir / "mock_law_eval.jsonl")
            ],
            "mock_law_eval",
        )

        wiki_titles = [c["title"] for c in mock_corpus if c["domain"] == "wiki"]
        wiki_train_titles, wiki_val_titles = split_wiki_titles(
            wiki_titles, val_ratio=val_ratio, seed=seed
        )
        all_eval_pids = [pid for s in (mock_wiki + mock_law) for pid in s["positive_ids"]]

        assert_no_data_leakage(
            wiki_train_titles=wiki_train_titles,
            wiki_val_titles=wiki_val_titles,
            law_train_questions=[],
            law_val_questions=[],
            law_test_questions=[s["question"] for s in mock_law],
            eval_positive_ids=all_eval_pids,
            corpus_ids=corpus_ids,
        )

        out_dir = Path(exp_cfg.get("output_dir", "outputs/corpus_build")) / "mock"
        save_jsonl(out_dir / "corpus.jsonl", mock_corpus)
        save_jsonl(out_dir / "wiki_test.jsonl", mock_wiki)
        save_jsonl(out_dir / "law_test.jsonl", mock_law)
        return {
            "mode": "mock",
            "num_chunks": len(mock_corpus),
            "num_wiki_eval": len(mock_wiki),
            "num_law_eval": len(mock_law),
            "anti_leakage_passed": True,
            "output_dir": str(out_dir),
        }

    sources_cfg = config.get("sources", {})
    outputs_cfg = config.get("outputs", {})

    wiki_cfg = sources_cfg.get("wiki", {})
    law_cfg = sources_cfg.get("law", {})
    edu_cfg = sources_cfg.get("edu", {})

    # 1. Miền Bách khoa: UIT-ViQuAD 2.0 + Wikipedia nhiễu
    viquad_res = build_viquad_domain(
        viquad_dir=wiki_cfg.get("viquad_dir", "data/raw/viquad"),
        source_name=str(wiki_cfg.get("viquad_source_name", "taidng/UIT-ViQuAD2.0")),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        val_ratio=val_ratio,
        seed=seed,
    )
    wiki_distractor_chunks = build_wikipedia_distractors(
        num_articles=wiki_distractors_n,
        excluded_titles=viquad_res["all_viquad_titles"],
        dataset_name=str(wiki_cfg.get("wikipedia_dataset", "wikimedia/wikipedia")),
        dataset_config=str(wiki_cfg.get("wikipedia_config", "20231101.vi")),
        source_name=str(wiki_cfg.get("wikipedia_source_name", "wikimedia/wikipedia:20231101.vi")),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        local_jsonl_path=wiki_cfg.get("local_wikipedia_jsonl"),
    )

    # 2. Miền Pháp luật: Zalo AI Legal
    zalo_res = build_zalo_legal_domain(
        zalo_dir=law_cfg.get("zalo_dir", "data/raw/zalo_legal"),
        source_name=str(law_cfg.get("source_name", "GreenNode/zalo-ai-legal-text-retrieval-vn")),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        val_ratio=val_ratio,
        seed=seed,
    )

    # 3. Miền Giáo dục (tùy chọn mở rộng, không tự tạo câu hỏi giả khi thiếu bộ đánh giá)
    edu_chunks: list[dict[str, Any]] = []
    edu_eval_samples: list[dict[str, Any]] = []
    if bool(edu_cfg.get("enabled", False)):
        edu_chunks = build_edu_domain(
            input_path=edu_cfg.get("input_path", "data/raw/edu/qd3626_vnu.pdf"),
            title_prefix=str(edu_cfg.get("title_prefix", "Quy chế đào tạo ĐHQGHN (QĐ 3626)")),
            source_name=str(edu_cfg.get("source_name", "QĐ 3626/QĐ-ĐHQGHN")),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        edu_eval_input = edu_cfg.get("eval_input_path")
        if edu_eval_input:
            edu_chunk_ids = {str(c["id"]) for c in edu_chunks}
            edu_eval_samples = build_edu_eval_samples(
                edu_eval_input,
                edu_chunk_ids=edu_chunk_ids,
            )

    all_chunks = viquad_res["chunks"] + wiki_distractor_chunks + zalo_res["chunks"] + edu_chunks
    corpus_ids = {c["id"] for c in all_chunks}
    assert len(corpus_ids) == len(all_chunks), "Phát hiện chunk_id trùng lặp trong corpus.jsonl"

    all_eval_samples = (
        viquad_res["wiki_train_qa"]
        + viquad_res["wiki_val"]
        + viquad_res["wiki_test"]
        + zalo_res["law_train"]
        + zalo_res["law_val"]
        + zalo_res["law_test"]
        + edu_eval_samples
    )
    all_eval_pids = [pid for s in all_eval_samples for pid in s["positive_ids"]]
    wiki_train_pids = [
        pid
        for s in (viquad_res["wiki_train_qa"] + viquad_res["wiki_val"])
        for pid in s["positive_ids"]
    ]
    wiki_test_pids = [pid for s in viquad_res["wiki_test"] for pid in s["positive_ids"]]

    # 4. Kiểm định chống rò rỉ bắt buộc (tiêu đề, positive_ids và ngữ cảnh Wiki train/val vs test) trước khi ghi đĩa
    assert_no_data_leakage(
        wiki_train_titles=viquad_res["wiki_train_titles"],
        wiki_val_titles=viquad_res["wiki_val_titles"],
        wiki_test_titles=viquad_res["wiki_test_titles"],
        wiki_train_positive_ids=wiki_train_pids,
        wiki_test_positive_ids=wiki_test_pids,
        wiki_train_contexts=viquad_res["wiki_train_contexts"],
        wiki_val_contexts=viquad_res["wiki_val_contexts"],
        wiki_test_contexts=viquad_res["wiki_test_contexts"],
        strict_wiki_test_titles=True,
        law_train_questions=[s["question"] for s in zalo_res["law_train"]],
        law_val_questions=[s["question"] for s in zalo_res["law_val"]],
        law_test_questions=[s["question"] for s in zalo_res["law_test"]],
        eval_positive_ids=all_eval_pids,
        corpus_ids=corpus_ids,
    )

    # 5. Ghi các tệp dữ liệu chuẩn hóa vào data/processed/
    save_jsonl(outputs_cfg.get("corpus_path", "data/processed/corpus.jsonl"), all_chunks)
    save_jsonl(
        outputs_cfg.get("wiki_train_qa_path", "data/processed/wiki_train_qa.jsonl"),
        viquad_res["wiki_train_qa"],
    )
    save_jsonl(
        outputs_cfg.get("wiki_val_path", "data/processed/wiki_val.jsonl"),
        viquad_res["wiki_val"],
    )
    save_jsonl(
        outputs_cfg.get("wiki_test_path", "data/processed/wiki_test.jsonl"),
        viquad_res["wiki_test"],
    )
    save_jsonl(
        outputs_cfg.get("law_train_path", "data/processed/law_train.jsonl"),
        zalo_res["law_train"],
    )
    save_jsonl(
        outputs_cfg.get("law_val_path", "data/processed/law_val.jsonl"),
        zalo_res["law_val"],
    )
    save_jsonl(
        outputs_cfg.get("law_test_path", "data/processed/law_test.jsonl"),
        zalo_res["law_test"],
    )
    if edu_eval_samples:
        save_jsonl(
            outputs_cfg.get("edu_eval_path", "data/processed/edu_eval.jsonl"),
            edu_eval_samples,
        )

    # 6. Ghi 4 tệp danh sách ID cố định vào data/splits/ (commit vào Git theo Nguyên tắc VI)
    write_split_ids(
        outputs_cfg.get("wiki_val_titles_path", "data/splits/wiki_val_titles.txt"),
        viquad_res["wiki_val_titles"],
    )
    write_split_ids(
        outputs_cfg.get("wiki_test_qids_path", "data/splits/wiki_test_qids.txt"),
        [s["qid"] for s in viquad_res["wiki_test"]],
    )
    write_split_ids(
        outputs_cfg.get("law_val_qids_path", "data/splits/law_val_qids.txt"),
        [s["qid"] for s in zalo_res["law_val"]],
    )
    write_split_ids(
        outputs_cfg.get("law_test_qids_path", "data/splits/law_test_qids.txt"),
        [s["qid"] for s in zalo_res["law_test"]],
    )

    distractor_article_titles = {str(c["title"]) for c in wiki_distractor_chunks}
    stats = {
        "mode": "full",
        "config_effective": {
            "seed": seed,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "val_ratio": val_ratio,
            "wiki_distractors": wiki_distractors_n,
        },
        "num_chunks_total": len(all_chunks),
        "num_chunks_viquad": len(viquad_res["chunks"]),
        "num_chunks_wiki_distractors": len(wiki_distractor_chunks),
        "num_wiki_distractor_articles": len(distractor_article_titles),
        "num_chunks_law": len(zalo_res["chunks"]),
        "num_chunks_edu": len(edu_chunks),
        "num_wiki_train_qa": len(viquad_res["wiki_train_qa"]),
        "num_wiki_val": len(viquad_res["wiki_val"]),
        "num_wiki_test": len(viquad_res["wiki_test"]),
        "num_law_train": len(zalo_res["law_train"]),
        "num_law_val": len(zalo_res["law_val"]),
        "num_law_test": len(zalo_res["law_test"]),
        "num_edu_eval": len(edu_eval_samples),
        "removed_law_overlap_questions": zalo_res["removed_overlap_questions"],
        "anti_leakage_passed": True,
    }

    import json

    stats_path = Path(exp_cfg.get("output_dir", "outputs/corpus_build")) / "build_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats
