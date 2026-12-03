"""Các thành phần giả lập chuẩn hợp đồng phục vụ phát triển và kiểm thử độc lập từng User Story.

Tuân thủ đặc tả tại `specs/001-vietnamese-qa-rag/contracts/python-interfaces.md`:
- `load_mock_corpus(path: Path | None = None) -> dict[str, dict]`
- `MockRetriever(corpus: dict[str, dict])`
- `MockExtractiveReader()`
- `MockGenerativeReader()`
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.retrieval.base import validate_retrieval_candidates
from src.runtime import (
    load_jsonl,
    normalize_unicode,
    validate_corpus_chunk,
    validate_grounded_answer,
)

DEFAULT_MOCK_CORPUS_PATH: Path = Path(__file__).resolve().parent / "fixtures" / "mock_corpus.jsonl"
DEFAULT_REFUSAL_MESSAGE: str = (
    "Không đủ thông tin trong các tài liệu được cung cấp để trả lời câu hỏi này."
)
DEFAULT_EMPTY_QUESTION_MESSAGE: str = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _tokenize_simple(text: str) -> set[str]:
    """Tách từ đơn giản (lowercase + NFC) phục vụ đối sánh giả lập."""
    normalized = normalize_unicode(text).lower()
    return {tok for tok in _TOKEN_RE.findall(normalized) if len(tok) > 1}


def load_mock_corpus(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Nạp kho tài liệu giả lập chuẩn `CorpusChunk` thành từ điển `{chunk_id: chunk}`."""
    corpus_path = Path(path) if path is not None else DEFAULT_MOCK_CORPUS_PATH
    records = load_jsonl(corpus_path)
    corpus: dict[str, dict[str, Any]] = {}
    for record in records:
        validated = validate_corpus_chunk(record)
        chunk_id = validated["id"]
        if chunk_id in corpus:
            raise ValueError(f"Kho tài liệu giả lập chứa chunk_id trùng lặp: {chunk_id!r}")
        corpus[chunk_id] = validated
    return corpus


class MockRetriever:
    """Bộ truy hồi giả lập tuân thủ Protocol `Retriever` dựa trên độ trùng từ khóa."""

    def __init__(self, corpus: dict[str, dict[str, Any]] | None = None) -> None:
        self.corpus: dict[str, dict[str, Any]] = (
            corpus if corpus is not None else load_mock_corpus()
        )

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi tối đa `k` cặp `(chunk_id, score)` sắp xếp giảm dần theo điểm khớp từ khóa."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

        if not isinstance(query, str) or not query.strip():
            return []

        query_tokens = _tokenize_simple(query)
        if not query_tokens:
            return []

        scored: list[tuple[str, float]] = []
        for chunk_id, chunk in self.corpus.items():
            title_tokens = _tokenize_simple(chunk["title"])
            text_tokens = _tokenize_simple(chunk["text"])

            title_overlap = len(query_tokens & title_tokens)
            text_overlap = len(query_tokens & text_tokens)
            if title_overlap == 0 and text_overlap == 0:
                continue

            score = (2.0 * title_overlap + float(text_overlap)) / float(len(query_tokens))
            scored.append((chunk_id, round(score, 6)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        top_k = scored[:k]
        return validate_retrieval_candidates(query, top_k, k=k)


def _select_best_context(
    question: str,
    contexts: list[dict[str, Any]],
    min_overlap_ratio: float = 0.25,
) -> tuple[int, dict[str, Any]] | None:
    """Tìm ngữ cảnh khớp từ khóa tốt nhất; trả về `None` nếu dưới ngưỡng từ chối."""
    q_tokens = _tokenize_simple(question)
    if not q_tokens:
        return None

    best_idx = -1
    best_ratio = 0.0
    for idx, ctx in enumerate(contexts):
        c_tokens = _tokenize_simple(f"{ctx.get('title', '')} {ctx.get('text', '')}")
        overlap = len(q_tokens & c_tokens)
        ratio = overlap / float(len(q_tokens))
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx

    if best_idx < 0 or best_ratio < min_overlap_ratio:
        return None
    return best_idx, contexts[best_idx]


class MockExtractiveReader:
    """Bộ đọc hiểu trích xuất giả lập tuân thủ hợp đồng `answer(question, contexts) -> GroundedAnswer`."""

    def __init__(self, min_overlap_ratio: float = 0.25) -> None:
        self.min_overlap_ratio = min_overlap_ratio

    def answer(self, question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Trích câu đầu tiên từ ngữ cảnh khớp nhất hoặc từ chối với `cited_ids=[]`."""
        if not isinstance(question, str) or not question.strip():
            return validate_grounded_answer(
                {"answer": DEFAULT_EMPTY_QUESTION_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        if not contexts:
            return validate_grounded_answer(
                {"answer": DEFAULT_REFUSAL_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        matched = _select_best_context(question, contexts, self.min_overlap_ratio)
        if matched is None:
            return validate_grounded_answer(
                {"answer": DEFAULT_REFUSAL_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        _, best_ctx = matched
        first_sentence = best_ctx["text"].split(".")[0].strip()
        extracted = first_sentence if first_sentence else best_ctx["text"].strip()
        return validate_grounded_answer(
            {"answer": extracted, "cited_ids": [best_ctx["id"]]},
            contexts,
            is_abstained=False,
        )


class MockGenerativeReader:
    """Bộ sinh câu trả lời RAG giả lập tuân thủ hợp đồng `answer(question, contexts) -> GroundedAnswer`."""

    def __init__(self, min_overlap_ratio: float = 0.25) -> None:
        self.min_overlap_ratio = min_overlap_ratio

    def answer(self, question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Sinh câu trả lời kèm ký hiệu trích dẫn `[i]` và `cited_ids`, hoặc từ chối tường minh."""
        if not isinstance(question, str) or not question.strip():
            return validate_grounded_answer(
                {"answer": DEFAULT_EMPTY_QUESTION_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        if not contexts:
            return validate_grounded_answer(
                {"answer": DEFAULT_REFUSAL_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        matched = _select_best_context(question, contexts, self.min_overlap_ratio)
        if matched is None:
            return validate_grounded_answer(
                {"answer": DEFAULT_REFUSAL_MESSAGE, "cited_ids": []},
                contexts,
                is_abstained=True,
            )

        best_idx, best_ctx = matched
        citation_num = best_idx + 1
        snippet = best_ctx["text"].split(".")[0].strip() or best_ctx["text"].strip()
        generated = f"Theo tài liệu [{citation_num}] ({best_ctx['title']}): {snippet}."
        return validate_grounded_answer(
            {"answer": generated, "cited_ids": [best_ctx["id"]]},
            contexts,
            is_abstained=False,
        )
