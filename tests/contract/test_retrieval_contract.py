"""Kiểm thử hợp đồng cho kho tài liệu, tập đánh giá và giao diện Retriever (T010).

Người sở hữu: Nguyễn Bảo Duy

Tuân thủ đặc tả hợp đồng tại:
- specs/001-vietnamese-qa-rag/data-model.md
- specs/001-vietnamese-qa-rag/contracts/data-schemas.md
- specs/001-vietnamese-qa-rag/contracts/python-interfaces.md
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from src.retrieval.base import Retriever, validate_retrieval_candidates
from src.runtime import (
    VALID_DOMAINS,
    load_jsonl,
    validate_corpus_chunk,
    validate_evaluation_sample,
)
from tests.mocks import MockRetriever, load_mock_corpus

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
MOCK_CORPUS_PATH = FIXTURES_DIR / "mock_corpus.jsonl"
MOCK_WIKI_EVAL_PATH = FIXTURES_DIR / "mock_wiki_eval.jsonl"
MOCK_LAW_EVAL_PATH = FIXTURES_DIR / "mock_law_eval.jsonl"


@pytest.fixture(scope="module")
def mock_corpus() -> dict[str, dict[str, Any]]:
    return load_mock_corpus(MOCK_CORPUS_PATH)


@pytest.fixture(scope="module")
def mock_chunks(mock_corpus: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return list(mock_corpus.values())


def _assert_retriever_contract(
    retriever: Retriever,
    corpus_ids: set[str],
    query: str = "Đại học Quốc gia Hà Nội thành lập theo nghị định nào?",
) -> None:
    """Kiểm định toàn bộ bất biến của Protocol `Retriever.retrieve(query, k)`."""
    assert isinstance(retriever, Retriever)

    # 1. Truy vấn hợp lệ với nhiều giá trị k
    for k in (1, 3, 5):
        results = retriever.retrieve(query, k=k)
        assert isinstance(results, list)
        assert 0 <= len(results) <= k

        validated = validate_retrieval_candidates(query, results, k=k)
        assert validated == results

        seen_ids: set[str] = set()
        for idx, (chunk_id, score) in enumerate(results):
            assert chunk_id in corpus_ids, f"chunk_id {chunk_id!r} không thuộc corpus"
            assert chunk_id not in seen_ids, f"chunk_id trùng lặp: {chunk_id!r}"
            seen_ids.add(chunk_id)
            assert isinstance(score, float) and math.isfinite(score)
            if idx > 0:
                assert results[idx - 1][1] >= score

    # 2. Trường hợp biên: câu hỏi rỗng, toàn khoảng trắng, chỉ chứa ký tự đặc biệt
    for edge_query in ("", "   ", "\t\n  ", "!@#$%^&*()_+-=[]{}|;:',.<>?/"):
        edge_results = retriever.retrieve(edge_query, k=5)
        assert edge_results == [], f"Kỳ vọng [] cho câu hỏi biên {edge_query!r}, nhận {edge_results!r}"

    # 3. Trường hợp biên: k không hợp lệ
    with pytest.raises(ValueError):
        retriever.retrieve(query, k=0)
    with pytest.raises(ValueError):
        retriever.retrieve(query, k=-3)


# ---------------------------------------------------------------------------
# 1. Hợp đồng dữ liệu corpus.jsonl và <domain>_eval.jsonl
# ---------------------------------------------------------------------------


def test_mock_corpus_jsonl_contract() -> None:
    """Mọi dòng trong corpus.jsonl tuân thủ CorpusChunk, ID duy nhất và chuẩn Unicode NFC."""
    records = load_jsonl(MOCK_CORPUS_PATH)
    assert len(records) >= 6

    seen_ids: set[str] = set()
    domains_present: set[str] = set()

    for record in records:
        validated = validate_corpus_chunk(record)
        chunk_id = validated["id"]
        assert chunk_id not in seen_ids
        seen_ids.add(chunk_id)

        assert validated["domain"] in VALID_DOMAINS
        assert chunk_id.startswith(f"{validated['domain']}_")
        assert validated["title"] == unicodedata.normalize("NFC", validated["title"])
        assert validated["text"] == unicodedata.normalize("NFC", validated["text"])
        domains_present.add(validated["domain"])

    assert {"wiki", "law", "edu"}.issubset(domains_present)


def test_corpus_chunk_rejects_invalid_records() -> None:
    """validate_corpus_chunk từ chối bản ghi thiếu trường, miền sai hoặc nội dung rỗng."""
    base = {
        "id": "wiki_00001_0",
        "title": "Tiêu đề mẫu",
        "text": "Nội dung mẫu hợp lệ.",
        "domain": "wiki",
        "source": "test",
    }
    with pytest.raises(ValueError):
        validate_corpus_chunk({**base, "domain": "invalid_domain"})
    with pytest.raises(ValueError):
        validate_corpus_chunk({**base, "text": "   "})
    with pytest.raises(ValueError):
        validate_corpus_chunk({k: v for k, v in base.items() if k != "title"})


@pytest.mark.parametrize(
    ("eval_path", "expected_domain"),
    [
        (MOCK_WIKI_EVAL_PATH, "wiki"),
        (MOCK_LAW_EVAL_PATH, "law"),
    ],
)
def test_eval_jsonl_contract(
    eval_path: Path,
    expected_domain: str,
    mock_corpus: dict[str, dict[str, Any]],
) -> None:
    """Mọi dòng trong <domain>_eval.jsonl tuân thủ EvaluationSample và tham chiếu đúng corpus."""
    records = load_jsonl(eval_path)
    assert len(records) >= 3

    corpus_ids = set(mock_corpus.keys())
    seen_qids: set[str] = set()

    for record in records:
        validated = validate_evaluation_sample(record, valid_chunk_ids=corpus_ids)
        assert validated["qid"] not in seen_qids
        seen_qids.add(validated["qid"])
        assert validated["domain"] == expected_domain
        assert validated["question"] == unicodedata.normalize("NFC", validated["question"])
        if validated["is_impossible"]:
            assert validated["answers"] == []


# ---------------------------------------------------------------------------
# 2. Hợp đồng Retriever.retrieve(query, k) trên Mock và 4 cấp độ truy hồi
# ---------------------------------------------------------------------------


def test_mock_retriever_contract(mock_corpus: dict[str, dict[str, Any]]) -> None:
    retriever = MockRetriever(mock_corpus)
    _assert_retriever_contract(retriever, set(mock_corpus.keys()))


@pytest.mark.parametrize("tokenizer_mode", ["syllable", "word"])
def test_level1_bm25_retriever_contract(
    tokenizer_mode: str,
    mock_chunks: list[dict[str, Any]],
    mock_corpus: dict[str, dict[str, Any]],
) -> None:
    """Cấp độ 1 (BM25Retriever) tuân thủ đầy đủ hợp đồng Retriever ở cả hai chế độ tách đơn vị từ."""
    from src.retrieval.bm25 import BM25Retriever

    retriever = BM25Retriever(
        mock_chunks,
        k1=1.5,
        b=0.75,
        tokenizer_mode=tokenizer_mode,
    )
    _assert_retriever_contract(retriever, set(mock_corpus.keys()))


def test_level2_dense_retriever_contract(
    mock_chunks: list[dict[str, Any]],
    mock_corpus: dict[str, dict[str, Any]],
) -> None:
    """Cấp độ 2 (DenseRetriever) tuân thủ hợp đồng Retriever với encoder nhẹ không cần tải mạng."""
    import numpy as np

    from src.retrieval.dense import DenseRetriever

    vocab = ["đại", "học", "quốc", "gia", "hà", "nội", "nghị", "định", "luật", "học_phí", "sông", "hồng"]

    def _dummy_encode(texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lowered = text.lower()
            for col_idx, term in enumerate(vocab):
                if term in lowered:
                    vecs[row_idx, col_idx] = 1.0
        return vecs

    retriever = DenseRetriever.from_chunks(mock_chunks, encode_fn=_dummy_encode)
    _assert_retriever_contract(retriever, set(mock_corpus.keys()))


def test_level3_hybrid_rrf_retriever_contract(
    mock_corpus: dict[str, dict[str, Any]],
) -> None:
    """Cấp độ 3 (HybridRRFRetriever) tuân thủ đầy đủ hợp đồng Retriever."""
    from src.retrieval.hybrid import HybridRRFRetriever

    bm25_stub = MockRetriever(mock_corpus)
    dense_stub = MockRetriever(mock_corpus)
    retriever = HybridRRFRetriever(
        bm25_retriever=bm25_stub,
        dense_retriever=dense_stub,
        k_rrf=60,
        w_bm25=0.5,
        w_dense=0.5,
    )
    _assert_retriever_contract(retriever, set(mock_corpus.keys()))


def test_level4_cross_encoder_reranker_contract(
    mock_corpus: dict[str, dict[str, Any]],
) -> None:
    """Cấp độ 4 (CrossEncoderReranker) tuân thủ hợp đồng Retriever với hàm chấm điểm giả lập."""
    from src.retrieval.reranker import CrossEncoderReranker

    def _dummy_scorer(query: str, passages: list[str]) -> list[float]:
        q_terms = set(query.lower().split())
        return [float(len(q_terms & set(p.lower().split()))) for p in passages]

    base = MockRetriever(mock_corpus)
    retriever = CrossEncoderReranker(
        base_retriever=base,
        corpus=mock_corpus,
        scorer=_dummy_scorer,
        candidate_pool_k=10,
    )
    _assert_retriever_contract(retriever, set(mock_corpus.keys()))
