"""Kiểm thử hợp đồng `answer(question, contexts) -> GroundedAnswer` của Extractive Reader (T026).

Người sở hữu: Hà Huy Hưng

`ExtractiveReader` (T036, `src/qa/reader.py`) nhận một hàm dự đoán span `span_predictor` thay vì tự nạp
mô hình. Hàm này nhận `(question, [text của từng đoạn])` và trả về, cho từng đoạn, span tốt nhất
`{"text": str, "delta": float}` với `delta` = Δ = s_null − s_best của `src/qa/postprocess.py` (T034).
Vì vậy kiểm thử hợp đồng thay mô hình bằng hàm dự đoán giả, chạy được mà không cần GPU hay tải mô hình.

Quy tắc chọn (research.md mục 2, theo SQuAD 2.0): lấy đoạn có Δ nhỏ nhất; trả lời nếu Δ ≤ τ_null và
span khác rỗng, ngược lại từ chối với `cited_ids = []`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from src.evaluation.hallucination_metrics import detect_semantic_abstention
from src.runtime import validate_grounded_answer
from tests.mocks import MockExtractiveReader, load_mock_corpus

REFUSAL = "Không tìm thấy thông tin trong tài liệu."
EMPTY_QUESTION = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."
TAU = 0.0


@pytest.fixture(scope="module")
def contexts() -> list[dict[str, Any]]:
    """3 đoạn từ kho giả lập, đúng schema CorpusChunk."""
    chunks = list(load_mock_corpus().values())
    assert len(chunks) >= 3
    return chunks[:3]


def _predictor(spans: Sequence[tuple[str, float]]) -> tuple[Callable[..., list[dict[str, Any]]], list[int]]:
    """Hàm dự đoán giả: trả `spans[i]` cho đoạn thứ i; `calls` đếm số lần được gọi."""
    calls: list[int] = []

    def predict(question: str, texts: Sequence[str]) -> list[dict[str, Any]]:
        calls.append(len(texts))
        assert len(texts) <= len(spans)
        return [{"text": spans[i][0], "delta": spans[i][1]} for i in range(len(texts))]

    return predict, calls


def _reader(spans: Sequence[tuple[str, float]], tau: float = TAU):
    from src.qa import ExtractiveReader

    predict, calls = _predictor(spans)
    reader = ExtractiveReader(
        span_predictor=predict, null_threshold=tau, refusal_text=REFUSAL, empty_question_text=EMPTY_QUESTION
    )
    return reader, calls


def _assert_contract(result: Any, contexts: list[dict[str, Any]]) -> None:
    assert isinstance(result, dict)
    assert set(result) == {"answer", "cited_ids"}
    assert isinstance(result["answer"], str) and result["answer"].strip()
    assert isinstance(result["cited_ids"], list)
    assert all(isinstance(cid, str) for cid in result["cited_ids"])
    assert len(set(result["cited_ids"])) == len(result["cited_ids"])
    assert set(result["cited_ids"]) <= {ctx["id"] for ctx in contexts}
    validate_grounded_answer(result, contexts)


# ------------------------------------------------- bất biến chung cho reader thật và reader giả lập
def _readers() -> list[tuple[str, Callable[[], Any]]]:
    return [
        ("extractive", lambda: _reader([("x", -1.0)] * 3)[0]),
        ("mock", MockExtractiveReader),
    ]


@pytest.mark.parametrize("name,make", _readers(), ids=[n for n, _ in _readers()])
@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_refuses_without_citation(name, make, question, contexts):
    result = make().answer(question, contexts)
    _assert_contract(result, contexts)
    assert result["cited_ids"] == []


@pytest.mark.parametrize("name,make", _readers(), ids=[n for n, _ in _readers()])
def test_empty_contexts_refuses_without_citation(name, make):
    result = make().answer("Đại học Quốc gia Hà Nội thành lập năm nào?", [])
    _assert_contract(result, [])
    assert result["cited_ids"] == []


# ------------------------------------------------- hành vi riêng của ExtractiveReader
def test_answer_comes_from_context_with_smallest_delta(contexts):
    reader, _ = _reader([("sai", -0.5), ("Nghị định 97/CP", -3.0), ("cũng sai", -1.0)])
    result = reader.answer("Thành lập theo nghị định nào?", contexts)
    _assert_contract(result, contexts)
    assert result == {"answer": "Nghị định 97/CP", "cited_ids": [contexts[1]["id"]]}


def test_all_contexts_above_threshold_refuses(contexts):
    reader, _ = _reader([("a", 0.5), ("b", 2.0), ("c", 0.1)])
    result = reader.answer("Câu hỏi không có đáp án?", contexts)
    _assert_contract(result, contexts)
    assert result == {"answer": REFUSAL, "cited_ids": []}


def test_delta_equal_to_threshold_still_answers(contexts):
    # SQuAD 2.0 chỉ chọn "không có đáp án" khi Δ > τ.
    reader, _ = _reader([("đúng ngưỡng", 0.7), ("x", 5.0), ("y", 5.0)], tau=0.7)
    assert reader.answer("Câu hỏi?", contexts)["answer"] == "đúng ngưỡng"


def test_threshold_controls_refusal(contexts):
    spans = [("Hà Nội", 1.5), ("x", 9.0), ("y", 9.0)]
    assert _reader(spans, tau=0.0)[0].answer("Câu hỏi?", contexts)["cited_ids"] == []
    assert _reader(spans, tau=2.0)[0].answer("Câu hỏi?", contexts)["cited_ids"] == [contexts[0]["id"]]


@pytest.mark.parametrize("empty_span", ["", "   "])
def test_empty_best_span_is_refusal(empty_span, contexts):
    reader, _ = _reader([(empty_span, -9.0), ("x", 5.0), ("y", 5.0)])
    assert reader.answer("Câu hỏi?", contexts) == {"answer": REFUSAL, "cited_ids": []}


def test_answer_text_is_stripped(contexts):
    reader, _ = _reader([("  Hà Nội \n", -1.0), ("x", 5.0), ("y", 5.0)])
    assert reader.answer("Câu hỏi?", contexts)["answer"] == "Hà Nội"


def test_predictor_not_called_for_empty_question_or_contexts(contexts):
    reader, calls = _reader([("x", -1.0)] * 3)
    reader.answer("  ", contexts)
    reader.answer("Câu hỏi?", [])
    assert calls == []
    reader.answer("Câu hỏi?", contexts)
    assert calls == [len(contexts)]


def test_refusal_is_counted_as_abstention_by_rag_metrics(contexts):
    # eval_rag.py chấm hệ thống "extractive" bằng hallucination_metrics: câu từ chối phải được nhận ra.
    reader, _ = _reader([("a", 3.0), ("b", 3.0), ("c", 3.0)])
    result = reader.answer("Câu hỏi?", contexts)
    assert detect_semantic_abstention(result["answer"], result["cited_ids"])
    empty = reader.answer("", contexts)
    assert detect_semantic_abstention(empty["answer"], empty["cited_ids"])


def test_predictor_output_length_mismatch_raises(contexts):
    from src.qa import ExtractiveReader

    reader = ExtractiveReader(span_predictor=lambda q, texts: [{"text": "x", "delta": 0.0}], null_threshold=TAU)
    with pytest.raises(ValueError):
        reader.answer("Câu hỏi?", contexts)
