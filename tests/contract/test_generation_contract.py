"""Kiểm thử hợp đồng `answer(question, contexts) -> GroundedAnswer` của phân hệ sinh (T039).

Người sở hữu: Hà Huy Hưng

Phần bắt buộc của hợp đồng (contracts/python-interfaces.md, mục 2) được thực thi bởi bước hậu xử lý
`postprocess_answer` trong `src/generation/citation_parser.py`; `RAGGenerator.answer` (T047) chỉ gọi
LLM rồi chuyển văn bản thô qua hàm này. Vì vậy kiểm thử hợp đồng chạy được ngay mà không cần tải mô hình.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.generation.citation_parser import postprocess_answer
from src.runtime import load_config, validate_grounded_answer
from tests.mocks import MockGenerativeReader, load_mock_corpus

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "generation_qlora.yaml"


@pytest.fixture(scope="module")
def prompt_cfg() -> dict:
    return load_config(CONFIG_PATH)["prompt"]


@pytest.fixture(scope="module")
def contexts() -> list[dict]:
    """5 đoạn ngữ cảnh lấy từ kho giả lập, đúng schema CorpusChunk."""
    corpus = load_mock_corpus()
    chunks = list(corpus.values())
    assert len(chunks) >= 5, "Kho giả lập cần ít nhất 5 đoạn cho kiểm thử hợp đồng"
    return chunks[:5]


def _run(raw: str, contexts: list[dict], prompt_cfg: dict) -> dict:
    return postprocess_answer(
        raw,
        contexts,
        refusal_patterns=prompt_cfg["refusal_patterns"],
        refusal_text=prompt_cfg["refusal_text"],
    )


def test_valid_citations_map_to_context_ids(contexts, prompt_cfg):
    result = _run("Ý thứ nhất [1]. Ý thứ hai [3].", contexts, prompt_cfg)
    assert result["cited_ids"] == [contexts[0]["id"], contexts[2]["id"]]


def test_out_of_range_citations_are_removed(contexts, prompt_cfg):
    # Có 5 đoạn: [0] và [6] nằm ngoài [1, 5] nên bị loại, chỉ giữ [3].
    result = _run("Sai [0], cũng sai [6], đúng [3].", contexts, prompt_cfg)
    assert result["cited_ids"] == [contexts[2]["id"]]


def test_duplicate_citations_are_deduplicated_in_order(contexts, prompt_cfg):
    result = _run("A [2]. B [1]. C [2]. D [1].", contexts, prompt_cfg)
    assert result["cited_ids"] == [contexts[1]["id"], contexts[0]["id"]]


@pytest.mark.parametrize(
    "raw",
    [
        "Không tìm thấy thông tin trong tài liệu.",
        # Kiểu từ chối của Qwen2.5-7B trên Kaggle: đúng ý nhưng thêm chủ đề.
        "Không tìm thấy thông tin trong tài liệu về học phí mỗi tín chỉ.",
    ],
)
def test_refusal_forces_empty_cited_ids(raw, contexts, prompt_cfg):
    result = _run(raw, contexts, prompt_cfg)
    assert result["cited_ids"] == []
    validate_grounded_answer(result, contexts, is_abstained=True)


def test_empty_contexts_drop_every_citation(prompt_cfg):
    result = _run("Câu trả lời bịa [1].", [], prompt_cfg)
    assert result["cited_ids"] == []


@pytest.mark.parametrize(
    "raw",
    [
        "Đáp án [1].",
        "Đáp án [1, 2] và [5].",
        "Không trích dẫn gì.",
        "[9] [10] [0]",
        "",
        "Không tìm thấy thông tin trong tài liệu.",
    ],
)
def test_output_satisfies_grounded_answer_contract(raw, contexts, prompt_cfg):
    result = _run(raw, contexts, prompt_cfg)
    assert set(result) == {"answer", "cited_ids"}
    assert isinstance(result["answer"], str)
    assert len(result["cited_ids"]) == len(set(result["cited_ids"]))
    assert set(result["cited_ids"]) <= {c["id"] for c in contexts}
    validate_grounded_answer(result, contexts)


class TestMockGenerativeReaderContract:
    """Bộ giả lập phải tuân thủ cùng hợp đồng, vì demo và eval dùng nó khi chưa có mô hình thật."""

    def test_empty_question_returns_safe_message(self, contexts):
        result = MockGenerativeReader().answer("   ", contexts)
        assert result["cited_ids"] == []
        assert result["answer"].strip()

    def test_empty_contexts_refuses(self):
        result = MockGenerativeReader().answer("Sông Hồng bắt nguồn từ đâu?", [])
        assert result["cited_ids"] == []

    def test_cited_ids_subset_of_contexts(self, contexts):
        result = MockGenerativeReader().answer("Sông Hồng bắt nguồn từ tỉnh nào?", contexts)
        validate_grounded_answer(result, contexts)
        assert set(result["cited_ids"]) <= {c["id"] for c in contexts}
