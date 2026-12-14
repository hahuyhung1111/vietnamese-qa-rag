"""Kiểm thử đơn vị phân hệ sinh câu trả lời (T040).

Người sở hữu: Hà Huy Hưng

- Bộ tách trích dẫn và nhận diện từ chối (`src/generation/citation_parser.py`, T044)
- Dựng prompt từ config (`src/generation/prompts.py`, T043)
- Tính nhất quán của `configs/generation_qlora.yaml` (T041)
- Mặt nạ nhãn `-100` (T046) và chọn 100 mẫu chấm tay (T048): tự bỏ qua cho tới khi mô-đun được viết.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.generation.citation_parser import (
    citations_to_ids,
    extract_citation_numbers,
    is_refusal,
    postprocess_answer,
    strip_citations,
)
from src.generation.prompts import PromptConfig, build_messages, format_contexts, render_prompt
from src.runtime import load_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "generation_qlora.yaml"
PATTERNS = ["không tìm thấy thông tin", "không có thông tin", "tài liệu không đề cập"]
REFUSAL = "Không tìm thấy thông tin trong tài liệu."


def _ctx(i: int) -> dict:
    return {"id": f"c{i}", "title": f"Tiêu đề {i}", "text": f"Nội dung {i}.", "domain": "wiki", "source": "test"}


CTX5 = [_ctx(i) for i in range(1, 6)]


# ---------------------------------------------------------------- citation_parser
class TestExtractCitationNumbers:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Đáp án [1].", [1]),
            ("A [ 2 ] B", [2]),
            ("Gộp [1, 3] và [2,4]", [1, 3, 2, 4]),
            ("Liền nhau [1][2]", [1, 2]),
            ("Lặp [2] [2]", [2, 2]),           # giữ nguyên bản thô, khử trùng lặp ở bước sau
            ("Số lớn [10]", [10]),
            ("Không có số [abc] hay [1a]", []),
            ("", []),
        ],
    )
    def test_cases(self, text, expected):
        assert extract_citation_numbers(text) == expected


def test_citations_to_ids_filters_range_and_dedupes():
    assert citations_to_ids([3, 0, 6, 3, 1, 10], CTX5) == ["c3", "c1"]
    assert citations_to_ids([1], []) == []


class TestIsRefusal:
    def test_exact_refusal(self):
        assert is_refusal(REFUSAL, PATTERNS)

    def test_refusal_with_topic(self):
        assert is_refusal("Không tìm thấy thông tin trong tài liệu về học phí.", PATTERNS)

    def test_nfd_input_is_normalized(self):
        assert is_refusal(unicodedata.normalize("NFD", REFUSAL), PATTERNS)

    def test_case_and_whitespace_insensitive(self):
        assert is_refusal("TÀI LIỆU   KHÔNG\nĐỀ CẬP tới vấn đề này.", PATTERNS)

    def test_normal_answer_is_not_refusal(self):
        assert not is_refusal("Sinh viên được đăng ký tối đa 24 tín chỉ [1].", PATTERNS)


class TestPostprocessAnswer:
    def test_partial_answer_with_valid_citation_is_not_refusal(self):
        # Quy tắc: chỉ coi là từ chối khi có cụm từ chối VÀ không còn trích dẫn hợp lệ nào.
        raw = "Không tìm thấy thông tin về học phí, nhưng tối đa 24 tín chỉ [1]."
        result = postprocess_answer(raw, CTX5, PATTERNS, REFUSAL)
        assert result["cited_ids"] == ["c1"]

    def test_refusal_with_only_invalid_citation(self):
        result = postprocess_answer("Không có thông tin [9].", CTX5, PATTERNS, REFUSAL)
        assert result["cited_ids"] == []

    def test_empty_output_becomes_refusal_text(self):
        result = postprocess_answer("   ", CTX5, PATTERNS, REFUSAL)
        assert result == {"answer": REFUSAL, "cited_ids": []}

    def test_answer_text_is_kept_with_markers(self):
        raw = "  Tối đa 24 tín chỉ [1].  "
        assert postprocess_answer(raw, CTX5, PATTERNS, REFUSAL)["answer"] == "Tối đa 24 tín chỉ [1]."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tối đa 24 tín chỉ [1].", "Tối đa 24 tín chỉ."),
        ("A [1, 2] và B [3]", "A và B"),
        ("Không có dấu", "Không có dấu"),
    ],
)
def test_strip_citations(text, expected):
    assert strip_citations(text) == expected


# ---------------------------------------------------------------- prompts
@pytest.fixture(scope="module")
def prompt_config() -> PromptConfig:
    return PromptConfig.from_config(load_config(CONFIG_PATH))


def test_format_contexts_numbers_from_one(prompt_config):
    text = format_contexts(CTX5[:2], prompt_config.context_template)
    assert text.splitlines() == ["[1] Tiêu đề 1: Nội dung 1.", "[2] Tiêu đề 2: Nội dung 2."]


def test_build_messages_injects_refusal_and_question(prompt_config):
    msgs = build_messages("Câu hỏi thử?", CTX5[:2], prompt_config)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert prompt_config.refusal_text in msgs[0]["content"]
    assert "{refusal_text}" not in msgs[0]["content"]
    assert "Câu hỏi thử?" in msgs[1]["content"]
    assert "[2] Tiêu đề 2" in msgs[1]["content"]


def test_build_messages_appends_target_for_training(prompt_config):
    msgs = build_messages("Q?", CTX5[:1], prompt_config, target_response="Đáp [1].")
    assert msgs[-1] == {"role": "assistant", "content": "Đáp [1]."}


def test_context_text_with_braces_is_not_reformatted(prompt_config):
    ctx = [{**_ctx(1), "text": "Công thức {x} và {}"}]
    assert "Công thức {x} và {}" in format_contexts(ctx, prompt_config.context_template)


def test_prompt_config_missing_key_raises():
    with pytest.raises(ValueError, match="refusal_text"):
        PromptConfig.from_config({"prompt": {"system": "s", "context_template": "c", "user_template": "u",
                                             "refusal_patterns": ["x"]}})


class _FakeTokenizer:
    """Ghi lại tham số gọi apply_chat_template để kiểm tra mà không cần tải tokenizer thật."""

    def __init__(self):
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "|".join(m["content"] for m in messages)


def test_render_prompt_disables_thinking_and_returns_text(prompt_config):
    tok = _FakeTokenizer()
    out = render_prompt(tok, build_messages("Q?", CTX5[:1], prompt_config))
    assert isinstance(out, str)
    assert tok.kwargs["tokenize"] is False
    assert tok.kwargs["enable_thinking"] is False
    assert tok.kwargs["add_generation_prompt"] is True


# ---------------------------------------------------------------- config
def test_generation_config_matches_clarified_spec():
    cfg = load_config(CONFIG_PATH)
    assert cfg["base_model"] == "Qwen/Qwen3-4B"
    assert cfg["enable_thinking"] is False
    assert cfg["training"]["max_seq_len"] == 1536
    data = cfg["qlora_data"]
    assert data["refusal_natural_ratio"] + data["refusal_drop_gold_ratio"] == pytest.approx(0.30)
    assert (data["k_min"], data["k_max"]) == (1, 5)
    assert sum(cfg["audit"]["strata"].values()) == cfg["audit"]["n_questions"] == 50
    assert cfg["audit_sample_size"] == 2 * cfg["audit"]["n_questions"]


# ---------------------------------------------------------------- T046, T048 (bỏ qua tới khi có mô-đun)
def test_mask_prompt_labels():
    trainer = pytest.importorskip("src.generation.qlora_trainer", reason="T046 chưa cài đặt")
    labels = trainer.mask_prompt_labels([11, 12, 13, 14, 15], prompt_length=3)
    assert labels == [-100, -100, -100, 14, 15]


def _audit_records() -> list[dict]:
    records = []
    plan = [("wiki", False, 30), ("wiki", True, 20), ("law", False, 15)]
    for domain, impossible, n in plan:
        for i in range(n):
            qid = f"{domain}_{int(impossible)}_{i}"
            for system in ("zero_shot", "qlora"):
                records.append({
                    "qid": qid, "domain": domain, "is_impossible": impossible, "system": system,
                    "question": "Q?", "contexts": CTX5[:2], "answers": [] if impossible else ["Nội dung 1"],
                    "positive_ids": [] if impossible else ["c1"],
                    "predicted_answer": REFUSAL if impossible else "Nội dung 1 [1].",
                    "cited_ids": [] if impossible else ["c1"],
                })
    return records


def test_audit_samples_are_paired_and_stratified():
    hm = pytest.importorskip("src.evaluation.hallucination_metrics", reason="T048 chưa cài đặt")
    _, audit = hm.evaluate_rag_and_hallucination(_audit_records(), nli_scorer=None, audit_sample_size=100, seed=42)
    assert len(audit) == 100
    by_qid: dict[str, set[str]] = {}
    for s in audit:
        by_qid.setdefault(s["qid"], set()).add(s["system"])
    assert len(by_qid) == 50
    assert all(systems == {"zero_shot", "qlora"} for systems in by_qid.values())
    first = {s["qid"]: s for s in audit}
    counts = {
        "wiki_has_answer": sum(1 for s in first.values() if s["domain"] == "wiki" and not s["is_impossible"]),
        "wiki_no_answer": sum(1 for s in first.values() if s["domain"] == "wiki" and s["is_impossible"]),
        "law": sum(1 for s in first.values() if s["domain"] == "law"),
    }
    assert counts == {"wiki_has_answer": 25, "wiki_no_answer": 15, "law": 10}
    assert sum(1 for s in audit if s["double_annotated"]) == 30
    _, again = hm.evaluate_rag_and_hallucination(_audit_records(), nli_scorer=None, audit_sample_size=100, seed=42)
    assert [s["audit_id"] for s in again] == [s["audit_id"] for s in audit]


# ---------------------------------------------------------------- nạp prompt dài theo từng phần (k = 10 trên T4)
class _WordIdTokenizer(_FakeTokenizer):
    """Mỗi từ một id, đủ để chạy `generate` của một mô hình Qwen3 tí hon khởi tạo ngẫu nhiên."""

    pad_token_id = 0

    def __call__(self, text, **kwargs):
        import torch
        from transformers import BatchEncoding

        ids = torch.tensor([[3 + sum(map(ord, w)) % 90 for w in text.split()]])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)


def _tiny_generator(**generation):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from src.generation.generator import RAGGenerator

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=2048, eos_token_id=1, bos_token_id=2)).eval()
    cfg = load_config(CONFIG_PATH)
    cfg["generation"] = {**cfg["generation"], "max_new_tokens": 12, **generation}
    lengths = []
    model.model.embed_tokens.register_forward_pre_hook(lambda _m, args: lengths.append(args[0].shape[1]))
    return RAGGenerator(cfg, model=model, tokenizer=_WordIdTokenizer()), lengths


def test_long_prompt_is_prefilled_in_chunks_with_identical_output():
    contexts = [{"id": f"c{i}", "title": f"Bài {i}", "text": " ".join(f"từ{i}_{j}" for j in range(40))} for i in range(10)]
    full, full_lengths = _tiny_generator(prefill_full_max_tokens=10_000)
    chunked, lengths = _tiny_generator(prefill_full_max_tokens=100, prefill_chunk_tokens=64)
    expected = full.generate_raw("Câu hỏi gì?", contexts)
    assert chunked.generate_raw("Câu hỏi gì?", contexts) == expected
    assert max(full_lengths) > 400 and max(lengths) == 64
    assert sum(lengths) == sum(full_lengths)            # không bỏ token nào của prompt


def test_short_prompt_is_prefilled_at_once():
    generator, lengths = _tiny_generator(prefill_full_max_tokens=10_000, prefill_chunk_tokens=8)
    generator.generate_raw("Câu hỏi gì?", [{"id": "c", "title": "Bài", "text": "một đoạn ngắn"}])
    assert lengths[0] > 8


def test_prefill_limits_are_in_config():
    gen = load_config(CONFIG_PATH)["generation"]
    assert 0 < gen["prefill_chunk_tokens"] <= gen["prefill_full_max_tokens"] <= 3857   # k=5 dài nhất đã chạy được trên T4
