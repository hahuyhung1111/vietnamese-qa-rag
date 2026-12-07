"""Kiểm thử đơn vị đợt 2 của US3: dữ liệu QLoRA (T045), mặt nạ nhãn (T046), RAGGenerator (T047).

Người sở hữu: Hà Huy Hưng

Không cần GPU hay tải mô hình: dùng tokenizer giả (mỗi ký tự là một token) và mô hình giả.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.generation import qlora_dataset as qd
from src.generation.generator import RAGGenerator
from src.generation.prompts import PromptConfig
from src.generation.qlora_trainer import IGNORE_INDEX, mask_prompt_labels, pad_batch, tokenize_record
from src.runtime import load_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "generation_qlora.yaml"


class CharTokenizer:
    """Tokenizer giả: chat template đơn giản, mỗi ký tự một token."""

    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert tokenize is False and enable_thinking is False
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def prompt(config) -> PromptConfig:
    return PromptConfig.from_config(config)


def _chunk(cid: str, title: str, text: str) -> dict:
    return {"id": cid, "title": title, "text": text, "domain": "wiki", "source": "test"}


def _toy_data(n_answerable: int = 40, n_impossible: int = 20):
    """Mỗi câu hỏi có một bài riêng; đoạn vàng chứa đáp án "đáp-án-i", đoạn bẫy thì không."""
    corpus, samples = {}, []
    for i in range(n_answerable):
        cid = f"wiki_a{i}_0"
        corpus[cid] = _chunk(cid, f"Bài A{i}", f"Đoạn vàng số {i} có đáp-án-{i} ở đây.")
        corpus[f"wiki_a{i}_1"] = _chunk(f"wiki_a{i}_1", f"Bài A{i}", f"Đoạn khác cùng bài {i}.")
        samples.append({"qid": f"a{i:03d}", "question": f"Câu hỏi {i}?", "answers": [f"đáp-án-{i}"],
                        "positive_ids": [cid], "is_impossible": False, "domain": "wiki"})
    for i in range(n_impossible):
        cid = f"wiki_b{i}_0"
        corpus[cid] = _chunk(cid, f"Bài B{i}", f"Đoạn bẫy số {i}.")
        samples.append({"qid": f"b{i:03d}", "question": f"Câu bẫy {i}?", "answers": [],
                        "positive_ids": [cid], "is_impossible": True, "domain": "wiki"})
    for i in range(30):
        cid = f"wiki_n{i}_0"
        corpus[cid] = _chunk(cid, f"Nhiễu {i}", f"Đoạn nhiễu {i}.")
    return samples, corpus


def _data_cfg(config, **overrides) -> qd.QLoRADataConfig:
    cfg = qd.QLoRADataConfig.from_config(config)
    values = {**cfg.__dict__, "max_samples": None, "max_seq_len": 100_000, **overrides}
    return qd.QLoRADataConfig(**values)


def _counter():
    return qd.make_token_counter(CharTokenizer())


# ---------------------------------------------------------------------------- T045
def test_plan_counts_respects_ratios_and_sources(config):
    cfg = _data_cfg(config)
    counts = qd.plan_counts(n_answerable=800, n_impossible=1000, cfg=cfg)
    assert counts == {"answer": 700, "drop_gold": 100, "no_answer": 200}
    # Thiếu câu không có đáp án: tổng N bị giới hạn bởi 0.2 * N <= 50
    assert qd.plan_counts(800, 50, cfg)["no_answer"] == 50
    assert sum(qd.plan_counts(800, 50, cfg).values()) == 250
    assert sum(qd.plan_counts(800, 1000, _data_cfg(config, max_samples=100)).values()) == 100


def test_records_have_correct_mix_and_consistent_citations(config, prompt):
    samples, corpus = _toy_data()
    provider = qd.RandomDistractors(corpus.keys(), seed=1)
    records, stats = qd.build_qlora_records(samples, corpus, provider, prompt, _data_cfg(config), _counter(), seed=42)

    assert stats["by_kind"] == stats["targets"]
    assert stats["refusal_ratio"] == pytest.approx(0.30, abs=0.02)
    assert len({r["sample_id"] for r in records}) == len(records)
    assert len({r["qid"] for r in records}) == len(records)  # mỗi câu hỏi dùng tối đa một lần
    for r in records:
        assert 1 <= len(r["contexts"]) <= 5
        ids = [c["id"] for c in r["contexts"]]
        assert len(ids) == len(set(ids))
        if r["is_refusal"]:
            assert r["target_response"] == prompt.refusal_text and r["target_cited_ids"] == []
        else:
            gold = r["target_cited_ids"][0]
            idx = ids.index(gold) + 1
            assert r["target_response"].endswith(f"[{idx}].")


def test_distractors_never_contain_answer_or_gold(config, prompt):
    samples, corpus = _toy_data()
    # Thêm một đoạn nhiễu "nguy hiểm" chứa đáp án của câu a000 (viết hoa, để kiểm chuẩn hóa).
    corpus["wiki_trap_0"] = _chunk("wiki_trap_0", "Bài lạ", "Đoạn này cũng nhắc ĐÁP-ÁN-0.")
    provider = qd.RandomDistractors(corpus.keys(), seed=3)
    records, _ = qd.build_qlora_records(samples, corpus, provider, prompt, _data_cfg(config), _counter(), seed=7)
    for r in records:
        sample = next(s for s in samples if s["qid"] == r["qid"])
        for ctx in r["contexts"]:
            if ctx["id"] in r["target_cited_ids"]:
                continue
            assert not qd.contains_any_answer(ctx["text"], sample["answers"])
        if r["sample_id"].endswith(":drop_gold"):
            gold_title = corpus[sample["positive_ids"][0]]["title"]
            assert all(c["title"] != gold_title for c in r["contexts"])


def test_too_long_drops_distractors_but_keeps_gold(config, prompt):
    samples, corpus = _toy_data(n_answerable=1, n_impossible=0)
    sample = samples[0]
    cfg = _data_cfg(config, k_min=5, k_max=5)
    provider = qd.RandomDistractors(corpus.keys(), seed=0)
    full, _ = qd.build_record(sample, "answer", corpus, provider, prompt, cfg, _counter(), seed=0)
    assert len(full["contexts"]) == 5
    full_len = _counter()(qd.build_messages(full["question"], full["contexts"], prompt, full["target_response"]))

    tight = _data_cfg(config, k_min=5, k_max=5, max_seq_len=full_len - 1)
    record, status = qd.build_record(sample, "answer", corpus, provider, prompt, tight, _counter(), seed=0)
    assert record is not None and status == "ok_fewer_distractors"
    assert len(record["contexts"]) < 5
    assert sample["positive_ids"][0] in [c["id"] for c in record["contexts"]]

    impossible = _data_cfg(config, max_seq_len=10)
    assert qd.build_record(sample, "answer", corpus, provider, prompt, impossible, _counter(), seed=0) == (
        None, "skip_too_long")


def test_refusal_sample_never_ends_with_zero_contexts(config, prompt):
    # Lỗi tìm thấy khi chạy trên ViQuAD thật: mẫu drop_gold quá dài bị rút hết đoạn nhiễu còn 0 đoạn.
    samples, corpus = _toy_data(n_answerable=1, n_impossible=0)
    provider = qd.RandomDistractors(corpus.keys(), seed=0)
    cfg = _data_cfg(config, k_min=1, k_max=1, max_seq_len=10)
    assert qd.build_record(samples[0], "drop_gold", corpus, provider, prompt, cfg, _counter(), seed=0) == (
        None, "skip_too_long")


def test_build_is_deterministic(config, prompt):
    samples, corpus = _toy_data()
    args = (corpus, qd.RandomDistractors(corpus.keys(), seed=5), prompt, _data_cfg(config), _counter())
    first, _ = qd.build_qlora_records(samples, *args, seed=11)
    again, _ = qd.build_qlora_records(list(reversed(samples)), *args, seed=11)
    assert first == again


def test_retriever_distractors_use_ranked_ids():
    class FakeRetriever:
        def retrieve(self, query, k=10):
            return [("x", 3.0), ("y", 2.0), ("z", 1.0)][:k]

    assert qd.RetrieverDistractors(FakeRetriever()).candidates("q", 2) == ["x", "y"]


def test_viquad_rows_to_samples_and_split():
    rows = [
        {"id": "1", "title": "T1", "context": "C1 có X.", "question": "q1", "is_impossible": False,
         "answers": {"text": ["X"], "answer_start": [5]}},
        {"id": "2", "title": "T1", "context": "C1 có X.", "question": "q2", "is_impossible": True,
         "answers": {"text": [], "answer_start": []}},
        {"id": "3", "title": "T2", "context": "C2.", "question": "q3", "is_impossible": False,
         "answers": {"text": ["C2"], "answer_start": [0]}},
    ]
    samples, corpus = qd.viquad_rows_to_samples(rows)
    assert len(corpus) == 2
    assert samples[0]["positive_ids"] == samples[1]["positive_ids"]  # cùng đoạn văn → cùng chunk
    assert samples[1]["answers"] == []
    train, val = qd.split_by_titles(samples, {"T2"})
    assert [s["qid"] for s in train] == ["1", "2"] and [s["qid"] for s in val] == ["3"]


# ---------------------------------------------------------------------------- T046
def test_mask_prompt_labels_rejects_bad_length():
    with pytest.raises(ValueError):
        mask_prompt_labels([1, 2], prompt_length=3)


def test_tokenize_record_masks_exactly_the_prompt(prompt):
    tok = CharTokenizer()
    ctx = [_chunk("c1", "Quy chế", "Tối đa 24 tín chỉ.")]
    record = {"sample_id": "s", "question": "Tối đa bao nhiêu?", "contexts": ctx,
              "target_response": "Tối đa 24 tín chỉ [1]."}
    feats = tokenize_record(record, tok, prompt, max_seq_len=10_000)
    learned = "".join(chr(t) for t, lab in zip(feats["input_ids"], feats["labels"]) if lab != IGNORE_INDEX)
    assert learned == "Tối đa 24 tín chỉ [1].</>"  # câu trả lời + token kết thúc lượt
    assert feats["attention_mask"] == [1] * len(feats["input_ids"])
    with pytest.raises(ValueError, match="max_seq_len"):
        tokenize_record(record, tok, prompt, max_seq_len=50)


def test_pad_batch_pads_right_with_ignore_index():
    batch = pad_batch([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
                       {"input_ids": [8], "attention_mask": [1], "labels": [8]}], pad_token_id=0)
    assert batch["input_ids"][1] == [8, 0, 0]
    assert batch["attention_mask"][1] == [1, 0, 0]
    assert batch["labels"][1] == [8, -100, -100]


# ---------------------------------------------------------------------------- T047
class ScriptedGenerator(RAGGenerator):
    """RAGGenerator với phần gọi mô hình thay bằng câu trả lời viết sẵn."""

    def __init__(self, config, reply):
        super().__init__(config, model=object(), tokenizer=CharTokenizer())
        self.reply = reply
        self.calls = 0

    def generate_raw(self, question, contexts):
        self.calls += 1
        return self.reply


CTX3 = [_chunk(f"c{i}", f"Tiêu đề {i}", f"Nội dung {i}.") for i in range(1, 4)]


def test_generator_maps_citations(config):
    gen = ScriptedGenerator(config, "Đáp án ở [2] và [9].")
    assert gen.answer("Hỏi?", CTX3) == {"answer": "Đáp án ở [2] và [9].", "cited_ids": ["c2"]}


def test_generator_refusal(config):
    gen = ScriptedGenerator(config, "Không tìm thấy thông tin trong tài liệu.")
    assert gen.answer("Hỏi?", CTX3)["cited_ids"] == []


def test_generator_short_circuits_without_calling_model(config):
    gen = ScriptedGenerator(config, "không được gọi")
    empty_q = gen.answer("   ", CTX3)
    assert empty_q == {"answer": config["generation"]["empty_question_message"], "cited_ids": []}
    no_ctx = gen.answer("Hỏi?", [])
    assert no_ctx == {"answer": config["prompt"]["refusal_text"], "cited_ids": []}
    assert gen.calls == 0


def test_generator_answer_with_raw_keeps_model_output(config):
    # eval_rag.py cần văn bản thô (trước khi lọc [n]) để đo tỉ lệ trích dẫn ngoài phạm vi.
    gen = ScriptedGenerator(config, "Đáp án ở [2] và [9].")
    result, raw = gen.answer_with_raw("Hỏi?", CTX3)
    assert result == {"answer": "Đáp án ở [2] và [9].", "cited_ids": ["c2"]} and raw == "Đáp án ở [2] và [9]."
    assert gen.answer_with_raw("   ", CTX3)[1] == "" and gen.answer_with_raw("Hỏi?", [])[1] == ""
    assert gen.calls == 1


def test_generator_prompt_uses_generation_prompt(config):
    gen = ScriptedGenerator(config, "")
    assert gen.build_prompt("Hỏi?", CTX3).endswith("<assistant>")


# ---------------------------------------------------------------------------- T050
def test_temporary_val_titles_are_deterministic_and_sized():
    titles = [f"Bài {i}" for i in range(50)]
    first = qd.make_temporary_val_titles(titles, 0.10, seed=42)
    assert first == qd.make_temporary_val_titles(reversed(titles), 0.10, seed=42)
    assert len(first) == 5 and first <= set(titles)


def test_train_script_run_name(config):
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "train_qlora.py"
    spec = importlib.util.spec_from_file_location("train_qlora_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.default_run_name(config) == "qlora-qwen3-4b-r16-attn"
    with_mlp = {**config, "lora": {**config["lora"], "target_modules": ["q_proj", "gate_proj"]},
                "training": {**config["training"], "max_steps": 30}}
    assert script.default_run_name(with_mlp) == "qlora-qwen3-4b-r16-mlp-test30steps"


def test_gradient_accumulation_keeps_effective_batch_across_gpu_counts():
    # Kaggle T4 x2 từng chạy batch 32 thay vì 16: Trainer nhân batch mỗi lượt với số GPU (dù mô hình 4-bit
    # chỉ chạy trên GPU 0).
    from src.generation.qlora_trainer import gradient_accumulation_for

    assert gradient_accumulation_for(1, 16, n_gpu=1) == (16, 16)
    assert gradient_accumulation_for(1, 16, n_gpu=2) == (8, 16)
    assert gradient_accumulation_for(1, 16, n_gpu=0) == (16, 16)  # không GPU: coi như 1
    with pytest.raises(ValueError):
        gradient_accumulation_for(1, 15, n_gpu=2)


def test_distractor_pool_only_uses_articles_of_its_own_split(config, prompt):
    samples, corpus = _toy_data()
    corpus["law_0"] = {**_chunk("law_0", "Luật X", "Điều 1."), "domain": "law"}
    # Câu không có đáp án phải có ở cả hai tập, nếu không plan_counts cho 0 mẫu (20% no_answer)
    train, val = samples[:30] + samples[40:50], samples[30:40] + samples[50:]
    val_titles = {corpus[s["positive_ids"][0]]["title"] for s in val}

    pool = qd.distractor_pool(train, corpus)
    titles = {corpus[cid]["title"] for cid in pool}
    assert titles == {corpus[s["positive_ids"][0]]["title"] for s in train}  # cả đoạn khác cùng bài
    assert "wiki_a0_1" in pool and "law_0" not in pool and not titles & val_titles

    records, _ = qd.build_qlora_records(train, corpus, qd.RandomDistractors(pool, seed=5), prompt,
                                        _data_cfg(config), _counter(), seed=5)
    assert records
    assert all(corpus[c["id"]]["title"] not in val_titles for r in records for c in r["contexts"])
    # Có `title` trên câu hỏi thì dùng luôn, kể cả khi đoạn gốc không có trong kho
    assert qd.distractor_pool([{"title": "Nhiễu 3", "positive_ids": ["không-có"]}], corpus) == ["wiki_n3_0"]
