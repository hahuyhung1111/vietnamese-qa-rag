"""Kiểm thử tích hợp đầu-cuối: Retriever (US1) -> ExtractiveReader (US2) & RAGGenerator (US3) -> Evaluation (T052).

Người sở hữu: Hà Huy Hưng

Mọi thành phần là code thật của repo, chỉ thay phần cần GPU hoặc chưa huấn luyện:
- Truy hồi: `BM25Retriever` thật; Hybrid RRF + Cross-Encoder Reranker thật với encoder bge-m3 và scorer bge-reranker
  thay bằng hàm giả (đếm bộ ba ký tự), dựng qua `src/demo/retrievers.build_retriever` như `eval_rag.py` và demo.
- Extractive: `ExtractiveReader` + `postprocess_qa_predictions` thật. `span_predictor` là một "mô hình biết đáp án"
  (oracle): tách đoạn theo khoảng trắng thành feature đúng lược đồ của T032 và đặt logit cao ở token đầu/cuối của đáp
  án chuẩn nếu đáp án có trong đoạn, nếu không thì đặt logit cao ở `<s>` (không có đáp án).
- Sinh: `RAGGenerator` thật (hậu xử lý trích dẫn, lọc `[n]` ngoài phạm vi, nhận diện từ chối); chỉ `generate_raw`
  (lời gọi Qwen3-4B) được thay bằng oracle trả "<đáp án> [i]" kèm một trích dẫn sai `[9]`, hoặc câu từ chối.
- Đánh giá: `scripts/eval_rag.py` (`run_evaluation`, `summarize`), `hallucination_metrics`, `retrieval_metrics`,
  `qa_metrics` thật.

Vì reader là oracle, kết quả đúng tính trước được từ chính các đoạn truy hồi: câu có đáp án được trả lời đúng khi và
chỉ khi đoạn chứa đáp án nằm trong ngữ cảnh; câu không có đáp án luôn bị từ chối. Sai lệch nào ở chỗ nối giữa các
phân hệ (sai id, mất thứ tự đoạn, lọc trích dẫn sai, chấm sai nhóm) đều làm các đẳng thức dưới đây vỡ.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.evaluation.hallucination_metrics import detect_semantic_abstention
from src.evaluation.qa_metrics import evaluate_qa, normalize_vietnamese_answer
from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.generation.generator import RAGGenerator
from src.qa.reader import ExtractiveReader
from src.runtime import load_config, load_jsonl, validate_grounded_answer
from tests.mocks import load_mock_corpus

ROOT = Path(__file__).resolve().parents[2]
GEN_CONFIG = load_config(ROOT / "configs" / "generation_qlora.yaml")
REFUSAL = GEN_CONFIG["prompt"]["refusal_text"]
SAMPLES = (load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl")
           + load_jsonl(ROOT / "tests" / "fixtures" / "mock_law_eval.jsonl"))
ORACLE = {s["question"]: list(s["answers"]) for s in SAMPLES}
SYSTEMS = ["extractive", "zero_shot", "qlora"]


def _load_eval_rag():
    spec = importlib.util.spec_from_file_location("eval_rag_e2e", ROOT / "scripts" / "eval_rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


er = _load_eval_rag()


def _find_answer(question: str, text: str) -> tuple[int, int] | None:
    """Vị trí ký tự của đáp án chuẩn (dài nhất trước) trong đoạn, None nếu đoạn không chứa đáp án nào."""
    lowered = text.lower()
    for answer in sorted(ORACLE.get(question, []), key=len, reverse=True):
        pos = lowered.find(answer.lower())
        if pos >= 0:
            return pos, pos + len(answer)
    return None


# ---------------------------------------------------------------- oracle cho hai bộ trả lời
def oracle_span_predictor(question: str, texts: Sequence[str]) -> list[dict[str, Any]]:
    """Một feature mỗi đoạn: token 0 là `<s>`, các token sau là từ (tách khoảng trắng) kèm offset ký tự gốc."""
    from src.qa.postprocess import postprocess_qa_predictions

    features, contexts, starts, ends = [], {}, [], []
    for idx, text in enumerate(texts):
        offsets: list[tuple[int, int] | None] = [None]
        pos = 0
        for word in text.split():
            begin = text.index(word, pos)
            offsets.append((begin, begin + len(word)))
            pos = begin + len(word)
        start, end = np.zeros(len(offsets)), np.zeros(len(offsets))
        span = _find_answer(question, text)
        if span is None:
            start[0] = end[0] = 10.0
        else:
            tokens = [i for i, o in enumerate(offsets) if o is not None and o[1] > span[0] and o[0] < span[1]]
            start[tokens[0]] = end[tokens[-1]] = 10.0
        qid = f"ctx{idx}"
        features.append({"example_id": qid, "offset_mapping": offsets})
        contexts[qid] = text
        starts.append(start)
        ends.append(end)
    width = max(len(s) for s in starts)
    pad = lambda rows: np.stack([np.pad(r, (0, width - len(r)), constant_values=-1e4) for r in rows])  # noqa: E731
    preds = postprocess_qa_predictions(features, pad(starts), pad(ends), contexts, n_best_size=20, max_answer_len=40)
    return [{"text": preds[f"ctx{i}"]["text"], "delta": preds[f"ctx{i}"]["delta"]} for i in range(len(texts))]


class OracleGenerator(RAGGenerator):
    """`RAGGenerator` thật, chỉ thay lời gọi Qwen bằng oracle (không tải mô hình)."""

    def __init__(self) -> None:
        super().__init__(GEN_CONFIG, model=object(), tokenizer=object())
        self.raw_calls = 0

    def generate_raw(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> str:
        self.raw_calls += 1
        for idx, ctx in enumerate(contexts, start=1):
            span = _find_answer(question, ctx["text"])
            if span is not None:
                return f"Theo tài liệu, {ctx['text'][span[0]:span[1]]} [{idx}][9]."
        return REFUSAL


def make_readers() -> dict[str, Any]:
    return {"extractive": ExtractiveReader(oracle_span_predictor, null_threshold=0.0),
            "zero_shot": OracleGenerator(), "qlora": OracleGenerator()}


# ---------------------------------------------------------------- bộ truy hồi thật (encoder giả)
def _fake_encode(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        t = text.lower()
        for i in range(len(t) - 2):
            out[row, hash(t[i:i + 3]) % 64] += 1.0
    return out


@pytest.fixture
def retrieval_cfg(tmp_path, monkeypatch):
    import src.retrieval.dense as dense_mod
    import src.retrieval.reranker as reranker_mod

    monkeypatch.setattr(dense_mod, "_build_sentence_transformer_encode_fn", lambda *a, **kw: _fake_encode)
    monkeypatch.setattr(reranker_mod, "_build_bge_reranker_scorer", lambda *a, **kw: (
        lambda query, passages: [float(len(set(query.lower().split()) & set(p.lower().split()))) for p in passages]))
    cfg = load_config(ROOT / "configs" / "retrieval.yaml")
    cfg["bm25"]["index_path"] = str(tmp_path / "bm25.pkl")
    for block in ("dense", "dpr"):
        cfg[block]["index_path"] = str(tmp_path / f"{block}.faiss")
        cfg[block]["ids_path"] = str(tmp_path / f"{block}_ids.json")
    return cfg


def _run(mode: str, cfg: Mapping[str, Any], k_values=(1, 3)):
    from src.demo.retrievers import build_retriever

    corpus = load_mock_corpus()
    retriever = build_retriever(mode, corpus, cfg, log=lambda _: None)
    readers = make_readers()
    rows = er.run_evaluation(SAMPLES, corpus, retriever, systems=SYSTEMS, k_values=list(k_values),
                             reader_factory=lambda system: readers[system], release=lambda _: None)
    return corpus, retriever, rows


def _contains_answer(row: Mapping[str, Any]) -> bool:
    return any(_find_answer(row["question"], c["text"]) is not None for c in row["contexts"])


# ---------------------------------------------------------------- luồng chính
@pytest.mark.parametrize("mode", ["bm25", "rerank"])
def test_rows_follow_contract_for_every_system_k_and_question(mode, retrieval_cfg):
    corpus, _, rows = _run(mode, retrieval_cfg)
    assert len(rows) == len(SYSTEMS) * 2 * len(SAMPLES)
    for row in rows:
        out = validate_grounded_answer({"answer": row["predicted_answer"], "cited_ids": row["cited_ids"]},
                                       row["contexts"])
        assert set(out["cited_ids"]) <= set(row["context_ids"]) <= set(corpus)
        assert row["latency_sec"] >= row["retrieval_sec"] >= 0.0
    # cùng câu, cùng k: ba hệ thống nhận đúng cùng các đoạn theo cùng thứ tự
    by_key: dict[tuple, list] = {}
    for row in rows:
        by_key.setdefault((row["qid"], row["k"]), []).append(row["context_ids"])
    assert all(len({tuple(ids) for ids in group}) == 1 for group in by_key.values())


@pytest.mark.parametrize("mode", ["bm25", "rerank"])
def test_oracle_answers_iff_retrieved_context_contains_answer(mode, retrieval_cfg):
    _, _, rows = _run(mode, retrieval_cfg)
    for row in rows:
        refused = detect_semantic_abstention(row["predicted_answer"], row["cited_ids"])
        if row["is_impossible"] or not _contains_answer(row):
            assert refused and row["cited_ids"] == [], (row["system"], row["qid"])
        else:
            assert not refused and len(row["cited_ids"]) == 1, (row["system"], row["qid"])
            assert normalize_vietnamese_answer(row["predicted_answer"]) != ""
            cited = next(c for c in row["contexts"] if c["id"] == row["cited_ids"][0])
            assert _find_answer(row["question"], cited["text"]) is not None   # trích đúng đoạn chứa đáp án


def test_generator_filters_out_of_range_citation_from_cited_ids(retrieval_cfg):
    # Hợp đồng: `[n]` ngoài [1, len(contexts)] bị loại khỏi `cited_ids`; văn bản thô giữ nguyên để
    # `invalid_citation_rate` đếm được số lần mô hình bịa nguồn.
    _, _, rows = _run("bm25", retrieval_cfg)
    answered = [r for r in rows if r["system"] == "qlora" and r["cited_ids"]]
    assert answered
    for row in answered:
        assert "[9]" in row["raw_output"]
        assert len(row["cited_ids"]) == 1 and row["cited_ids"][0] in row["context_ids"]


def test_summary_metrics_match_oracle_expectation(retrieval_cfg):
    _, _, rows = _run("rerank", retrieval_cfg)
    summary, _, _ = er.summarize(rows, SAMPLES, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    for k in (1, 3):
        k_rows = [r for r in rows if r["k"] == k and r["system"] == "qlora"]
        answerable = [r for r in k_rows if not r["is_impossible"]]
        # containment chỉ tính trên câu có chuỗi đáp án (zalo_mock_003 chỉ có nhãn đoạn, giống Zalo Legal thật);
        # từ chối nhầm tính trên mọi câu có đáp án
        with_text = [r for r in answerable if r["answers"]]
        assert len(with_text) < len(answerable)
        expected = np.mean([_contains_answer(r) for r in with_text])
        abstain = np.mean([not _contains_answer(r) for r in answerable])
        for system in SYSTEMS:
            prefix = f"k{k}/{system}/overall"
            assert summary[f"{prefix}/false_answer_rate"] == 0.0           # không bao giờ trả lời câu vô nghiệm
            assert summary[f"{prefix}/answer_containment"] == pytest.approx(expected)
            assert summary[f"{prefix}/n_has_answer_text"] == len(with_text)
            assert summary[f"{prefix}/false_abstention_rate"] == pytest.approx(abstain)
            # chỉ bộ sinh mới viết `[9]` (một lần mỗi câu trả lời); extractive không sinh trích dẫn thô
            answered_rate = np.mean([not r["is_impossible"] and _contains_answer(r) for r in k_rows])
            invalid = 0.0 if system == "extractive" else answered_rate
            assert summary[f"{prefix}/invalid_citation_rate"] == pytest.approx(invalid)
            assert summary[f"k{k}/{system}/latency/meets_target"] == 1.0
    assert summary["k3/zero_shot/law/n"] == 4 and summary["k3/zero_shot/wiki/n"] == 6


def test_retrieval_metrics_agree_with_rag_summary(retrieval_cfg):
    corpus, retriever, rows = _run("rerank", retrieval_cfg)
    answerable = [s for s in SAMPLES if not s["is_impossible"] and s["positive_ids"]]
    report = evaluate_retrieval({s["qid"]: [cid for cid, _ in retriever.retrieve(s["question"], 3)] for s in answerable},
                                {s["qid"]: set(s["positive_ids"]) for s in answerable},
                                domains={s["qid"]: s["domain"] for s in answerable}, ks=(1, 3))
    summary, _, _ = er.summarize(rows, SAMPLES, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    for domain in ("wiki", "law"):
        assert report[domain]["Recall@3"] == pytest.approx(summary[f"k3/retrieval/{domain}/recall"])


# ---------------------------------------------------------------- reader trên đoạn đúng (gold context): bảng Extractive QA
def test_extractive_reader_with_gold_contexts_scores_perfectly_on_qa_metrics():
    # Bảng Extractive QA chỉ chấm ViQuAD (wiki): câu luật của Zalo chỉ có đoạn đúng, không có đáp án ngắn.
    corpus = load_mock_corpus()
    reader = ExtractiveReader(oracle_span_predictor, null_threshold=0.0)
    wiki = [s for s in SAMPLES if s["domain"] == "wiki"]
    predictions = {}
    for s in wiki:
        contexts = [corpus[cid] for cid in s["positive_ids"]] or [corpus[next(iter(corpus))]]
        out = reader.answer(s["question"], contexts)
        predictions[s["qid"]] = "" if detect_semantic_abstention(out["answer"], out["cited_ids"]) else out["answer"]
    scores = evaluate_qa(predictions, wiki)
    assert scores["has_ans"]["em"] == scores["no_ans"]["em"] == 1.0
    assert scores["has_ans"]["count"] == 4 and scores["no_ans"]["count"] == 2


# ---------------------------------------------------------------- trường hợp biên
@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected_by_both_readers_without_calling_model(question):
    corpus = load_mock_corpus()
    contexts = list(corpus.values())[:2]
    gen = OracleGenerator()
    for reader in (ExtractiveReader(oracle_span_predictor, null_threshold=0.0), gen):
        out = reader.answer(question, contexts)
        assert out["cited_ids"] == [] and "câu hỏi" in out["answer"].lower()
    assert gen.raw_calls == 0


def test_no_contexts_gives_refusal_for_both_readers():
    gen = OracleGenerator()
    question = SAMPLES[0]["question"]
    for reader in (ExtractiveReader(oracle_span_predictor, null_threshold=0.0), gen):
        out = reader.answer(question, [])
        assert out == {"answer": REFUSAL, "cited_ids": []}
    assert gen.raw_calls == 0


def test_demo_backend_runs_real_retriever_and_readers(retrieval_cfg, monkeypatch):
    from src.demo import app

    monkeypatch.setattr(app, "load_config", lambda path, overrides=None: retrieval_cfg)
    readers = make_readers()
    backend = app.DemoBackend(load_mock_corpus(), retriever_factory=app.make_retriever_factory({}),
                              reader_factory=lambda mode: readers["qlora" if mode == "generative" else "extractive"])
    question = next(s for s in SAMPLES if s["qid"] == "viquad_mock_004")["question"]   # Sông Hồng ... Vân Nam
    for mode in ("generative", "extractive"):
        result = backend.ask(question, "wiki", "rerank", mode, 3)
        assert result["error"] is None and result["contexts"]
        assert {c["domain"] for c in result["contexts"]} == {"wiki"}
        cited = [c for c in result["contexts"] if c["cited"]]
        assert len(cited) == 1 and "vân nam" in result["answer"].lower()


# ---------------------------------------------------------------- reader dựng từ checkpoint (T038)
# Đường thật của T038: qa_meta.json -> ExtractiveReader.from_pretrained -> build_span_predictor ->
# make_span_predictor(featurize, predict_logits). Chỉ phần cần mô hình (cửa sổ trượt + encoder) là oracle, tách thành
# `featurize` (một cửa sổ mỗi đoạn, logit đặt sẵn) và `predict_logits` (gom logit mọi cửa sổ thành mảng [F, L]).
def oracle_featurize(question: str, context: str, example_id: str) -> list[dict[str, Any]]:
    offsets: list[tuple[int, int] | None] = [None]
    pos = 0
    for word in context.split():
        begin = context.index(word, pos)
        offsets.append((begin, begin + len(word)))
        pos = begin + len(word)
    start, end = np.zeros(len(offsets)), np.zeros(len(offsets))
    span = _find_answer(question, context)
    if span is None:
        start[0] = end[0] = 10.0
    else:
        tokens = [i for i, o in enumerate(offsets) if o is not None and o[1] > span[0] and o[0] < span[1]]
        start[tokens[0]] = end[tokens[-1]] = 10.0
    return [{"example_id": example_id, "offset_mapping": offsets, "_start": start, "_end": end}]


def oracle_predict_logits(features: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    width = max(len(f["_start"]) for f in features)
    pad = lambda key: np.stack([np.pad(f[key], (0, width - len(f[key])), constant_values=-1e4)  # noqa: E731
                                for f in features])
    return pad("_start"), pad("_end")


@pytest.fixture
def qa_checkpoint(tmp_path, monkeypatch):
    """Thư mục checkpoint chỉ có qa_meta.json; build_span_predictor dựng span_predictor từ oracle theo meta."""
    import json

    import src.qa.reader as reader_mod

    ckpt = tmp_path / "qa-oracle"
    ckpt.mkdir()
    meta = {"model_name": "oracle", "word_segment": False, "max_len": 256, "stride": 64, "n_best_size": 20,
            "max_answer_len": 40, "null_threshold": 0.0}
    (ckpt / "qa_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    built: list[dict[str, Any]] = []

    def build(checkpoint_dir, meta, **kwargs):
        assert Path(checkpoint_dir) == ckpt
        built.append(dict(meta))
        return reader_mod.make_span_predictor(oracle_featurize, oracle_predict_logits,
                                              n_best_size=int(meta["n_best_size"]),
                                              max_answer_len=int(meta["max_answer_len"]))

    monkeypatch.setattr(reader_mod, "build_span_predictor", build)
    return ckpt, built


def _bm25(cfg):
    from src.demo.retrievers import build_retriever

    corpus = load_mock_corpus()
    return corpus, build_retriever("bm25", corpus, cfg, log=lambda _: None)


def test_checkpoint_reader_through_eval_rag_matches_oracle_reader(retrieval_cfg, qa_checkpoint):
    ckpt, built = qa_checkpoint
    cfg = load_config(ROOT / "configs" / "generation_qlora.yaml", [f"extractive.checkpoint_dir={ckpt}"])
    reader = er.make_reader_factory(cfg)("extractive")
    assert isinstance(reader, ExtractiveReader) and reader.null_threshold == 0.0 and reader.refusal_text == REFUSAL
    assert len(built) == 1 and (built[0]["max_len"], built[0]["stride"]) == (256, 64)

    corpus, retriever = _bm25(retrieval_cfg)
    run = lambda r: er.run_evaluation(SAMPLES, corpus, retriever, systems=["extractive"], k_values=[1, 3],  # noqa: E731
                                      reader_factory=lambda _: r, release=lambda _: None)
    from_ckpt = {(row["qid"], row["k"]): (row["predicted_answer"], row["cited_ids"]) for row in run(reader)}
    direct = {(row["qid"], row["k"]): (row["predicted_answer"], row["cited_ids"])
              for row in run(ExtractiveReader(oracle_span_predictor, null_threshold=0.0))}
    assert from_ckpt == direct and len(from_ckpt) == 2 * len(SAMPLES)


def _load_eval_qa():
    import sys

    name = "eval_qa_e2e"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval_qa.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_eval_qa_real_mode_scores_gold_contexts_and_extractive_rag(retrieval_cfg, qa_checkpoint, tmp_path,
                                                                   monkeypatch):
    import json

    ckpt, _ = qa_checkpoint
    eq = _load_eval_qa()
    corpus, retriever = _bm25(retrieval_cfg)
    wiki = [s for s in SAMPLES if s["domain"] == "wiki"]
    fallback = next(iter(corpus))           # câu không đáp án: đọc một đoạn bất kỳ, oracle phải từ chối
    with_context = [{**s, "context": corpus[s["positive_ids"][0] if s["positive_ids"] else fallback]["text"]}
                    for s in wiki]
    monkeypatch.setattr(eq, "load_test_samples", lambda config, **kwargs: with_context)
    monkeypatch.setattr(eq, "_load_rag_inputs", lambda args, seed: (corpus, wiki, retriever))
    out = tmp_path / "eval_qa"
    assert eq.main(["--config", "configs/qa_phobert.yaml", "--checkpoint-dir", str(ckpt), "--output-dir", str(out),
                    "--sweep-threshold", "--rag", "--k", "3", "--override", "wandb.enabled=false"]) == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    gold = summary["models"]["qa-phobert-maxlen256"]
    assert gold["has_ans"]["em"] == gold["no_ans"]["em"] == 1.0 and gold["null_threshold"] == 0.0
    (rag,) = summary["rag"].values()
    # oracle trả lời đúng khi và chỉ khi một trong 3 đoạn truy hồi chứa đáp án; câu không đáp án luôn từ chối
    answerable = [s for s in wiki if not s["is_impossible"]]
    top3 = {s["qid"]: [cid for cid, _ in retriever.retrieve(s["question"], 3)] for s in answerable}
    contains = [any(_find_answer(s["question"], corpus[cid]["text"]) for cid in top3[s["qid"]]) for s in answerable]
    assert rag["has_ans"]["em"] == pytest.approx(np.mean(contains)) and rag["no_ans"]["em"] == 1.0
    assert rag["gold_in_context"] == pytest.approx(
        np.mean([bool(set(s["positive_ids"]) & set(top3[s["qid"]])) for s in answerable]))
    assert rag["k"] == 3


def test_checkpoint_reader_handles_edge_cases(qa_checkpoint):
    ckpt, _ = qa_checkpoint
    reader = ExtractiveReader.from_pretrained(ckpt, refusal_text=REFUSAL)
    corpus = load_mock_corpus()
    question = next(s for s in SAMPLES if s["qid"] == "viquad_mock_004")["question"]
    gold = next(c for c in corpus.values() if _find_answer(question, c["text"]))
    assert reader.answer("  ", [gold])["cited_ids"] == []                       # câu hỏi rỗng
    assert reader.answer(question, []) == {"answer": REFUSAL, "cited_ids": []}  # không có đoạn
    empty = {**gold, "id": "rong", "text": ""}                                  # đoạn rỗng: luôn từ chối đoạn đó
    out = reader.answer(question, [empty, gold, dict(gold, id="trung")])        # hai đoạn trùng nội dung
    assert out["cited_ids"] == [gold["id"]] and "vân nam" in out["answer"].lower()
