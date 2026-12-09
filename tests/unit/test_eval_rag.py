"""Kiểm thử kịch bản đánh giá RAG toàn diện `scripts/eval_rag.py` (T051), chạy bằng bản giả lập, không cần GPU.

Người sở hữu: Hà Huy Hưng
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from src.runtime import load_config, load_jsonl
from tests.mocks import MockExtractiveReader, MockGenerativeReader, MockRetriever, load_mock_corpus

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "generation_qlora.yaml"
REFUSAL = "Không tìm thấy thông tin trong tài liệu."


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_rag_script", ROOT / "scripts" / "eval_rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


er = _load_script()


def _clock(step=1.0):
    t = [0.0]

    def clock():
        t[0] += step
        return t[0]

    return clock


def _mock_samples():
    return load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl") + \
        load_jsonl(ROOT / "tests" / "fixtures" / "mock_law_eval.jsonl")


def _mock_readers():
    return {"zero_shot": MockGenerativeReader, "qlora": MockGenerativeReader, "extractive": MockExtractiveReader}


def _run(samples=None, corpus=None, systems=("extractive", "zero_shot", "qlora"), k_values=(1, 3), **kw):
    corpus = corpus or load_mock_corpus()
    samples = samples if samples is not None else _mock_samples()
    readers = _mock_readers()
    return er.run_evaluation(
        samples, corpus, MockRetriever(corpus), systems=list(systems), k_values=list(k_values),
        reader_factory=lambda system: readers[system](), clock=kw.pop("clock", _clock()), **kw)


# ---------------------------------------------------------------- truy hồi và chạy từng hệ thống
def test_rows_cover_every_system_k_and_question():
    rows = _run()
    samples = _mock_samples()
    assert len(rows) == len(samples) * 3 * 2
    keys = {(r["system"], r["k"], r["qid"]) for r in rows}
    assert len(keys) == len(rows)


def test_contexts_are_shared_across_systems_and_prefixes_across_k():
    rows = _run()
    by = {(r["system"], r["k"], r["qid"]): tuple(r["context_ids"]) for r in rows}
    for qid in {r["qid"] for r in rows}:
        k1 = {by[(s, 1, qid)] for s in ("extractive", "zero_shot", "qlora")}
        k3 = {by[(s, 3, qid)] for s in ("extractive", "zero_shot", "qlora")}
        assert len(k1) == 1 and len(k3) == 1           # mọi hệ thống nhận cùng ngữ cảnh
        (c1,), (c3,) = k1, k3
        assert c3[: len(c1)] == c1 and len(c1) <= 1 and len(c3) <= 3


def test_retrieval_runs_once_per_question():
    corpus = load_mock_corpus()
    calls = []

    class Counting(MockRetriever):
        def retrieve(self, query, k=10):
            calls.append(k)
            return super().retrieve(query, k)

    readers = _mock_readers()
    er.run_evaluation(_mock_samples(), corpus, Counting(corpus), systems=["zero_shot", "qlora"], k_values=[1, 3, 5],
                      reader_factory=lambda s: readers[s](), clock=_clock())
    assert calls == [5] * len(_mock_samples())


def test_each_system_is_loaded_once_and_released():
    loaded, released = [], []
    readers = _mock_readers()

    def factory(system):
        loaded.append(system)
        return readers[system]()

    corpus = load_mock_corpus()
    er.run_evaluation(_mock_samples(), corpus, MockRetriever(corpus), systems=["zero_shot", "qlora"], k_values=[1, 3],
                      reader_factory=factory, release=lambda reader: released.append(type(reader).__name__),
                      clock=_clock())
    assert loaded == ["zero_shot", "qlora"] and len(released) == 2


def test_latency_is_retrieval_plus_answer():
    # Đồng hồ tăng 1 giây mỗi lần gọi: truy hồi 1 giây/câu, trả lời 1 giây/câu -> latency 2 giây.
    rows = _run(systems=["zero_shot"], k_values=[1])
    assert all(r["retrieval_sec"] == pytest.approx(1.0) and r["answer_sec"] == pytest.approx(1.0) for r in rows)
    assert all(r["latency_sec"] == pytest.approx(2.0) for r in rows)


def test_raw_output_from_answer_with_raw_when_available():
    class RawReader(MockGenerativeReader):
        def answer_with_raw(self, question, contexts):
            result = self.answer(question, contexts)
            return result, result["answer"] + " [9]"

    corpus = load_mock_corpus()
    rows = er.run_evaluation(_mock_samples()[:2], corpus, MockRetriever(corpus), systems=["zero_shot"], k_values=[1],
                             reader_factory=lambda s: RawReader(), clock=_clock())
    assert all(r["raw_output"].endswith("[9]") for r in rows)
    plain = _run(samples=_mock_samples()[:2], systems=["extractive"], k_values=[1])
    assert all(r["raw_output"] == r["predicted_answer"] for r in plain)


def test_reader_output_is_validated():
    class Liar:
        def answer(self, question, contexts):
            return {"answer": "Bịa [1].", "cited_ids": ["khong_ton_tai"]}

    corpus = load_mock_corpus()
    with pytest.raises(ValueError):
        er.run_evaluation(_mock_samples()[:1], corpus, MockRetriever(corpus), systems=["zero_shot"], k_values=[1],
                          reader_factory=lambda s: Liar(), clock=_clock())


@pytest.mark.parametrize(("systems", "k_values"), [(["gpt"], [1]), (["zero_shot"], []), (["zero_shot"], [0])])
def test_bad_arguments_raise(systems, k_values):
    with pytest.raises(ValueError):
        _run(systems=systems, k_values=k_values)


# ---------------------------------------------------------------- tổng hợp chỉ số
def test_summary_has_metrics_per_k_system_latency_and_gold_in_context():
    samples = _mock_samples()
    rows = _run()
    summary, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    for k in (1, 3):
        for system in ("extractive", "zero_shot", "qlora"):
            assert f"k{k}/{system}/overall/answer_containment" in summary
            assert summary[f"k{k}/{system}/latency/mean_sec"] == pytest.approx(2.0)
            assert summary[f"k{k}/{system}/latency/meets_target"] == 1.0
            assert summary[f"k{k}/{system}/latency/under_target_rate"] == 1.0
        assert 0.0 <= summary[f"k{k}/retrieval/wiki/gold_in_context"] <= 1.0
        assert f"k{k}/retrieval/law/gold_in_context" in summary
    assert summary["k1/retrieval/wiki/gold_in_context"] <= summary["k3/retrieval/wiki/gold_in_context"]
    assert all(isinstance(v, (int, float)) for v in summary.values())


def test_latency_target_flag():
    rows = _run(systems=["zero_shot"], k_values=[1], clock=_clock(10.0))   # 20 giây/câu
    summary, _, _ = er.summarize(rows, _mock_samples(), k_values=[1], main_k=1, latency_target_sec=15.0)
    assert summary["k1/zero_shot/latency/mean_sec"] == pytest.approx(20.0)
    assert summary["k1/zero_shot/latency/meets_target"] == 0.0
    assert summary["k1/zero_shot/latency/under_target_rate"] == 0.0


def test_audit_skipped_with_warning_when_not_enough_questions():
    rows = _run()
    _, audit, warnings = er.summarize(rows, _mock_samples(), k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                      audit_sample_size=100, double_annotated_size=30)
    assert audit == [] and any("100 mẫu" in w for w in warnings)


def test_nli_only_on_main_k():
    calls = []

    def scorer(premise, hypothesis):
        calls.append(hypothesis)
        return 0.5

    rows = _run(systems=["zero_shot"], k_values=[1, 3])
    summary, _, _ = er.summarize(rows, _mock_samples(), k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                 nli_scorer=scorer)
    assert "k3/zero_shot/overall/faithfulness" in summary
    assert "k1/zero_shot/overall/faithfulness" not in summary


def _big_dataset():
    """Đủ câu cho 100 mẫu chấm tay: 30 wiki có đáp án, 20 wiki không đáp án, 15 law."""
    corpus, samples = {}, []
    plan = [("wiki", False, 30), ("wiki", True, 20), ("law", False, 15)]
    for domain, impossible, n in plan:
        for i in range(n):
            cid = f"{domain}_{int(impossible)}_{i}_0"
            corpus[cid] = {"id": cid, "title": f"Bài {domain} {i}", "text": f"Chủ đề {domain} số {i} có giá trị {i}.",
                           "domain": domain, "source": "test"}
            samples.append({"qid": f"q_{domain}_{int(impossible)}_{i}", "question": f"Chủ đề {domain} số {i} là gì?",
                            "answers": [] if impossible else [f"giá trị {i}"], "positive_ids": [cid],
                            "is_impossible": impossible, "domain": domain})
    return samples, corpus


def test_audit_built_at_main_k_and_reused_from_fixed_qids():
    samples, corpus = _big_dataset()
    rows = _run(samples=samples, corpus=corpus, systems=["zero_shot", "qlora"], k_values=[1, 3])
    _, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                      audit_sample_size=100, double_annotated_size=30, seed=42)
    assert len(audit) == 100 and warnings == []
    assert all(len(a["contexts"]) <= 3 for a in audit)
    qids = sorted({a["qid"] for a in audit})
    _, again, _ = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                               audit_sample_size=100, double_annotated_size=30, seed=7, fixed_qids=qids)
    assert [a["audit_id"] + a["qid"] for a in again] == [a["audit_id"] + a["qid"] for a in audit]


def test_main_k_must_be_in_k_values():
    with pytest.raises(ValueError):
        er.summarize(_run(k_values=[1]), _mock_samples(), k_values=[1], main_k=5, latency_target_sec=15.0)


# ---------------------------------------------------------------- dữ liệu và chống rò rỉ
def test_limit_per_domain_is_seeded():
    samples, _ = _big_dataset()
    a = er.limit_per_domain(samples, 5, seed=1)
    assert a == er.limit_per_domain(samples, 5, seed=1)
    assert sum(s["domain"] == "wiki" for s in a) == 5 and sum(s["domain"] == "law" for s in a) == 5
    assert er.limit_per_domain(samples, None, seed=1) == samples


def test_overlap_with_qlora_training_data_is_rejected(tmp_path):
    train = tmp_path / "qlora_train.jsonl"
    train.write_text(json.dumps({"qid": "viquad_mock_001"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="viquad_mock_001"):
        er.check_no_training_overlap(_mock_samples(), train)
    er.check_no_training_overlap(_mock_samples(), tmp_path / "khong_co.jsonl")      # không có tệp: bỏ qua


def test_load_eval_samples_validates_against_corpus(tmp_path):
    corpus = load_mock_corpus()
    path = tmp_path / "wiki_test.jsonl"
    path.write_text(json.dumps({"qid": "x", "question": "Q?", "answers": ["a"], "positive_ids": ["khong_co"],
                                "is_impossible": False, "domain": "wiki"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        er.load_eval_samples({"wiki": path}, corpus)


# ---------------------------------------------------------------- ghi kết quả và CLI
def test_write_outputs(tmp_path):
    samples = _mock_samples()
    rows = _run()
    summary, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    er.write_outputs(tmp_path, rows, summary, audit, warnings + ["cảnh báo thử"],
                     audit_jsonl=tmp_path / "audit.jsonl", audit_csv=tmp_path / "audit.csv",
                     audit_qids_path=tmp_path / "audit_qids.txt")
    pred = load_jsonl(tmp_path / "predictions_zero_shot_k3.jsonl")
    assert len(pred) == len(samples) and "contexts" not in pred[0] and pred[0]["context_ids"]
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["metrics"] == summary and "cảnh báo thử" in saved["warnings"]
    with (tmp_path / "summary_table.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    assert {(r["k"], r["system"], r["scope"]) for r in table} >= {("3", "qlora", "overall"), ("1", "extractive", "wiki")}
    assert not (tmp_path / "audit.jsonl").exists()          # không có mẫu chấm tay thì không ghi


def test_cli_mock_end_to_end(tmp_path):
    out = tmp_path / "eval"
    splits_file = ROOT / "data" / "splits" / "audit_qids.txt"
    existed = splits_file.exists()
    code = er.main(["--mock", "--k", "1", "3", "--override", f"eval.output_dir={out}"])
    assert code == 0
    assert (out / "summary.json").is_file() and (out / "predictions_qlora_k3.jsonl").is_file()
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["mock"] is True and any("100 mẫu" in w for w in saved["warnings"])
    assert splits_file.exists() == existed            # chế độ giả lập không ghi vào data/splits


def test_config_has_eval_block():
    cfg = load_config(CONFIG)
    ev = cfg["eval"]
    assert cfg["retrieval_k"] in ev["k_values"]
    assert set(ev["systems"]) == {"extractive", "zero_shot", "qlora"}
    assert ev["latency_target_sec"] == 15
    assert set(ev["eval_paths"]) == {"wiki", "law"}


# ---------------------------------------------------------------- nối bộ truy hồi US1 (build_retriever)
# Encoder bge-m3 / DPR và scorer bge-reranker được thay bằng hàm giả (không tải mô hình); BM25, Dense (NumPy khi
# không có faiss), Hybrid RRF và Reranker là lớp thật của src/retrieval.
RETRIEVAL_CONFIG = ROOT / "configs" / "retrieval.yaml"


def _retrieval_cfg(tmp_path, **overrides):
    cfg = load_config(RETRIEVAL_CONFIG)
    cfg["bm25"]["index_path"] = str(tmp_path / "bm25.pkl")
    for block in ("dense", "dpr"):
        cfg[block]["index_path"] = str(tmp_path / f"{block}.faiss")
        cfg[block]["ids_path"] = str(tmp_path / f"{block}_ids.json")
    for dotted, value in overrides.items():
        block, key = dotted.split("__")
        cfg[block][key] = value
    return cfg


def _fake_encode(texts):
    """Vector đếm bộ ba ký tự băm vào 64 chiều: câu hỏi chung nhiều chữ với đoạn nào thì gần đoạn đó."""
    import numpy as np

    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        t = text.lower()
        for i in range(len(t) - 2):
            out[row, hash(t[i:i + 3]) % 64] += 1.0
    return out


@pytest.fixture
def fake_models(monkeypatch):
    import src.retrieval.dense as dense_mod
    import src.retrieval.reranker as reranker_mod

    calls = {"st": [], "hf": [], "scorer": []}

    def fake_st(model_name="BAAI/bge-m3", **kw):
        calls["st"].append({"model_name": model_name, **kw})
        return _fake_encode

    def fake_hf(model_path, **kw):
        calls["hf"].append({"model_path": str(model_path), **kw})
        return _fake_encode

    def fake_layout(checkpoint_dir, **kw):
        root = Path(checkpoint_dir)
        return {"shared_encoder": False, "query_dir": root / "query_encoder", "passage_dir": root / "passage_encoder",
                "max_len": 256, "pooling": "mean", "word_segment": True, "word_segmenter": "auto"}

    def fake_scorer(model_name="BAAI/bge-reranker-v2-m3", **kw):
        calls["scorer"].append({"model_name": model_name, **kw})
        return lambda query, passages: [float(len(set(query.split()) & set(p.split()))) for p in passages]

    monkeypatch.setattr(dense_mod, "_build_sentence_transformer_encode_fn", fake_st)
    monkeypatch.setattr(dense_mod, "_build_hf_encoder_fn", fake_hf)
    monkeypatch.setattr(dense_mod, "resolve_dpr_checkpoint_layout", fake_layout)
    monkeypatch.setattr(reranker_mod, "_build_bge_reranker_scorer", fake_scorer)
    return calls


def _check_retrieves(retriever, corpus, k=3):
    question = next(iter(corpus.values()))["text"][:60]
    hits = retriever.retrieve(question, k)
    assert 0 < len(hits) <= k and all(cid in corpus for cid, _ in hits)


def test_build_bm25_saves_index_then_reuses_it(tmp_path, monkeypatch):
    from src.retrieval.bm25 import BM25Retriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    first = er.build_retriever("bm25", corpus, cfg, log=lambda _: None)
    assert isinstance(first, BM25Retriever) and (tmp_path / "bm25.pkl").is_file()
    assert (first.k1, first.b, first.tokenizer_mode) == (cfg["bm25"]["k1"], cfg["bm25"]["b"], cfg["bm25"]["tokenizer"])
    _check_retrieves(first, corpus)

    def no_rebuild(*a, **kw):
        raise AssertionError("không được lập chỉ mục lại khi chỉ mục trên đĩa khớp kho")

    monkeypatch.setattr(BM25Retriever, "__init__", no_rebuild)
    second = er.build_retriever("bm25", corpus, cfg, log=lambda _: None)
    assert second.doc_ids == first.doc_ids


def test_build_bm25_rebuilds_stale_index(tmp_path):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    partial = dict(list(corpus.items())[:3])
    er.build_retriever("bm25", partial, cfg, log=lambda _: None)
    logs = []
    retriever = er.build_retriever("bm25", corpus, cfg, log=logs.append)
    assert set(retriever.doc_ids) == set(corpus)
    assert any("không khớp" in m for m in logs)


def test_build_dense_zero_shot_uses_config(tmp_path, fake_models):
    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    retriever = er.build_retriever("dense", corpus, cfg, log=lambda _: None)
    assert isinstance(retriever, DenseRetriever) and set(retriever.doc_ids) == set(corpus)
    assert fake_models["st"][0]["model_name"] == cfg["dense"]["model_name"] == "BAAI/bge-m3"
    assert fake_models["st"][0]["max_len"] == cfg["dense"]["max_len"]
    _check_retrieves(retriever, corpus)


def test_build_dense_reuses_faiss_index(tmp_path, fake_models, monkeypatch):
    pytest.importorskip("faiss")
    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    er.build_retriever("dense", corpus, cfg, log=lambda _: None)
    assert (tmp_path / "dense.faiss").is_file()

    def no_rebuild(*a, **kw):
        raise AssertionError("không được mã hóa lại kho khi chỉ mục FAISS khớp kho")

    monkeypatch.setattr(DenseRetriever, "from_chunks", no_rebuild)
    _check_retrieves(er.build_retriever("dense", corpus, cfg, log=lambda _: None), corpus)


def test_build_dense_dpr_loads_both_encoders_from_checkpoint(tmp_path, fake_models):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path, dense__mode="dpr", dpr__checkpoint_dir=str(tmp_path / "dpr"))
    retriever = er.build_retriever("dense", corpus, cfg, log=lambda _: None)
    paths = sorted(Path(c["model_path"]).name for c in fake_models["hf"])
    assert paths == ["passage_encoder", "query_encoder"]
    assert all(c["word_segment"] is True for c in fake_models["hf"]) and not fake_models["st"]
    _check_retrieves(retriever, corpus)


def test_build_hybrid_combines_bm25_and_dense_with_config_weights(tmp_path, fake_models):
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRRFRetriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path, hybrid__w_bm25=0.3, hybrid__w_dense=0.7)
    retriever = er.build_retriever("hybrid", corpus, cfg, log=lambda _: None)
    assert isinstance(retriever, HybridRRFRetriever)
    assert isinstance(retriever.bm25_retriever, BM25Retriever)
    assert isinstance(retriever.dense_retriever, DenseRetriever)
    assert (retriever.k_rrf, retriever.w_bm25, retriever.w_dense) == (cfg["hybrid"]["k_rrf"], 0.3, 0.7)
    assert retriever.candidate_pool_k == cfg["hybrid"]["candidate_pool_k"]
    _check_retrieves(retriever, corpus)


def test_build_rerank_wraps_hybrid(tmp_path, fake_models):
    from src.retrieval.hybrid import HybridRRFRetriever
    from src.retrieval.reranker import CrossEncoderReranker

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    retriever = er.build_retriever("rerank", corpus, cfg, log=lambda _: None)
    assert isinstance(retriever, CrossEncoderReranker)
    assert isinstance(retriever.base_retriever, HybridRRFRetriever)
    assert retriever.candidate_pool_k == cfg["reranker"]["candidate_pool_k"]
    _check_retrieves(retriever, corpus)
    assert fake_models["scorer"][0]["model_name"] == cfg["reranker"]["model_name"] == "BAAI/bge-reranker-v2-m3"


def test_build_retriever_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        er.build_retriever("splade", load_mock_corpus(), _retrieval_cfg(tmp_path), log=lambda _: None)


def test_eval_config_retriever_mode_is_supported():
    assert load_config(CONFIG)["eval"]["retriever_mode"] in er.RETRIEVER_MODES


def test_build_dense_dpr_reencodes_when_checkpoint_is_newer_than_index(tmp_path, fake_models, monkeypatch):
    pytest.importorskip("faiss")
    import os

    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    ckpt = tmp_path / "dpr"
    ckpt.mkdir()
    (ckpt / "dpr_meta.json").write_text("{}", encoding="utf-8")
    cfg = _retrieval_cfg(tmp_path, dense__mode="dpr", dpr__checkpoint_dir=str(ckpt))
    er.build_retriever("dense", corpus, cfg, log=lambda _: None)
    index = tmp_path / "dpr.faiss"
    old = index.stat().st_mtime - 100
    os.utime(index, (old, old))
    os.utime(ckpt / "dpr_meta.json", (old + 50, old + 50))   # huấn luyện lại DPR sau khi đã lập chỉ mục

    encoded = []
    real_from_chunks = DenseRetriever.from_chunks.__func__
    monkeypatch.setattr(DenseRetriever, "from_chunks",
                        classmethod(lambda cls, *a, **kw: encoded.append(1) or real_from_chunks(cls, *a, **kw)))
    logs = []
    er.build_retriever("dense", corpus, cfg, log=logs.append)
    assert encoded == [1] and any("cũ hơn" in m for m in logs)
