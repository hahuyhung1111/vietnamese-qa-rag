"""Kiểm thử phần dựng bộ truy hồi US1 dùng chung cho `scripts/eval_rag.py` và demo (`src/demo/retrievers.py`).

Người sở hữu: Hà Huy Hưng

Encoder bge-m3 / DPR và scorer bge-reranker được thay bằng hàm giả (không tải mô hình); BM25, Dense (FAISS hoặc NumPy),
Hybrid RRF và Reranker là lớp thật của `src/retrieval`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.demo import app
from src.demo import retrievers as rt
from src.runtime import load_config
from tests.mocks import load_mock_corpus

ROOT = Path(__file__).resolve().parents[2]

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
    first = rt.build_retriever("bm25", corpus, cfg, log=lambda _: None)
    assert isinstance(first, BM25Retriever) and (tmp_path / "bm25.pkl").is_file()
    assert (first.k1, first.b, first.tokenizer_mode) == (cfg["bm25"]["k1"], cfg["bm25"]["b"], cfg["bm25"]["tokenizer"])
    _check_retrieves(first, corpus)

    def no_rebuild(*a, **kw):
        raise AssertionError("không được lập chỉ mục lại khi chỉ mục trên đĩa khớp kho")

    monkeypatch.setattr(BM25Retriever, "__init__", no_rebuild)
    second = rt.build_retriever("bm25", corpus, cfg, log=lambda _: None)
    assert second.doc_ids == first.doc_ids


def test_build_bm25_rebuilds_stale_index(tmp_path):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    partial = dict(list(corpus.items())[:3])
    rt.build_retriever("bm25", partial, cfg, log=lambda _: None)
    logs = []
    retriever = rt.build_retriever("bm25", corpus, cfg, log=logs.append)
    assert set(retriever.doc_ids) == set(corpus)
    assert any("không khớp" in m for m in logs)


def test_build_dense_zero_shot_uses_config(tmp_path, fake_models):
    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    retriever = rt.build_retriever("dense", corpus, cfg, log=lambda _: None)
    assert isinstance(retriever, DenseRetriever) and set(retriever.doc_ids) == set(corpus)
    assert fake_models["st"][0]["model_name"] == cfg["dense"]["model_name"] == "BAAI/bge-m3"
    assert fake_models["st"][0]["max_len"] == cfg["dense"]["max_len"]
    _check_retrieves(retriever, corpus)


def test_build_dense_reuses_faiss_index(tmp_path, fake_models, monkeypatch):
    pytest.importorskip("faiss")
    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    rt.build_retriever("dense", corpus, cfg, log=lambda _: None)
    assert (tmp_path / "dense.faiss").is_file()

    def no_rebuild(*a, **kw):
        raise AssertionError("không được mã hóa lại kho khi chỉ mục FAISS khớp kho")

    monkeypatch.setattr(DenseRetriever, "from_chunks", no_rebuild)
    _check_retrieves(rt.build_retriever("dense", corpus, cfg, log=lambda _: None), corpus)


def test_build_dense_dpr_loads_both_encoders_from_checkpoint(tmp_path, fake_models):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path, dense__mode="dpr", dpr__checkpoint_dir=str(tmp_path / "dpr"))
    retriever = rt.build_retriever("dense", corpus, cfg, log=lambda _: None)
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
    retriever = rt.build_retriever("hybrid", corpus, cfg, log=lambda _: None)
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
    retriever = rt.build_retriever("rerank", corpus, cfg, log=lambda _: None)
    assert isinstance(retriever, CrossEncoderReranker)
    assert isinstance(retriever.base_retriever, HybridRRFRetriever)
    assert retriever.candidate_pool_k == cfg["reranker"]["candidate_pool_k"]
    _check_retrieves(retriever, corpus)
    assert fake_models["scorer"][0]["model_name"] == cfg["reranker"]["model_name"] == "BAAI/bge-reranker-v2-m3"


def test_build_retriever_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        rt.build_retriever("splade", load_mock_corpus(), _retrieval_cfg(tmp_path), log=lambda _: None)


def test_build_dense_dpr_reencodes_when_checkpoint_is_newer_than_index(tmp_path, fake_models, monkeypatch):
    pytest.importorskip("faiss")
    import os

    from src.retrieval.dense import DenseRetriever

    corpus = load_mock_corpus()
    ckpt = tmp_path / "dpr"
    ckpt.mkdir()
    (ckpt / "dpr_meta.json").write_text("{}", encoding="utf-8")
    cfg = _retrieval_cfg(tmp_path, dense__mode="dpr", dpr__checkpoint_dir=str(ckpt))
    rt.build_retriever("dense", corpus, cfg, log=lambda _: None)
    index = tmp_path / "dpr.faiss"
    old = index.stat().st_mtime - 100
    os.utime(index, (old, old))
    os.utime(ckpt / "dpr_meta.json", (old + 50, old + 50))   # huấn luyện lại DPR sau khi đã lập chỉ mục

    encoded = []
    real_from_chunks = DenseRetriever.from_chunks.__func__
    monkeypatch.setattr(DenseRetriever, "from_chunks",
                        classmethod(lambda cls, *a, **kw: encoded.append(1) or real_from_chunks(cls, *a, **kw)))
    logs = []
    rt.build_retriever("dense", corpus, cfg, log=logs.append)
    assert encoded == [1] and any("cũ hơn" in m for m in logs)


# ---------------------------------------------------------------- dùng cho demo: chỉ mục theo miền, nạp mô hình một lần
def _domain_corpus(corpus, domain):
    return {cid: c for cid, c in corpus.items() if c["domain"] == domain}


def test_index_suffix_keeps_domain_indexes_apart(tmp_path, fake_models):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    rt.build_retriever("hybrid", corpus, cfg, log=lambda _: None)
    law = _domain_corpus(corpus, "law")
    retriever = rt.build_retriever("hybrid", law, cfg, index_suffix="_law", log=lambda _: None)
    assert (tmp_path / "bm25_law.pkl").is_file() and (tmp_path / "dense_ids_law.json").is_file()
    assert set(retriever.bm25_retriever.doc_ids) == set(law)
    # chỉ mục cả kho không bị chỉ mục miền law ghi đè
    logs = []
    full = rt.build_retriever("bm25", corpus, cfg, log=logs.append)
    assert set(full.doc_ids) == set(corpus) and any("nạp chỉ mục BM25" in m for m in logs)


def test_shared_cache_loads_each_model_once(tmp_path, fake_models):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    cache: dict = {}
    hybrid = rt.build_retriever("hybrid", corpus, cfg, cache=cache, log=lambda _: None)
    rerank = rt.build_retriever("rerank", corpus, cfg, cache=cache, log=lambda _: None)
    dense = rt.build_retriever("dense", corpus, cfg, cache=cache, log=lambda _: None)
    assert rerank.base_retriever.bm25_retriever is hybrid.bm25_retriever
    assert dense is hybrid.dense_retriever
    law = _domain_corpus(corpus, "law")
    rerank_law = rt.build_retriever("rerank", law, cfg, index_suffix="_law", cache=cache, log=lambda _: None)
    rerank.retrieve("Hà Nội", 3)
    rerank_law.retrieve("lao động", 3)
    assert len(fake_models["st"]) == 1          # bge-m3 nạp một lần cho mọi chế độ và miền
    assert len(fake_models["scorer"]) == 1      # bge-reranker cũng vậy


def test_demo_retriever_factory_uses_retrieval_config_and_domain_indexes(tmp_path, fake_models, monkeypatch):
    corpus = load_mock_corpus()
    cfg = _retrieval_cfg(tmp_path)
    monkeypatch.setattr(app, "load_config", lambda path, overrides=None: cfg)
    factory = app.make_retriever_factory({"retrieval_config": "configs/retrieval.yaml"})
    law_chunks = [c for c in corpus.values() if c["domain"] == "law"]
    law = factory("bm25", law_chunks)
    assert set(law.doc_ids) == {c["id"] for c in law_chunks} and (tmp_path / "bm25_law.pkl").is_file()
    full = factory("rerank", list(corpus.values()))
    assert (tmp_path / "bm25.pkl").is_file()
    assert {cid for cid, _ in full.retrieve("Hà Nội", 5)} <= set(corpus)
    factory("hybrid", list(corpus.values()))
    assert len(fake_models["st"]) == 1


def test_demo_config_points_to_retrieval_config():
    cfg = load_config(ROOT / "configs" / "demo.yaml")
    assert (ROOT / cfg["retrieval_config"]).is_file()
    assert app.RETRIEVER_MODES == rt.RETRIEVER_MODES
