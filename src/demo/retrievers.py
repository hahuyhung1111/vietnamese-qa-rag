"""Dựng bộ truy hồi của US1 theo `configs/retrieval.yaml`, dùng chung cho `scripts/eval_rag.py` (T051) và demo.

Người sở hữu: Hà Huy Hưng

Bốn chế độ, đúng bốn cấp truy hồi của Nguyễn Bảo Duy trong `src/retrieval/`:
- `bm25`: Okapi BM25 (khối `bm25`).
- `dense`: bge-m3 zero-shot hoặc DPR đã huấn luyện, tùy `dense.mode` (khối `dense`, `dpr`).
- `hybrid`: Weighted RRF của BM25 và Dense (khối `hybrid`).
- `rerank`: Cross-Encoder bge-reranker-v2-m3 chấm lại ứng viên của Hybrid (khối `reranker`).

Chỉ mục BM25/FAISS lưu ở đường dẫn trong config và được nạp lại ở lần sau khi cùng tập `chunk_id` với kho (BM25 còn
phải cùng tham số; chỉ mục DPR phải mới hơn checkpoint DPR), nếu không thì dựng lại và ghi đè. Nhờ vậy các lần chạy
`eval_rag.py` (bảng chính, khảo sát k, extractive) truy hồi trên cùng một chỉ mục và không phải mã hóa lại kho.

Demo dựng bộ truy hồi riêng cho từng miền: `index_suffix` (ví dụ `_law`) tách chỉ mục của miền khỏi chỉ mục cả kho, và
`cache` dùng chung giữa các lần gọi để mỗi mô hình (bge-m3, encoder DPR, bge-reranker) chỉ nạp vào GPU một lần, BM25 và
Dense của một tập đoạn chỉ dựng một lần dù người dùng đổi qua lại giữa các chế độ.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RETRIEVER_MODES = ("bm25", "dense", "hybrid", "rerank")

Log = Callable[[str], None]


def _resolve(path: str | Path, suffix: str = "") -> Path:
    """Đường dẫn tính từ gốc repo; `suffix` chèn trước phần mở rộng (`bm25.pkl` + `_law` → `bm25_law.pkl`)."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return p.with_name(f"{p.stem}{suffix}{p.suffix}") if suffix else p


def _cached(cache: dict[Any, Any] | None, key: Any, build: Callable[[], Any]) -> Any:
    if cache is None:
        return build()
    if key not in cache:
        cache[key] = build()
    return cache[key]


def _build_bm25(corpus: Mapping[str, Mapping[str, Any]], cfg: Mapping[str, Any], suffix: str, log: Log) -> Any:
    """BM25 theo khối `bm25`; nạp lại chỉ mục nếu cùng tập đoạn và cùng tham số, nếu không thì lập chỉ mục lại."""
    from src.retrieval.bm25 import BM25Retriever

    b = cfg["bm25"]
    params = (float(b["k1"]), float(b["b"]), b["tokenizer"], bool(b.get("include_title", True)))
    path = _resolve(b["index_path"], suffix) if b.get("index_path") else None
    if path is not None and path.is_file():
        cached = BM25Retriever.load(path)
        if set(cached.doc_ids) == set(corpus) and (cached.k1, cached.b, cached.tokenizer_mode, cached.include_title) == params:
            log(f"[retriever] nạp chỉ mục BM25 {path}")
            return cached
        log(f"[retriever] chỉ mục BM25 {path} không khớp kho hoặc tham số hiện tại, lập chỉ mục lại")
    retriever = BM25Retriever(
        list(corpus.values()), k1=params[0], b=params[1], tokenizer_mode=params[2],
        word_segmenter=b.get("word_segmenter", "auto"), vncorenlp_dir=b.get("vncorenlp_dir"), include_title=params[3],
    )
    if path is not None:
        retriever.save(path)
    return retriever


def _dense_encoders(cfg: Mapping[str, Any]) -> tuple[Callable, Callable[[], Callable], Mapping[str, Any], float]:
    """(mã hóa câu hỏi, hàm tạo bộ mã hóa đoạn, khối config giữ đường dẫn chỉ mục, mốc thời gian của mô hình).

    Mốc thời gian là lần sửa mới nhất của checkpoint DPR (0 với bge-m3): chỉ mục cũ hơn mốc này được mã hóa bằng
    mô hình trước khi huấn luyện lại, nên phải dựng lại dù tập đoạn vẫn khớp.
    """
    import src.retrieval.dense as dense_mod

    d = cfg["dense"]
    if d["mode"] == "zero_shot":
        encode = dense_mod._build_sentence_transformer_encode_fn(
            d["model_name"], max_len=int(d["max_len"]), batch_size=int(d["batch_size"]), fp16=bool(d["fp16"]))
        return encode, lambda: encode, d, 0.0
    if d["mode"] == "dpr":
        p = cfg["dpr"]
        ckpt_dir = _resolve(p["checkpoint_dir"])
        model_time = max((f.stat().st_mtime for f in ckpt_dir.rglob("*") if f.is_file()), default=0.0)
        layout = dense_mod.resolve_dpr_checkpoint_layout(
            ckpt_dir, default_max_len=int(p["max_len"]), default_pooling=p["pooling"],
            default_word_segment=bool(p["word_segment"]), default_word_segmenter=p.get("word_segmenter"))

        def encoder(model_dir: Any) -> Callable:
            return dense_mod._build_hf_encoder_fn(
                model_dir, max_len=layout["max_len"], batch_size=int(d["batch_size"]), fp16=bool(d["fp16"]),
                pooling=layout["pooling"], word_segment=layout["word_segment"], word_segmenter=layout["word_segmenter"])

        query_encode = encoder(layout["query_dir"])
        if layout["shared_encoder"]:
            return query_encode, lambda: query_encode, p, model_time
        passage: list[Callable] = []   # nạp encoder đoạn khi cần mã hóa kho lần đầu, rồi giữ lại

        def passage_encoder() -> Callable:
            if not passage:
                passage.append(encoder(layout["passage_dir"]))
            return passage[0]

        return query_encode, passage_encoder, p, model_time
    raise ValueError(f"dense.mode phải là 'zero_shot' hoặc 'dpr', nhận {d['mode']!r}")


def _build_dense(
    corpus: Mapping[str, Mapping[str, Any]], cfg: Mapping[str, Any], suffix: str, cache: dict | None, log: Log
) -> Any:
    """Dense (bge-m3 zero-shot hoặc DPR); nạp chỉ mục FAISS nếu còn dùng được, nếu không thì mã hóa kho rồi lưu."""
    from src.retrieval.dense import DenseRetriever

    query_encode, passage_encoder, paths, model_time = _cached(
        cache, ("dense_encoders", cfg["dense"]["mode"]), lambda: _dense_encoders(cfg))
    index_path, ids_path = _resolve(paths["index_path"], suffix), _resolve(paths["ids_path"], suffix)
    if index_path.is_file() and ids_path.is_file():
        if index_path.stat().st_mtime < model_time:
            log(f"[retriever] chỉ mục dense {index_path} cũ hơn checkpoint DPR, mã hóa lại")
        elif set(json.loads(ids_path.read_text(encoding="utf-8"))) != set(corpus):
            log(f"[retriever] chỉ mục dense {index_path} không khớp kho hiện tại, mã hóa lại")
        else:
            log(f"[retriever] nạp chỉ mục dense {index_path}")
            return DenseRetriever.load_index(index_path, ids_path, query_encode_fn=query_encode)
    retriever = DenseRetriever.from_chunks(
        list(corpus.values()), query_encode_fn=query_encode, passage_encode_fn=passage_encoder(),
        include_title=bool(cfg["dense"].get("include_title", True)))
    try:
        retriever.save_index(index_path, ids_path)
    except ImportError:
        log("[retriever] không có faiss, bỏ qua lưu chỉ mục dense")
    return retriever


def build_retriever(
    mode: str,
    corpus: Mapping[str, Mapping[str, Any]],
    retrieval_cfg: Mapping[str, Any],
    *,
    index_suffix: str = "",
    cache: dict[Any, Any] | None = None,
    log: Log = print,
) -> Any:
    """Bộ truy hồi `mode` dựng trên kho `{chunk_id: CorpusChunk}` theo `configs/retrieval.yaml`.

    Args:
        mode: `bm25` | `dense` | `hybrid` | `rerank`.
        corpus: kho (hoặc phần kho của một miền) cần truy hồi.
        retrieval_cfg: cấu hình `configs/retrieval.yaml` đã nạp.
        index_suffix: hậu tố tên tệp chỉ mục, để chỉ mục của một phần kho không ghi đè chỉ mục cả kho.
        cache: dict dùng chung giữa các lần gọi để không nạp lại mô hình và không dựng lại BM25/Dense của cùng phần
            kho; khóa gồm `index_suffix`, nên mỗi phần kho phải có hậu tố riêng.
        log: hàm in thông báo nạp/dựng chỉ mục.
    """
    if mode not in RETRIEVER_MODES:
        raise ValueError(f"Bộ truy hồi phải thuộc {RETRIEVER_MODES}, nhận {mode!r}")

    def bm25() -> Any:
        return _cached(cache, ("bm25", index_suffix), lambda: _build_bm25(corpus, retrieval_cfg, index_suffix, log))

    def dense() -> Any:
        return _cached(cache, ("dense", retrieval_cfg["dense"]["mode"], index_suffix),
                       lambda: _build_dense(corpus, retrieval_cfg, index_suffix, cache, log))

    if mode == "bm25":
        return bm25()
    if mode == "dense":
        return dense()

    from src.retrieval.hybrid import HybridRRFRetriever

    h = retrieval_cfg["hybrid"]
    hybrid = HybridRRFRetriever(
        bm25(), dense(), k_rrf=int(h["k_rrf"]), w_bm25=float(h["w_bm25"]), w_dense=float(h["w_dense"]),
        candidate_pool_k=int(h["candidate_pool_k"]))
    if mode == "hybrid":
        return hybrid

    import src.retrieval.reranker as reranker_mod

    r = retrieval_cfg["reranker"]
    scorer = _cached(cache, ("reranker_scorer", r["model_name"]), lambda: reranker_mod._build_bge_reranker_scorer(
        r["model_name"], max_len=int(r["max_len"]), batch_size=int(r["batch_size"]), fp16=bool(r["fp16"])))
    return reranker_mod.CrossEncoderReranker(
        hybrid, corpus, model_name=r["model_name"], candidate_pool_k=int(r["candidate_pool_k"]),
        max_len=int(r["max_len"]), batch_size=int(r["batch_size"]), fp16=bool(r["fp16"]), scorer=scorer)
