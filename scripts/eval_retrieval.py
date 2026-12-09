"""Kịch bản CLI đánh giá so sánh 4 cấp độ truy hồi tách biệt theo miền và khảo sát ablation (T025, T075–T079).

Người sở hữu: Nguyễn Bảo Duy

Đánh giá đầy đủ 4 cấp độ truy hồi trên cùng tập đánh giá cố định (tách biệt `overall`, `wiki`, `law`, `edu`)
với các độ đo `Recall@1`, `Recall@5`, `Recall@10`, `Recall@20` và `MRR@10` tự cài đặt:
    - Cấp độ 1 (Baseline): `bm25_syllable` & `bm25_word` (`BM25Retriever`)
    - Cấp độ 2: `dense_zero_shot` (`BAAI/bge-m3`) & `dense_dpr` (`vinai/phobert-base-v2` checkpoint)
    - Cấp độ 3: `hybrid_rrf` (`HybridRRFRetriever`)
    - Cấp độ 4: `reranker` (`CrossEncoderReranker` dùng `BAAI/bge-reranker-v2-m3`)

Quy tắc bảo vệ thực nghiệm (Nguyên tắc III & VI — T075–T079):
    - Khi truyền `--ablation` mà không chỉ định `--split`, mặc định chạy trên `val` để bảo vệ tập `test`.
    - Trước khi chạy trên `test` thật, bắt buộc đối chiếu 100% `qid` duy nhất của các miền bắt buộc
      (`wiki`, `law`) với các tệp cố định trong `data/splits/`.
    - Ghi đầy đủ metric từng hệ thống, từng biến thể ablation, split và config thực dùng lên W&B;
      lưu `wandb_run_id` và `git_commit` vào bảng kết quả JSON/Markdown.
    - Bảo toàn định danh câu hỏi xuyên miền bằng khóa tổ hợp `f"{domain}::{qid}"`, chặn `qid` trùng
      trong cùng miền và `positive_ids` không tồn tại trong corpus.

Cách chạy (từ thư mục gốc của repo):
    # Kiểm định nhanh trên dữ liệu mẫu giả lập (tests/fixtures/) kèm toàn bộ ablation
    python scripts/eval_retrieval.py --config configs/retrieval.yaml --mock --ablation all

    # Khảo sát ablation trên tập val (mặc định tự chọn --split val)
    python scripts/eval_retrieval.py --config configs/retrieval.yaml --ablation all

    # Đánh giá cuối 4 cấp độ trên tập test cố định
    python scripts/eval_retrieval.py --config configs/retrieval.yaml --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_metrics import evaluate_retrieval  # noqa: E402
from src.retrieval.base import Retriever  # noqa: E402
from src.retrieval.bm25 import BM25Retriever  # noqa: E402
from src.retrieval.chunker import chunk_document  # noqa: E402
from src.retrieval.corpus_builder import _match_answer_chunks  # noqa: E402
from src.retrieval.dense import DenseRetriever  # noqa: E402
from src.retrieval.hybrid import HybridRRFRetriever  # noqa: E402
from src.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from src.retrieval.tokenizers import normalize_nfc, tokenize_syllable  # noqa: E402
from src.runtime import _get_git_commit, init_wandb, load_config, load_jsonl, set_seed  # noqa: E402

ALL_SYSTEMS: tuple[str, ...] = (
    "bm25_syllable",
    "bm25_word",
    "dense_zero_shot",
    "dense_dpr",
    "hybrid_rrf",
    "reranker",
)
ALL_ABLATIONS: tuple[str, ...] = ("tokenizer", "rrf_weights", "pool_k", "chunk_size")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá 4 cấp độ truy hồi tách biệt theo miền và chạy khảo sát ablation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/retrieval.yaml",
        help="Đường dẫn tới tệp cấu hình YAML (mặc định: configs/retrieval.yaml).",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default=None,
        help=(
            "Tập đánh giá: 'val' hoặc 'test'. Mặc định tự chọn 'val' khi có --ablation, "
            "và 'test' khi chỉ chạy đánh giá cuối."
        ),
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_SYSTEMS],
        help="Danh sách cấp độ truy hồi cần đánh giá (mặc định: all).",
    )
    parser.add_argument(
        "--ablation",
        nargs="*",
        default=[],
        choices=["all", *ALL_ABLATIONS],
        help="Các trục ablation cần chạy (tokenizer, rrf_weights, pool_k, chunk_size hoặc all).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy kiểm định nhanh bằng tests/fixtures/ và encoder/scorer giả lập không tải mạng.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Ghi đè tham số cấu hình dạng key.subkey=value.",
    )
    return parser.parse_args(argv)


def resolve_eval_split(explicit_split: str | None, requested_ablations: Sequence[str]) -> str:
    """Xác định tập đánh giá hợp lệ theo quy tắc bảo vệ tập test (T075).

    - Nếu có `--ablation` mà không chỉ định `--split`: mặc định `"val"`.
    - Nếu không có `--ablation` và không chỉ định `--split`: mặc định `"test"`.
    - Chặn chạy `--ablation` trực tiếp trên `--split test` để tránh tinh chỉnh siêu tham số trên test.
    """
    has_ablation = bool(requested_ablations)
    if explicit_split is None:
        return "val" if has_ablation else "test"
    if explicit_split == "test" and has_ablation:
        raise ValueError(
            "Không được chạy khảo sát --ablation trực tiếp trên --split test (Nguyên tắc VI). "
            "Hãy chạy ablation trên --split val và giữ --split test cho đánh giá cuối."
        )
    return explicit_split


def verify_fixed_test_splits(
    config: Mapping[str, Any],
    samples_by_domain: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """Đối chiếu `qid` duy nhất của từng miền bắt buộc trên tập `test` với danh sách cố định `data/splits/` (T075)."""
    data_cfg = config.get("data", {})
    required_domains = list(data_cfg.get("required_test_domains", ["wiki", "law"]))
    splits_dir = Path(data_cfg.get("splits_dir", ROOT / "data" / "splits"))
    split_files = data_cfg.get("split_files", {})

    for dom in required_domains:
        if dom not in samples_by_domain or not samples_by_domain[dom]:
            raise ValueError(
                f"Thiếu dữ liệu tập test cho miền bắt buộc {dom!r} trước khi chạy đánh giá cuối."
            )

        split_key = f"{dom}_test"
        split_path = Path(split_files.get(split_key, splits_dir / f"{dom}_test_qids.txt"))
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Thiếu tệp danh sách test cố định cho miền {dom!r}: {split_path}"
            )

        expected_qids = [
            normalize_nfc(line)
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if normalize_nfc(line)
        ]
        if len(expected_qids) != len(set(expected_qids)):
            raise ValueError(f"Danh sách test cố định {split_path} chứa qid trùng lặp")

        actual_qids = [normalize_nfc(str(s["qid"])) for s in samples_by_domain[dom]]
        if len(actual_qids) != len(set(actual_qids)):
            raise ValueError(f"Tập test miền {dom!r} chứa qid trùng lặp")

        expected_set = set(expected_qids)
        actual_set = set(actual_qids)
        if actual_set != expected_set:
            missing = sorted(expected_set - actual_set)[:5]
            extra = sorted(actual_set - expected_set)[:5]
            raise ValueError(
                f"Tập test miền {dom!r} không khớp danh sách cố định {split_path}: "
                f"thiếu {len(expected_set - actual_set)} qid (ví dụ {missing}), "
                f"dư {len(actual_set - expected_set)} qid (ví dụ {extra})"
            )


def _load_eval_data(
    config: Mapping[str, Any],
    *,
    split: str,
    mock_mode: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Nạp `chunks` (list), `corpus_map` (`{id: chunk}`) và `eval_samples` cho split chỉ định."""
    if mock_mode:
        fixtures = ROOT / "tests" / "fixtures"
        chunks = load_jsonl(fixtures / "mock_corpus.jsonl")
        corpus_map = {str(c["id"]): c for c in chunks}
        samples = load_jsonl(fixtures / "mock_wiki_eval.jsonl") + load_jsonl(
            fixtures / "mock_law_eval.jsonl"
        )
        return chunks, corpus_map, samples

    data_cfg = config.get("data", {})
    corpus_path = Path(data_cfg.get("corpus_path", "data/processed/corpus.jsonl"))
    chunks = load_jsonl(corpus_path)
    corpus_map = {str(c["id"]): c for c in chunks}

    paths_key = "val_paths" if split == "val" else "eval_paths"
    domain_paths = data_cfg.get(paths_key, {})
    required_domains = set(data_cfg.get("required_test_domains", ["wiki", "law"]))

    samples_by_domain: dict[str, list[dict[str, Any]]] = {}
    samples: list[dict[str, Any]] = []
    for domain_key, path_str in domain_paths.items():
        path = Path(path_str)
        if path.is_file():
            loaded = load_jsonl(path)
            samples_by_domain[str(domain_key)] = loaded
            samples.extend(loaded)
        elif split == "test" and domain_key in required_domains:
            raise FileNotFoundError(
                f"Thiếu tệp đánh giá test cho miền bắt buộc {domain_key!r}: {path}"
            )
        else:
            print(
                f"[Cảnh báo] Bỏ qua tệp đánh giá miền '{domain_key}' chưa tồn tại: {path}",
                file=sys.stderr,
            )

    if split == "test":
        verify_fixed_test_splits(config, samples_by_domain)

    return chunks, corpus_map, samples


def _make_mock_encode_fn(chunks: Sequence[Mapping[str, Any]]) -> Any:
    """Tạo hàm mã hóa bag-of-syllables nhẹ cho chế độ `--mock` (không tải mạng)."""
    vocab_set: set[str] = set()
    for chunk in chunks:
        vocab_set.update(tokenize_syllable(f"{chunk.get('title', '')} {chunk.get('text', '')}"))
    vocab = sorted(vocab_set)
    token_to_idx = {tok: i for i, tok in enumerate(vocab)}
    dim = max(1, len(vocab))

    def _encode(texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in tokenize_syllable(text):
                col = token_to_idx.get(tok)
                if col is not None:
                    mat[row_idx, col] += 1.0
        return mat

    return _encode


def _mock_rerank_scorer(query: str, passages: list[str]) -> list[float]:
    """Hàm chấm điểm Cross-Encoder giả lập nhẹ cho chế độ `--mock`."""
    q_tokens = set(tokenize_syllable(query))
    if not q_tokens:
        return [0.0 for _ in passages]
    scores: list[float] = []
    for passage in passages:
        p_tokens = set(tokenize_syllable(passage))
        overlap = len(q_tokens & p_tokens)
        scores.append(float(overlap) / float(len(q_tokens)))
    return scores


def evaluate_single_retriever(
    retriever: Retriever,
    samples: Sequence[Mapping[str, Any]],
    *,
    ks: tuple[int, ...],
    mrr_k: int,
    top_k_retrieve: int,
    corpus_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Chạy `retriever.retrieve` với khóa tổ hợp `(domain, qid)` chống ghi đè xuyên miền (T079)."""
    eval_k = max(top_k_retrieve, max(ks), mrr_k)
    predictions: dict[str, list[str]] = {}
    ground_truth: dict[str, set[str]] = {}
    domains: dict[str, str] = {}

    t0 = time.perf_counter()
    for sample in samples:
        qid = normalize_nfc(str(sample["qid"]))
        domain = str(sample.get("domain", "wiki"))
        composite_key = f"{domain}::{qid}"
        if composite_key in ground_truth:
            raise ValueError(f"Phát hiện qid trùng lặp trong cùng miền {domain!r}: qid={qid!r}")

        positives = {str(pid) for pid in sample.get("positive_ids", [])}
        if corpus_ids is not None:
            missing = sorted(pid for pid in positives if pid not in corpus_ids)
            if missing:
                raise ValueError(
                    f"Mẫu ({domain}, qid={qid!r}) tham chiếu positive_ids không tồn tại trong corpus: {missing}"
                )

        ground_truth[composite_key] = positives
        domains[composite_key] = domain
        if not positives:
            predictions[composite_key] = []
            continue
        hits = retriever.retrieve(str(sample["question"]), k=eval_k)
        predictions[composite_key] = [cid for cid, _ in hits]
    elapsed = time.perf_counter() - t0

    metrics = evaluate_retrieval(
        predictions=predictions,
        ground_truth=ground_truth,
        domains=domains,
        ks=ks,
        mrr_k=mrr_k,
    )
    num_valid = int(metrics["overall"].get("count", 0))
    avg_ms = (elapsed * 1000.0 / num_valid) if num_valid > 0 else 0.0
    return {
        "metrics": metrics,
        "elapsed_sec": round(elapsed, 4),
        "avg_latency_ms": round(avg_ms, 3),
    }


def _reconstruct_documents_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Tái tạo văn bản gốc theo từng tài liệu từ danh sách chunks để chạy ablation `chunk_size` (T078).

    Ghép các đoạn con cùng `base_doc_id` (tách phần hậu tố `_<chunk_idx>`) theo đúng thứ tự
    và khử phần chồng lấp ở biên để kích thước mới lớn hơn (ví dụ 512) có thể ghép liền nội dung
    qua ranh giới chunk cũ.

    Returns:
        `(docs_by_base_id, old_chunk_id_to_base_id)`
    """
    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    old_to_base: dict[str, str] = {}

    for chunk in chunks:
        cid = str(chunk["id"])
        parts = cid.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_id, idx = parts[0], int(parts[1])
        else:
            base_id, idx = cid, 0
        grouped.setdefault(base_id, []).append((idx, chunk))
        old_to_base[cid] = base_id

    docs: dict[str, dict[str, Any]] = {}
    for base_id, items in grouped.items():
        items.sort(key=lambda x: x[0])
        merged_words: list[str] = []
        for _, ch in items:
            words = normalize_nfc(str(ch["text"])).split()
            if not merged_words:
                merged_words.extend(words)
                continue
            # Khử phần chồng lấp tối đa ở biên giữa đoạn trước và đoạn kế tiếp
            max_ov = min(len(merged_words), len(words))
            overlap_len = 0
            for cand in range(max_ov, 0, -1):
                if merged_words[-cand:] == words[:cand]:
                    overlap_len = cand
                    break
            merged_words.extend(words[overlap_len:])

        first = items[0][1]
        docs[base_id] = {
            "base_id": base_id,
            "title": normalize_nfc(str(first["title"])),
            "text": " ".join(merged_words),
            "domain": str(first["domain"]),
            "source": str(first["source"]),
        }

    return docs, old_to_base


def build_rechunked_corpus_and_samples(
    chunks: Sequence[Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tái phân đoạn tài liệu gốc theo `chunk_size` và tạo qrels theo bằng chứng thật (T078).

    - Với mẫu có `answers` (ví dụ miền `wiki`): chỉ gán các đoạn con thực sự chứa đáp án
      thông qua `_match_answer_chunks` (đoạn con không chứa đáp án tuyệt đối không được chấm đúng).
    - Với mẫu không có `answers` (ví dụ miền `law`): gán theo các đoạn con của tài liệu dương tính.
    """
    docs, old_to_base = _reconstruct_documents_from_chunks(chunks)
    eff_overlap = min(chunk_overlap, max(0, chunk_size - 1))

    rechunked_all: list[dict[str, Any]] = []
    base_to_new_chunks: dict[str, list[dict[str, Any]]] = {}

    for base_id, doc in docs.items():
        sub_chunks = chunk_document(
            doc_id=base_id,
            title=doc["title"],
            text=doc["text"],
            domain=doc["domain"],
            source=doc["source"],
            chunk_size=chunk_size,
            chunk_overlap=eff_overlap,
        )
        base_to_new_chunks[base_id] = sub_chunks
        rechunked_all.extend(sub_chunks)

    remapped_samples: list[dict[str, Any]] = []
    for sample in samples:
        orig_pids = [str(pid) for pid in sample.get("positive_ids", [])]
        if not orig_pids:
            remapped_samples.append({**sample, "positive_ids": []})
            continue

        base_ids: list[str] = []
        for pid in orig_pids:
            bid = old_to_base.get(pid)
            if bid and bid not in base_ids:
                base_ids.append(bid)

        answers = [normalize_nfc(str(a)) for a in sample.get("answers", []) if normalize_nfc(str(a))]
        new_pids: list[str] = []

        if answers:
            for bid in base_ids:
                doc_chunks = base_to_new_chunks.get(bid, [])
                doc_full_text = docs[bid]["text"]
                if not doc_chunks:
                    continue
                if any(ans.lower() in doc_full_text.lower() for ans in answers):
                    matched = _match_answer_chunks(
                        doc_chunks,
                        answers,
                        full_context=doc_full_text,
                        chunk_size=chunk_size,
                        extra_chunks_sink=rechunked_all,
                    )
                    for cid in matched:
                        if cid not in new_pids:
                            new_pids.append(cid)
        else:
            for bid in base_ids:
                for ch in base_to_new_chunks.get(bid, []):
                    cid = str(ch["id"])
                    if cid not in new_pids:
                        new_pids.append(cid)

        remapped_samples.append({**sample, "positive_ids": new_pids})

    return rechunked_all, remapped_samples


def _build_retrievers(
    config: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    corpus_map: Mapping[str, Mapping[str, Any]],
    requested_systems: set[str],
    *,
    mock_mode: bool,
) -> tuple[dict[str, Retriever], dict[str, str]]:
    """Khởi tạo các bộ truy hồi được yêu cầu theo cấu hình YAML; trả về `(retrievers, skipped_notes)`."""
    bm25_cfg = config.get("bm25", {})
    dense_cfg = config.get("dense", {})
    dpr_cfg = config.get("dpr", {})
    hybrid_cfg = config.get("hybrid", {})
    rerank_cfg = config.get("reranker", {})

    retrievers: dict[str, Retriever] = {}
    skipped: dict[str, str] = {}

    need_bm25_syl = bool(requested_systems & {"bm25_syllable", "hybrid_rrf", "reranker"})
    need_bm25_word = "bm25_word" in requested_systems
    need_dense_zs = bool(requested_systems & {"dense_zero_shot", "hybrid_rrf", "reranker"})
    need_dense_dpr = "dense_dpr" in requested_systems

    bm25_syl: BM25Retriever | None = None
    if need_bm25_syl:
        bm25_syl = BM25Retriever(
            chunks,
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
            tokenizer_mode="syllable",
            include_title=bool(bm25_cfg.get("include_title", True)),
        )
        if "bm25_syllable" in requested_systems:
            retrievers["bm25_syllable"] = bm25_syl

    if need_bm25_word:
        retrievers["bm25_word"] = BM25Retriever(
            chunks,
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
            tokenizer_mode="word",
            word_segmenter=bm25_cfg.get("word_segmenter", "auto"),
            vncorenlp_dir=bm25_cfg.get("vncorenlp_dir"),
            include_title=bool(bm25_cfg.get("include_title", True)),
        )

    dense_zs: DenseRetriever | None = None
    if need_dense_zs:
        if mock_mode:
            dense_zs = DenseRetriever.from_chunks(chunks, encode_fn=_make_mock_encode_fn(chunks))
        else:
            dense_zs = DenseRetriever.from_chunks(
                chunks,
                mode="zero_shot",
                model_name=str(dense_cfg.get("model_name", "BAAI/bge-m3")),
                max_len=int(dense_cfg.get("max_len", 512)),
                batch_size=int(dense_cfg.get("batch_size", 64)),
                fp16=bool(dense_cfg.get("fp16", True)),
                include_title=bool(dense_cfg.get("include_title", True)),
            )
        if "dense_zero_shot" in requested_systems:
            retrievers["dense_zero_shot"] = dense_zs

    if need_dense_dpr:
        if mock_mode:
            retrievers["dense_dpr"] = DenseRetriever.from_chunks(
                chunks, encode_fn=_make_mock_encode_fn(chunks)
            )
        else:
            ckpt_dir = Path(dpr_cfg.get("checkpoint_dir", "checkpoints/dpr"))
            if ckpt_dir.is_dir():
                retrievers["dense_dpr"] = DenseRetriever.from_chunks(
                    chunks,
                    mode="dpr",
                    checkpoint_dir=ckpt_dir,
                    max_len=int(dpr_cfg.get("max_len", 256)),
                    batch_size=int(dense_cfg.get("batch_size", 64)),
                    fp16=bool(dpr_cfg.get("fp16", True)),
                    pooling=str(dpr_cfg.get("pooling", "mean")),
                    word_segment=bool(dpr_cfg.get("word_segment", True)),
                    include_title=bool(dense_cfg.get("include_title", True)),
                )
            else:
                skipped["dense_dpr"] = f"Chưa tìm thấy checkpoint DPR tại {ckpt_dir}"

    hybrid: HybridRRFRetriever | None = None
    if bool(requested_systems & {"hybrid_rrf", "reranker"}):
        assert bm25_syl is not None and dense_zs is not None
        hybrid = HybridRRFRetriever(
            bm25_retriever=bm25_syl,
            dense_retriever=dense_zs,
            k_rrf=int(hybrid_cfg.get("k_rrf", 60)),
            w_bm25=float(hybrid_cfg.get("w_bm25", 0.5)),
            w_dense=float(hybrid_cfg.get("w_dense", 0.5)),
            candidate_pool_k=int(hybrid_cfg.get("candidate_pool_k", 50)),
        )
        if "hybrid_rrf" in requested_systems:
            retrievers["hybrid_rrf"] = hybrid

    if "reranker" in requested_systems:
        assert hybrid is not None
        retrievers["reranker"] = CrossEncoderReranker(
            base_retriever=hybrid,
            corpus=corpus_map,
            model_name=str(rerank_cfg.get("model_name", "BAAI/bge-reranker-v2-m3")),
            candidate_pool_k=int(rerank_cfg.get("candidate_pool_k", 50)),
            max_len=int(rerank_cfg.get("max_len", 512)),
            batch_size=int(rerank_cfg.get("batch_size", 32)),
            fp16=bool(rerank_cfg.get("fp16", True)),
            scorer=_mock_rerank_scorer if mock_mode else None,
        )

    return retrievers, skipped


def run_ablations(
    config: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    corpus_map: Mapping[str, Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    axes: Sequence[str],
    *,
    ks: tuple[int, ...],
    mrr_k: int,
    top_k_retrieve: int,
    mock_mode: bool,
    wandb_run: Any | None = None,
    reranker_scorer_override: Any | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Chạy các khảo sát ablation (mỗi biến thể đổi đúng một yếu tố so với cấu hình gốc)."""
    bm25_cfg = config.get("bm25", {})
    hybrid_cfg = config.get("hybrid", {})
    rerank_cfg = config.get("reranker", {})
    abl_cfg = config.get("ablation", {})
    corpus_ids = set(corpus_map.keys())

    results: dict[str, list[dict[str, Any]]] = {}

    bm25_base: BM25Retriever | None = None
    dense_base: DenseRetriever | None = None

    def _get_bm25_base() -> BM25Retriever:
        nonlocal bm25_base
        if bm25_base is None:
            bm25_base = BM25Retriever(
                chunks,
                k1=float(bm25_cfg.get("k1", 1.5)),
                b=float(bm25_cfg.get("b", 0.75)),
                tokenizer_mode=bm25_cfg.get("tokenizer", "syllable"),
                include_title=bool(bm25_cfg.get("include_title", True)),
            )
        return bm25_base

    def _get_dense_base() -> DenseRetriever:
        nonlocal dense_base
        if dense_base is None:
            if mock_mode:
                dense_base = DenseRetriever.from_chunks(chunks, encode_fn=_make_mock_encode_fn(chunks))
            else:
                dense_cfg = config.get("dense", {})
                dense_base = DenseRetriever.from_chunks(
                    chunks,
                    mode="zero_shot",
                    model_name=str(dense_cfg.get("model_name", "BAAI/bge-m3")),
                    max_len=int(dense_cfg.get("max_len", 512)),
                    batch_size=int(dense_cfg.get("batch_size", 64)),
                    fp16=bool(dense_cfg.get("fp16", True)),
                    include_title=bool(dense_cfg.get("include_title", True)),
                )
        return dense_base

    def _log_ablation_variant(axis: str, variant: str, ev: Mapping[str, Any]) -> None:
        if wandb_run is None:
            return
        flat_log: dict[str, Any] = {
            f"ablation/{axis}/{variant}/avg_latency_ms": ev.get("avg_latency_ms", 0.0),
        }
        for dom, m_dict in ev["metrics"].items():
            for metric_name, val in m_dict.items():
                flat_log[f"ablation/{axis}/{variant}/{dom}/{metric_name}"] = val
        wandb_run.log(flat_log)

    # 1. Ablation: tách âm tiết vs tách từ trên BM25
    if "tokenizer" in axes:
        rows: list[dict[str, Any]] = []
        for mode in abl_cfg.get("tokenizers", ["syllable", "word"]):
            ret = BM25Retriever(
                chunks,
                k1=float(bm25_cfg.get("k1", 1.5)),
                b=float(bm25_cfg.get("b", 0.75)),
                tokenizer_mode=mode,
                word_segmenter=bm25_cfg.get("word_segmenter", "auto"),
                include_title=bool(bm25_cfg.get("include_title", True)),
            )
            ev = evaluate_single_retriever(
                ret,
                samples,
                ks=ks,
                mrr_k=mrr_k,
                top_k_retrieve=top_k_retrieve,
                corpus_ids=corpus_ids,
            )
            variant = f"bm25_tokenizer={mode}"
            _log_ablation_variant("tokenizer", variant, ev)
            rows.append({"variant": variant, "tokenizer": mode, **ev})
        results["tokenizer"] = rows

    # 2. Ablation: trọng số Hybrid RRF (w_bm25, w_dense)
    if "rrf_weights" in axes:
        rows = []
        k_rrf = int(hybrid_cfg.get("k_rrf", 60))
        pool_k = int(hybrid_cfg.get("candidate_pool_k", 50))
        for pair in abl_cfg.get("rrf_weights", [[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]]):
            w_b, w_d = float(pair[0]), float(pair[1])
            ret = HybridRRFRetriever(
                bm25_retriever=_get_bm25_base(),
                dense_retriever=_get_dense_base(),
                k_rrf=k_rrf,
                w_bm25=w_b,
                w_dense=w_d,
                candidate_pool_k=pool_k,
            )
            ev = evaluate_single_retriever(
                ret,
                samples,
                ks=ks,
                mrr_k=mrr_k,
                top_k_retrieve=top_k_retrieve,
                corpus_ids=corpus_ids,
            )
            variant = f"rrf_w=({w_b:.1f},{w_d:.1f})"
            _log_ablation_variant("rrf_weights", variant, ev)
            rows.append({"variant": variant, "w_bm25": w_b, "w_dense": w_d, **ev})
        results["rrf_weights"] = rows

    # 3. Ablation: số lượng ứng viên candidate_pool_k đưa vào Cross-Encoder (T077)
    # Giữ cố định nguồn ứng viên Hybrid RRF gốc, chỉ đổi duy nhất Reranker.candidate_pool_k
    if "pool_k" in axes:
        rows = []
        base_hybrid_pool = int(hybrid_cfg.get("candidate_pool_k", 50))
        hybrid_fixed = HybridRRFRetriever(
            bm25_retriever=_get_bm25_base(),
            dense_retriever=_get_dense_base(),
            k_rrf=int(hybrid_cfg.get("k_rrf", 60)),
            w_bm25=float(hybrid_cfg.get("w_bm25", 0.5)),
            w_dense=float(hybrid_cfg.get("w_dense", 0.5)),
            candidate_pool_k=max(base_hybrid_pool, max(int(p) for p in abl_cfg.get("candidate_pool_ks", [10, 20, 50]))),
        )
        scorer = reranker_scorer_override if reranker_scorer_override is not None else (
            _mock_rerank_scorer if mock_mode else None
        )
        for pool_k in abl_cfg.get("candidate_pool_ks", [10, 20, 50]):
            pool_int = int(pool_k)
            rerank_ret = CrossEncoderReranker(
                base_retriever=hybrid_fixed,
                corpus=corpus_map,
                model_name=str(rerank_cfg.get("model_name", "BAAI/bge-reranker-v2-m3")),
                candidate_pool_k=pool_int,
                max_len=int(rerank_cfg.get("max_len", 512)),
                batch_size=int(rerank_cfg.get("batch_size", 32)),
                fp16=bool(rerank_cfg.get("fp16", True)),
                scorer=scorer,
            )
            ev = evaluate_single_retriever(
                rerank_ret,
                samples,
                ks=ks,
                mrr_k=mrr_k,
                top_k_retrieve=top_k_retrieve,
                corpus_ids=corpus_ids,
            )
            cutoff_rule = (
                f"pool_k={pool_int} < max(ks)={max(ks)}: Recall@k với k > {pool_int} giữ nguyên kết quả top-{pool_int}"
                if pool_int < max(ks)
                else f"pool_k={pool_int} >= max(ks)={max(ks)}"
            )
            variant = f"candidate_pool_k={pool_int}"
            _log_ablation_variant("pool_k", variant, ev)
            rows.append(
                {
                    "variant": variant,
                    "candidate_pool_k": pool_int,
                    "effective_pool_k": pool_int,
                    "cutoff_rule": cutoff_rule,
                    **ev,
                }
            )
        results["pool_k"] = rows

    # 4. Ablation: kích thước phân đoạn chunk_size tái tạo từ tài liệu gốc & qrels theo bằng chứng thật (T078)
    if "chunk_size" in axes:
        rows = []
        overlap = int(abl_cfg.get("chunk_overlap", 50))
        for cs in abl_cfg.get("chunk_sizes", [256, 384, 512]):
            cs_int = int(cs)
            rechunked, remapped_samples = build_rechunked_corpus_and_samples(
                chunks, samples, chunk_size=cs_int, chunk_overlap=overlap
            )
            rechunked_ids = {str(c["id"]) for c in rechunked}
            ret = BM25Retriever(
                rechunked,
                k1=float(bm25_cfg.get("k1", 1.5)),
                b=float(bm25_cfg.get("b", 0.75)),
                tokenizer_mode=bm25_cfg.get("tokenizer", "syllable"),
                include_title=bool(bm25_cfg.get("include_title", True)),
            )
            ev = evaluate_single_retriever(
                ret,
                remapped_samples,
                ks=ks,
                mrr_k=mrr_k,
                top_k_retrieve=top_k_retrieve,
                corpus_ids=rechunked_ids,
            )
            variant = f"chunk_size={cs_int}"
            _log_ablation_variant("chunk_size", variant, ev)
            rows.append(
                {
                    "variant": variant,
                    "chunk_size": cs_int,
                    "chunk_overlap": overlap,
                    "num_chunks": len(rechunked),
                    **ev,
                }
            )
        results["chunk_size"] = rows

    return results


def _flatten_metrics_rows(
    system_reports: Mapping[str, Mapping[str, Any]],
    *,
    ks: tuple[int, ...],
    mrr_k: int,
) -> list[dict[str, Any]]:
    """Chuyển báo cáo lồng nhau `{system: {metrics: {domain: {...}}}}` sang bảng phẳng để xuất CSV/Markdown."""
    rows: list[dict[str, Any]] = []
    for sys_name, payload in system_reports.items():
        metrics_by_domain = payload["metrics"]
        avg_ms = payload.get("avg_latency_ms", 0.0)
        for domain_name, m in metrics_by_domain.items():
            row: dict[str, Any] = {
                "system": sys_name,
                "domain": domain_name,
                "count": int(m.get("count", 0)),
            }
            for k in ks:
                row[f"Recall@{k}"] = round(float(m.get(f"Recall@{k}", 0.0)), 4)
            row[f"MRR@{mrr_k}"] = round(float(m.get(f"MRR@{mrr_k}", 0.0)), 4)
            row["avg_latency_ms"] = avg_ms
            rows.append(row)
    return rows


def _format_markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """Định dạng danh sách bản ghi thành bảng Markdown sẵn sàng chèn báo cáo."""
    if not rows:
        return "_Không có kết quả._\n"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def save_evaluation_outputs(
    output_dir: Path,
    *,
    system_reports: Mapping[str, Mapping[str, Any]],
    skipped: Mapping[str, str],
    ablation_reports: Mapping[str, list[dict[str, Any]]],
    ks: tuple[int, ...],
    mrr_k: int,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Lưu bảng kết quả truy hồi và ablation ra JSON, CSV và Markdown kèm metadata truy vết W&B/git."""
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["system", "domain", "count", *[f"Recall@{k}" for k in ks], f"MRR@{mrr_k}", "avg_latency_ms"]

    flat_rows = _flatten_metrics_rows(system_reports, ks=ks, mrr_k=mrr_k)
    json_path = output_dir / "retrieval_results.json"
    csv_path = output_dir / "retrieval_table.csv"
    md_path = output_dir / "retrieval_table.md"

    meta = dict(metadata or {})
    json_path.write_text(
        json.dumps(
            {
                "metadata": meta,
                "systems": system_reports,
                "skipped": dict(skipped),
                "ablations": ablation_reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat_rows)

    md_sections = [
        "# Bảng Đánh giá 4 Cấp độ Truy hồi Đa miền\n",
        f"- **Split**: `{meta.get('split', 'unknown')}` | **Git commit**: `{meta.get('git_commit', 'unknown')}` | **W&B run ID**: `{meta.get('wandb_run_id') or 'disabled'}`\n",
        _format_markdown_table(flat_rows, columns),
    ]
    if ablation_reports:
        md_sections.append("\n## Khảo sát Ablation\n")
        for axis, axis_rows in ablation_reports.items():
            axis_map = {str(r["variant"]): r for r in axis_rows}
            abl_flat = _flatten_metrics_rows(axis_map, ks=ks, mrr_k=mrr_k)
            md_sections.append(f"\n### Trục ablation: `{axis}`\n")
            md_sections.append(_format_markdown_table(abl_flat, columns))
    md_path.write_text("\n".join(md_sections), encoding="utf-8")

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }


def run_evaluation(
    config: Mapping[str, Any],
    *,
    split: str,
    requested_systems: set[str],
    requested_ablations: Sequence[str],
    mock_mode: bool = False,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Hàm điều phối đánh giá truy hồi & ablation (tách riêng để kiểm thử với W&B logger giả - T076)."""
    exp_cfg = config.get("experiment", {})
    eval_cfg = config.get("eval", {})
    ks = tuple(int(k) for k in eval_cfg.get("ks", [1, 5, 10, 20]))
    mrr_k = int(eval_cfg.get("mrr_k", 10))
    top_k_retrieve = int(eval_cfg.get("top_k_retrieve", 50))

    chunks, corpus_map, samples = _load_eval_data(config, split=split, mock_mode=mock_mode)
    corpus_ids = set(corpus_map.keys())
    git_commit = _get_git_commit()

    if wandb_run is not None and getattr(wandb_run, "config", None) is not None:
        wandb_run.config.update(
            {
                "eval_split": split,
                "eval_systems": sorted(requested_systems),
                "eval_ablation_axes": list(requested_ablations),
                "git_commit": git_commit,
                "mock_mode": mock_mode,
            },
            allow_val_change=True,
        )

    retrievers, skipped = _build_retrievers(
        config, chunks, corpus_map, requested_systems, mock_mode=mock_mode
    )

    system_reports: dict[str, dict[str, Any]] = {}
    for sys_name in ALL_SYSTEMS:
        if sys_name not in retrievers:
            continue
        report = evaluate_single_retriever(
            retrievers[sys_name],
            samples,
            ks=ks,
            mrr_k=mrr_k,
            top_k_retrieve=top_k_retrieve,
            corpus_ids=corpus_ids,
        )
        system_reports[sys_name] = report
        if wandb_run is not None:
            flat_log = {
                f"{sys_name}/{dom}/{metric}": val
                for dom, m_dict in report["metrics"].items()
                for metric, val in m_dict.items()
            }
            flat_log[f"{sys_name}/avg_latency_ms"] = report["avg_latency_ms"]
            wandb_run.log(flat_log)

    ablation_reports: dict[str, list[dict[str, Any]]] = {}
    if requested_ablations:
        ablation_reports = run_ablations(
            config,
            chunks,
            corpus_map,
            samples,
            requested_ablations,
            ks=ks,
            mrr_k=mrr_k,
            top_k_retrieve=top_k_retrieve,
            mock_mode=mock_mode,
            wandb_run=wandb_run,
        )

    metadata = {
        "split": split,
        "mock_mode": mock_mode,
        "git_commit": git_commit,
        "wandb_run_id": getattr(wandb_run, "id", None) if wandb_run is not None else None,
        "config_effective": {
            "seed": int(exp_cfg.get("seed", 42)),
            "ks": list(ks),
            "mrr_k": mrr_k,
            "top_k_retrieve": top_k_retrieve,
            "systems": sorted(requested_systems),
            "ablation_axes": list(requested_ablations),
        },
    }

    out_base = Path(exp_cfg.get("output_dir", "outputs/retrieval"))
    output_dir = out_base / ("mock" if mock_mode else split)
    saved_paths = save_evaluation_outputs(
        output_dir,
        system_reports=system_reports,
        skipped=skipped,
        ablation_reports=ablation_reports,
        ks=ks,
        mrr_k=mrr_k,
        metadata=metadata,
    )

    return {
        "mode": "mock" if mock_mode else split,
        "split": split,
        "wandb_run_id": metadata["wandb_run_id"],
        "git_commit": git_commit,
        "evaluated_systems": list(system_reports.keys()),
        "skipped_systems": skipped,
        "ablation_axes": list(ablation_reports.keys()),
        "saved_paths": saved_paths,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config, overrides=args.override)

    exp_cfg = config.get("experiment", {})
    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    requested_systems = set(ALL_SYSTEMS) if "all" in args.systems else set(args.systems)
    requested_ablations = (
        list(ALL_ABLATIONS) if "all" in args.ablation else list(dict.fromkeys(args.ablation))
    )
    resolved_split = resolve_eval_split(args.split, requested_ablations)

    wandb_run = None if args.mock else init_wandb(config)
    try:
        summary = run_evaluation(
            config,
            split=resolved_split,
            requested_systems=requested_systems,
            requested_ablations=requested_ablations,
            mock_mode=args.mock,
            wandb_run=wandb_run,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
