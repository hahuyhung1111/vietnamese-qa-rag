"""Đánh giá RAG toàn diện: Extractive RAG, Qwen zero-shot và Qwen + QLoRA trên cùng bộ truy hồi (T051).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    # Thử toàn bộ luồng trên máy không có GPU: kho, câu hỏi, retriever và reader đều là bản giả lập
    python scripts/eval_rag.py --mock

    # Chạy thật (Kaggle, GPU): cần kho và tập test của US1, retriever của US1, ExtractiveReader của US2, adapter QLoRA
    python scripts/eval_rag.py
    python scripts/eval_rag.py --systems zero_shot qlora --k 5 --limit 300      # chạy thử ít câu

Thời gian GPU (T4, đo ở notebook 02 với k=3): zero-shot khoảng 6 giây/câu, QLoRA khoảng 2,6 giây/câu. Chạy đủ 4 mức k
trên toàn tập test vượt một phiên Kaggle, nên tách hai lần:

    python scripts/eval_rag.py --k 5                    # bảng chính + 100 mẫu chấm tay, toàn tập test
    # khảo sát k trên 300 câu mỗi miền, không chốt mẫu chấm tay:
    python scripts/eval_rag.py --k 1 3 5 10 --limit 300 --no-nli --override eval.output_dir=outputs/eval_rag_ksweep audit_sample_size=0

Luồng:

1. Nạp kho và tập đánh giá (`eval.eval_paths`), kiểm tra hợp đồng `EvaluationSample` và không trùng câu với dữ liệu
   huấn luyện QLoRA.
2. Truy hồi **một lần** mỗi câu ở k lớn nhất; ngữ cảnh ở mỗi mức k là k đoạn đầu. Mọi hệ thống nhận đúng cùng ngữ
   cảnh, nên chênh lệch giữa các hệ thống chỉ do bộ trả lời.
   Bộ truy hồi dựng theo `configs/retrieval.yaml` của US1 (`build_retriever`); chỉ mục BM25/FAISS được lưu và dùng lại
   ở các lần chạy sau (khảo sát k, chạy extractive sau T038) nên mọi lần chạy truy hồi trên cùng một chỉ mục.
3. Mỗi hệ thống nạp một lần, chạy hết các mức k, rồi giải phóng GPU trước khi nạp hệ thống sau.
   `latency_sec` = thời gian truy hồi + thời gian trả lời của câu đó.
4. Chấm bằng `src/evaluation/hallucination_metrics.py` theo từng k; độ trung thực NLI và 100 mẫu chấm tay chỉ ở k chính
   (`retrieval_k`). Thêm tỉ lệ có đoạn đúng trong ngữ cảnh (`gold_in_context`) để tách lỗi truy hồi khỏi lỗi trả lời.
5. Ghi `predictions_<system>_k<k>.jsonl`, `summary.json`, `summary_table.csv` vào `eval.output_dir`, tệp chấm tay vào
   `audit.output_jsonl/csv`, tập qid chấm tay vào `audit.qids_path` (chỉ ghi lần đầu; các lần sau đọc lại để cố định).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import hallucination_metrics as hm  # noqa: E402
from src.evaluation.retrieval_metrics import recall_at_k  # noqa: E402
from src.retrieval.base import validate_retrieval_candidates  # noqa: E402
from src.runtime import (  # noqa: E402
    init_wandb,
    load_config,
    load_jsonl,
    save_jsonl,
    set_seed,
    validate_corpus_chunk,
    validate_evaluation_sample,
    validate_grounded_answer,
)

SYSTEMS = ("extractive", "zero_shot", "qlora")
RETRIEVER_MODES = ("bm25", "dense", "hybrid", "rerank")
FIXTURES = ROOT / "tests" / "fixtures"


# ---------------------------------------------------------------- dữ liệu
def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    corpus: dict[str, dict[str, Any]] = {}
    for record in load_jsonl(path):
        chunk = validate_corpus_chunk(record)
        if chunk["id"] in corpus:
            raise ValueError(f"Kho tài liệu có chunk_id trùng: {chunk['id']!r}")
        corpus[chunk["id"]] = chunk
    return corpus


def load_eval_samples(paths: Mapping[str, str | Path], corpus: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Đọc các tập đánh giá theo miền, kiểm tra hợp đồng và mọi `positive_ids` có trong kho."""
    valid_ids = frozenset(corpus)
    samples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for domain, path in paths.items():
        for record in load_jsonl(_resolve(path)):
            sample = validate_evaluation_sample(record, valid_chunk_ids=valid_ids)
            if sample["domain"] != domain:
                raise ValueError(f"{sample['qid']}: nằm trong tệp miền {domain} nhưng domain={sample['domain']}")
            if sample["qid"] in seen:
                raise ValueError(f"qid trùng giữa các tập đánh giá: {sample['qid']}")
            seen.add(sample["qid"])
            samples.append(sample)
    return samples


def limit_per_domain(samples: list[dict[str, Any]], n: int | None, seed: int) -> list[dict[str, Any]]:
    """Giữ tối đa `n` câu mỗi miền, chọn có seed, giữ thứ tự gốc. `n=None`: giữ nguyên."""
    if n is None:
        return samples
    keep: set[str] = set()
    for domain in dict.fromkeys(s["domain"] for s in samples):
        qids = sorted(s["qid"] for s in samples if s["domain"] == domain)
        keep.update(random.Random(f"{seed}|{domain}").sample(qids, min(n, len(qids))))
    return [s for s in samples if s["qid"] in keep]


def check_no_training_overlap(samples: Sequence[Mapping[str, Any]], train_path: str | Path) -> None:
    """Báo lỗi nếu câu đánh giá nào có trong dữ liệu huấn luyện QLoRA (bỏ qua nếu chưa có tệp)."""
    path = Path(train_path)
    if not path.is_file():
        return
    train_qids = {r["qid"] for r in load_jsonl(path)}
    overlap = sorted(train_qids & {s["qid"] for s in samples})
    if overlap:
        raise ValueError(f"{len(overlap)} câu đánh giá có trong dữ liệu huấn luyện QLoRA, ví dụ {overlap[:5]}")


# ---------------------------------------------------------------- chạy truy hồi và trả lời
def _answer(reader: Any, question: str, contexts: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """Câu trả lời và văn bản thô (bộ trả lời không có `answer_with_raw` thì văn bản thô = câu trả lời)."""
    if hasattr(reader, "answer_with_raw"):
        return reader.answer_with_raw(question, contexts)
    result = reader.answer(question, contexts)
    return result, str(result.get("answer", ""))


def release_reader(reader: Any) -> None:
    """Giải phóng bộ nhớ GPU của bộ trả lời trước khi nạp hệ thống sau."""
    del reader
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_evaluation(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    *,
    systems: Sequence[str],
    k_values: Sequence[int],
    reader_factory: Callable[[str], Any],
    release: Callable[[Any], None] = release_reader,
    clock: Callable[[], float] = time.perf_counter,
) -> list[dict[str, Any]]:
    """Chạy mọi hệ thống ở mọi mức k; trả về một dòng cho mỗi (hệ thống, k, câu hỏi)."""
    bad = [s for s in systems if s not in SYSTEMS]
    if bad or not systems:
        raise ValueError(f"systems phải là tập con khác rỗng của {SYSTEMS}, nhận {list(systems)}")
    if not k_values or any(int(k) < 1 for k in k_values):
        raise ValueError(f"k_values phải khác rỗng và mọi k >= 1, nhận {list(k_values)}")
    ks = sorted({int(k) for k in k_values})
    k_max = ks[-1]

    retrieved: dict[str, tuple[list[str], float]] = {}
    for s in samples:
        start = clock()
        candidates = validate_retrieval_candidates(s["question"], retriever.retrieve(s["question"], k_max), k=k_max)
        retrieved[s["qid"]] = ([cid for cid, _ in candidates], clock() - start)

    rows: list[dict[str, Any]] = []
    for system in systems:
        reader = reader_factory(system)
        for k in ks:
            for s in samples:
                ids, retrieval_sec = retrieved[s["qid"]]
                contexts = [corpus[cid] for cid in ids[:k]]  # dùng chung đoạn của kho, không chép (đỡ RAM)
                start = clock()
                result, raw = _answer(reader, s["question"], contexts)
                answer_sec = clock() - start
                out = validate_grounded_answer(result, contexts)
                rows.append({
                    "qid": s["qid"], "domain": s["domain"], "is_impossible": s["is_impossible"],
                    "question": s["question"], "answers": list(s["answers"]), "positive_ids": list(s["positive_ids"]),
                    "system": system, "k": k, "contexts": contexts, "context_ids": [c["id"] for c in contexts],
                    "predicted_answer": out["answer"], "cited_ids": out["cited_ids"], "raw_output": raw,
                    "retrieval_sec": retrieval_sec, "answer_sec": answer_sec, "latency_sec": retrieval_sec + answer_sec,
                })
        release(reader)
    return rows


# ---------------------------------------------------------------- tổng hợp
def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def latency_stats(latencies: Sequence[float], target_sec: float) -> dict[str, float]:
    return {
        "mean_sec": mean(latencies), "p50_sec": _percentile(latencies, 0.5), "p95_sec": _percentile(latencies, 0.95),
        "max_sec": max(latencies), "under_target_rate": mean(float(x < target_sec) for x in latencies),
        "meets_target": float(mean(latencies) < target_sec),
    }


def summarize(
    rows: Sequence[Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int],
    main_k: int,
    latency_target_sec: float,
    nli_scorer: Any | None = None,
    audit_sample_size: int = 0,
    double_annotated_size: int = 30,
    seed: int = 42,
    strata: Mapping[str, int] | None = None,
    fixed_qids: Sequence[str] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[str]]:
    """Chỉ số phẳng `k<k>/<system>/<scope>/<chỉ số>`, mẫu chấm tay (ở k chính) và các cảnh báo."""
    ks = sorted({int(k) for k in k_values})
    if main_k not in ks:
        raise ValueError(f"main_k={main_k} phải nằm trong k_values={ks}")
    qids = {s["qid"] for s in samples}
    summary: dict[str, float] = {}
    audit: list[dict[str, Any]] = []
    warnings: list[str] = []

    for k in ks:
        records = [dict(r) for r in rows if r["k"] == k]
        scorer = nli_scorer if k == main_k else None
        metrics: dict[str, float]
        if k == main_k and audit_sample_size:
            try:
                metrics, audit = hm.evaluate_rag_and_hallucination(
                    records, scorer, audit_sample_size=audit_sample_size, double_annotated_size=double_annotated_size,
                    seed=seed, strata=strata, fixed_qids=fixed_qids)
            except ValueError as err:
                warnings.append(f"Không chọn được {audit_sample_size} mẫu chấm tay ở k={k}: {err}")
                metrics, _ = hm.evaluate_rag_and_hallucination(records, scorer, audit_sample_size=0)
        else:
            metrics, _ = hm.evaluate_rag_and_hallucination(records, scorer, audit_sample_size=0)
        summary.update({f"k{k}/{key}": value for key, value in metrics.items()})

        for system in dict.fromkeys(r["system"] for r in records):
            lat = [r["latency_sec"] for r in records if r["system"] == system]
            summary.update({f"k{k}/{system}/latency/{name}": v
                            for name, v in latency_stats(lat, latency_target_sec).items()})

        # Ngữ cảnh giống nhau giữa các hệ thống: lấy theo hệ thống đầu tiên.
        first = records[0]["system"]
        by_qid = {r["qid"]: r for r in records if r["system"] == first}
        if set(by_qid) != qids:
            raise ValueError(f"k={k}: tập câu trong kết quả khác tập đánh giá")
        for domain in dict.fromkeys(r["domain"] for r in by_qid.values()):
            answerable = [r for r in by_qid.values()
                          if r["domain"] == domain and not r["is_impossible"] and r["positive_ids"]]
            if answerable:
                summary[f"k{k}/retrieval/{domain}/gold_in_context"] = mean(
                    float(bool(set(r["context_ids"]) & set(r["positive_ids"]))) for r in answerable)
                summary[f"k{k}/retrieval/{domain}/recall"] = mean(
                    recall_at_k(r["context_ids"], set(r["positive_ids"]), k) for r in answerable)
    return summary, audit, warnings


# ---------------------------------------------------------------- ghi kết quả
def write_outputs(
    out_dir: str | Path,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, float],
    audit: Sequence[Mapping[str, Any]],
    warnings: Sequence[str],
    *,
    audit_jsonl: str | Path,
    audit_csv: str | Path,
    audit_qids_path: str | Path,
    extra: Mapping[str, Any] | None = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for system in dict.fromkeys(r["system"] for r in rows):
        for k in sorted({r["k"] for r in rows if r["system"] == system}):
            save_jsonl(out / f"predictions_{system}_k{k}.jsonl",
                       [{key: v for key, v in r.items() if key != "contexts"}
                        for r in rows if r["system"] == system and r["k"] == k])

    payload = {**(extra or {}), "metrics": dict(summary), "warnings": list(warnings)}
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    table: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, value in summary.items():
        k, system, scope, metric = key.split("/", 3)
        table.setdefault((k.removeprefix("k"), system, scope), {})[metric] = value
    metrics = sorted({m for row in table.values() for m in row})
    with (out / "summary_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "system", "scope", *metrics])
        for (k, system, scope), row in sorted(table.items(), key=lambda kv: (int(kv[0][0]), kv[0][1], kv[0][2])):
            writer.writerow([k, system, scope, *[_fmt(m, row.get(m)) for m in metrics]])

    if audit:
        hm.write_audit_files(audit, audit_jsonl, audit_csv)
        if not Path(audit_qids_path).exists():  # lần đầu chốt tập chấm tay; các lần sau đọc lại tệp này
            hm.write_audit_qids(audit_qids_path, hm.audit_qids(audit))


def _fmt(metric: str, value: float | None) -> str:
    """Số đếm (`n`, `n_has_answer`, ...) in số nguyên, tỉ lệ và giây in 4 chữ số thập phân."""
    if value is None:
        return ""
    return str(int(value)) if metric == "n" or metric.startswith("n_") else f"{value:.4f}"


# ---------------------------------------------------------------- thành phần thật
def _build_bm25(corpus: Mapping[str, Mapping[str, Any]], cfg: Mapping[str, Any], log: Callable[[str], None]) -> Any:
    """BM25 theo khối `bm25`; nạp lại chỉ mục `index_path` nếu cùng tập đoạn và cùng tham số, nếu không thì dựng lại."""
    from src.retrieval.bm25 import BM25Retriever

    b = cfg["bm25"]
    params = (float(b["k1"]), float(b["b"]), b["tokenizer"], bool(b.get("include_title", True)))
    path = _resolve(b["index_path"]) if b.get("index_path") else None
    if path is not None and path.is_file():
        cached = BM25Retriever.load(path)
        if set(cached.doc_ids) == set(corpus) and (cached.k1, cached.b, cached.tokenizer_mode, cached.include_title) == params:
            log(f"[eval_rag] nạp chỉ mục BM25 {path}")
            return cached
        log(f"[eval_rag] chỉ mục BM25 {path} không khớp kho hoặc tham số hiện tại, lập chỉ mục lại")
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
        return query_encode, lambda: encoder(layout["passage_dir"]), p, model_time
    raise ValueError(f"dense.mode phải là 'zero_shot' hoặc 'dpr', nhận {d['mode']!r}")


def _build_dense(corpus: Mapping[str, Mapping[str, Any]], cfg: Mapping[str, Any], log: Callable[[str], None]) -> Any:
    """Dense (bge-m3 zero-shot hoặc DPR); nạp chỉ mục FAISS nếu cùng tập đoạn, nếu không thì mã hóa kho rồi lưu."""
    from src.retrieval.dense import DenseRetriever

    query_encode, passage_encoder, paths, model_time = _dense_encoders(cfg)
    index_path, ids_path = _resolve(paths["index_path"]), _resolve(paths["ids_path"])
    if index_path.is_file() and ids_path.is_file():
        if index_path.stat().st_mtime < model_time:
            log(f"[eval_rag] chỉ mục dense {index_path} cũ hơn checkpoint DPR, mã hóa lại")
        elif set(json.loads(ids_path.read_text(encoding="utf-8"))) != set(corpus):
            log(f"[eval_rag] chỉ mục dense {index_path} không khớp kho hiện tại, mã hóa lại")
        else:
            log(f"[eval_rag] nạp chỉ mục dense {index_path}")
            return DenseRetriever.load_index(index_path, ids_path, query_encode_fn=query_encode)
    retriever = DenseRetriever.from_chunks(
        list(corpus.values()), query_encode_fn=query_encode, passage_encode_fn=passage_encoder(),
        include_title=bool(cfg["dense"].get("include_title", True)))
    try:
        retriever.save_index(index_path, ids_path)
    except ImportError:
        log("[eval_rag] không có faiss, bỏ qua lưu chỉ mục dense")
    return retriever


def build_retriever(
    mode: str,
    corpus: Mapping[str, Mapping[str, Any]],
    retrieval_cfg: Mapping[str, Any],
    *,
    log: Callable[[str], None] = print,
) -> Any:
    """Bộ truy hồi của US1 theo `configs/retrieval.yaml`, dựng trên kho `{chunk_id: CorpusChunk}`.

    - `bm25`: Okapi BM25 (khối `bm25`).
    - `dense`: bge-m3 zero-shot hoặc DPR đã huấn luyện tùy `dense.mode`.
    - `hybrid`: Weighted RRF của BM25 và Dense (khối `hybrid`).
    - `rerank`: Cross-Encoder bge-reranker-v2-m3 chấm lại ứng viên của Hybrid (khối `reranker`).

    Chỉ mục BM25/FAISS lưu ở đường dẫn trong config và được dùng lại ở lần chạy sau (chạy chính, khảo sát k, chạy
    extractive sau T038) khi tập đoạn khớp kho hiện tại, nên mọi lần chạy truy hồi trên cùng một chỉ mục.
    """
    if mode not in RETRIEVER_MODES:
        raise ValueError(f"Bộ truy hồi phải thuộc {RETRIEVER_MODES}, nhận {mode!r}")
    if mode == "bm25":
        return _build_bm25(corpus, retrieval_cfg, log)
    if mode == "dense":
        return _build_dense(corpus, retrieval_cfg, log)

    from src.retrieval.hybrid import HybridRRFRetriever

    h = retrieval_cfg["hybrid"]
    hybrid = HybridRRFRetriever(
        _build_bm25(corpus, retrieval_cfg, log), _build_dense(corpus, retrieval_cfg, log),
        k_rrf=int(h["k_rrf"]), w_bm25=float(h["w_bm25"]), w_dense=float(h["w_dense"]),
        candidate_pool_k=int(h["candidate_pool_k"]))
    if mode == "hybrid":
        return hybrid

    from src.retrieval.reranker import CrossEncoderReranker

    r = retrieval_cfg["reranker"]
    return CrossEncoderReranker(
        hybrid, corpus, model_name=r["model_name"], candidate_pool_k=int(r["candidate_pool_k"]),
        max_len=int(r["max_len"]), batch_size=int(r["batch_size"]), fp16=bool(r["fp16"]))


def make_reader_factory(config: Mapping[str, Any]) -> Callable[[str], Any]:
    def factory(system: str) -> Any:
        if system in ("zero_shot", "qlora"):
            from src.generation.generator import RAGGenerator

            return RAGGenerator(config, use_lora_adapter=system == "qlora")
        from src.qa.reader import ExtractiveReader  # US2 (T036)

        return ExtractiveReader()

    return factory


def _mock_components() -> tuple[dict, list, Any, Callable[[str], Any]]:
    from tests.mocks import MockExtractiveReader, MockGenerativeReader, MockRetriever, load_mock_corpus

    corpus = load_mock_corpus()
    samples = load_eval_samples({"wiki": FIXTURES / "mock_wiki_eval.jsonl", "law": FIXTURES / "mock_law_eval.jsonl"},
                                corpus)
    readers = {"zero_shot": MockGenerativeReader, "qlora": MockGenerativeReader, "extractive": MockExtractiveReader}
    return corpus, samples, MockRetriever(corpus), lambda system: readers[system]()


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/generation_qlora.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--mock", action="store_true", help="Dùng kho, câu hỏi, retriever và reader giả lập")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, help="Mặc định eval.systems")
    parser.add_argument("--k", nargs="+", type=int, help="Các mức k, mặc định eval.k_values")
    parser.add_argument("--limit", type=int, help="Số câu tối đa mỗi miền (chọn có seed)")
    parser.add_argument("--retriever", choices=RETRIEVER_MODES, help="Mặc định eval.retriever_mode")
    parser.add_argument("--no-nli", action="store_true", help="Bỏ qua độ trung thực NLI")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(_resolve(args.config), args.override)
    ev, audit_cfg = config["eval"], config["audit"]
    seed = int(config["experiment"]["seed"])
    set_seed(seed)
    out_dir = _resolve(ev["output_dir"])
    systems = args.systems or list(ev["systems"])
    k_values = sorted(set(args.k or ev["k_values"]))
    mode = args.retriever or ev["retriever_mode"]
    warnings: list[str] = []

    main_k = int(config["retrieval_k"])
    if main_k not in k_values:
        warnings.append(f"retrieval_k={main_k} không nằm trong k={k_values}; dùng k chính = {k_values[-1]}")
        main_k = k_values[-1]

    if args.mock:
        corpus, samples, retriever, reader_factory = _mock_components()
        nli_scorer = None
        audit_paths = {"audit_jsonl": out_dir / "hallucination_audit.jsonl",
                       "audit_csv": out_dir / "hallucination_audit.csv", "audit_qids_path": out_dir / "audit_qids.txt"}
    else:
        corpus = load_corpus(_resolve(ev["corpus_path"]))
        samples = load_eval_samples(ev["eval_paths"], corpus)
        check_no_training_overlap(samples, _resolve(config["qlora_data"]["train_path"]))
        retriever = build_retriever(mode, corpus, load_config(_resolve(ev["retrieval_config"])))
        reader_factory = make_reader_factory(config)
        nli_scorer = hm.NLIScorer(config["nli_model"]) if ev.get("use_nli") and not args.no_nli else None
        audit_paths = {"audit_jsonl": _resolve(audit_cfg["output_jsonl"]), "audit_csv": _resolve(audit_cfg["output_csv"]),
                       "audit_qids_path": _resolve(audit_cfg["qids_path"])}

    samples = limit_per_domain(samples, args.limit if args.limit is not None else ev.get("max_questions_per_domain"),
                               seed)
    print(f"[eval_rag] {len(samples)} câu, hệ thống {systems}, k = {k_values} (k chính {main_k}), truy hồi '{mode}'"
          f"{' (giả lập)' if args.mock else ''}")

    rows = run_evaluation(samples, corpus, retriever, systems=systems, k_values=k_values, reader_factory=reader_factory)
    summary, audit, more = summarize(
        rows, samples, k_values=k_values, main_k=main_k, latency_target_sec=float(ev["latency_target_sec"]),
        nli_scorer=nli_scorer, audit_sample_size=int(config["audit_sample_size"]),
        double_annotated_size=int(audit_cfg["double_annotated"]), seed=seed, strata=audit_cfg["strata"],
        fixed_qids=hm.read_audit_qids(audit_paths["audit_qids_path"]))
    warnings += more
    write_outputs(out_dir, rows, summary, audit, warnings, **audit_paths,
                  extra={"mock": bool(args.mock), "retriever_mode": mode, "systems": systems, "k_values": k_values,
                         "main_k": main_k, "n_questions": len(samples), "qa_metrics_source": hm.QA_METRICS_SOURCE})

    if not args.mock:
        run = init_wandb(config, run_name=f"rag-eval-{mode}-k{main_k}", tags=["eval-rag", mode, *systems])
        if run is not None:
            run.summary.update(summary)
            run.finish()

    for system in systems:
        key = f"k{main_k}/{system}/overall"
        print(f"  {system:<10} chứa đáp án {summary.get(key + '/answer_containment', float('nan')):.3f} | "
              f"trả lời bừa {summary.get(key + '/false_answer_rate', float('nan')):.3f} | "
              f"latency {summary[f'k{main_k}/{system}/latency/mean_sec']:.2f} s")
    for w in warnings:
        print("[cảnh báo]", w)
    print(f"[eval_rag] kết quả ở {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
