"""Đánh giá RAG toàn diện: Extractive RAG, Qwen zero-shot và Qwen + QLoRA trên cùng bộ truy hồi (T051).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    # Thử toàn bộ luồng trên máy không có GPU: kho, câu hỏi, retriever và reader đều là bản giả lập
    python scripts/eval_rag.py --mock

    # Chạy thật (Kaggle, GPU): cần kho và tập test của US1, retriever của US1, ExtractiveReader của US2, adapter QLoRA
    python scripts/eval_rag.py
    python scripts/eval_rag.py --systems zero_shot qlora --k 5 --limit 300      # chạy thử ít câu

Thời gian GPU (T4, đo ở k=5): zero-shot 12,4 giây/câu, QLoRA 6,4 giây/câu. Một phiên Kaggle tối đa 12 giờ nên tách
nhiều lần chạy, mỗi lần một phiên (notebooks/04_eval_rag.ipynb):

    # bảng chính + 100 mẫu chấm tay: 500 câu mỗi miền, khoảng 5-6 giờ
    python scripts/eval_rag.py --systems zero_shot qlora --k 5 --limit 500
    # khảo sát k trên 300 câu mỗi miền, không chốt mẫu chấm tay, mỗi hệ thống một phiên; lấy lại các câu k=5 ở bảng chính
    python scripts/eval_rag.py --systems qlora --k 1 3 5 10 --limit 300 --no-nli --reuse-predictions outputs/eval_rag --override eval.output_dir=outputs/eval_rag_ksweep_qlora audit_sample_size=0

    # Chạy tiếp một lần chạy hỏng giữa chừng: các câu đã có trong partial_*.jsonl không phải chạy lại
    python scripts/eval_rag.py <các tham số cũ> --reuse-predictions <thư mục kết quả của lần hỏng>

    # Tính lại chỉ số từ predictions đã lưu (sau khi sửa cách chấm), không chạy lại mô hình, không cần GPU
    python scripts/eval_rag.py --resummarize outputs/eval_rag

Luồng:

1. Nạp kho và tập đánh giá (`eval.eval_paths`), kiểm tra hợp đồng `EvaluationSample` và không trùng câu với dữ liệu
   huấn luyện QLoRA.
2. Truy hồi **một lần** mỗi câu ở k lớn nhất; ngữ cảnh ở mỗi mức k là k đoạn đầu. Mọi hệ thống nhận đúng cùng ngữ
   cảnh, nên chênh lệch giữa các hệ thống chỉ do bộ trả lời.
   Bộ truy hồi dựng theo `configs/retrieval.yaml` của US1 (`src/demo/retrievers.py`, dùng chung với demo); chỉ mục
   BM25/FAISS được lưu và dùng lại ở các lần chạy sau (khảo sát k, chạy extractive sau T038) nên mọi lần chạy truy
   hồi trên cùng một chỉ mục.
   Truy hồi xong thì mô hình truy hồi được giải phóng khỏi GPU trước khi nạp bộ trả lời.
3. Mỗi hệ thống nạp một lần, chạy hết các mức k (k lớn nhất trước), rồi giải phóng GPU trước khi nạp hệ thống sau. Từng
   câu được ghi ngay vào `partial_<system>_k<k>.jsonl`; chạy xong thì thay bằng tệp predictions đầy đủ ở bước 5.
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
import os
import random
import sys
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demo.retrievers import RETRIEVER_MODES, build_retriever  # noqa: E402,F401  (dùng chung với demo)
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


def _question_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def check_no_training_overlap(samples: Sequence[Mapping[str, Any]], train_path: str | Path) -> int | None:
    """Báo lỗi nếu câu đánh giá nào có trong dữ liệu huấn luyện QLoRA; trả về số câu huấn luyện đã so.

    So theo nội dung câu hỏi (NFC, bỏ hoa thường và khoảng trắng thừa), không theo `qid`: các tệp train và
    validation của ViQuAD đánh mã câu cùng kiểu nên trùng mã không có nghĩa là trùng câu. Không có tệp: trả về
    `None` (bỏ qua).
    """
    path = Path(train_path)
    if not path.is_file():
        return None
    train_questions = {_question_key(r["question"]) for r in load_jsonl(path)}
    overlap = sorted(s["qid"] for s in samples if _question_key(s["question"]) in train_questions)
    if overlap:
        raise ValueError(f"{len(overlap)} câu đánh giá có trong dữ liệu huấn luyện QLoRA ({path}), ví dụ {overlap[:5]}")
    return len(train_questions)


# ---------------------------------------------------------------- chạy truy hồi và trả lời
def _answer(reader: Any, question: str, contexts: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """Câu trả lời và văn bản thô (bộ trả lời không có `answer_with_raw` thì văn bản thô = câu trả lời)."""
    if hasattr(reader, "answer_with_raw"):
        return reader.answer_with_raw(question, contexts)
    result = reader.answer(question, contexts)
    return result, str(result.get("answer", ""))


def free_gpu_memory() -> None:
    """Thu hồi bộ nhớ GPU của các mô hình không còn ai tham chiếu (nơi gọi phải tự bỏ tham chiếu trước)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def retrieve_all(
    samples: Sequence[Mapping[str, Any]], retriever: Any, k_max: int, clock: Callable[[], float] = time.perf_counter
) -> dict[str, tuple[list[str], float]]:
    """Truy hồi một lần mỗi câu ở `k_max`: `qid -> (chunk_id theo thứ hạng, giây truy hồi)`."""
    retrieved: dict[str, tuple[list[str], float]] = {}
    for s in samples:
        start = clock()
        candidates = validate_retrieval_candidates(s["question"], retriever.retrieve(s["question"], k_max), k=k_max)
        retrieved[s["qid"]] = ([cid for cid, _ in candidates], clock() - start)
    return retrieved


def load_reusable_rows(dirs: Sequence[str | Path]) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Kết quả đã có trong các thư mục `eval.output_dir` cũ: `(hệ thống, k, qid) -> dòng predictions`.

    Đọc cả `predictions_*.jsonl` (lần chạy xong) và `partial_*.jsonl` (lần chạy hỏng giữa chừng); thư mục đứng trước
    được ưu tiên. Dòng cuối ghi dở của tệp `partial_` được bỏ qua.
    """
    reusable: dict[tuple[str, int, str], dict[str, Any]] = {}
    for d in map(Path, dirs):
        if not d.is_dir():
            raise FileNotFoundError(f"Không có thư mục kết quả cũ: {d}")
        files = [*sorted(d.glob("predictions_*.jsonl")), *sorted(d.glob("partial_*.jsonl"))]
        if not files:
            raise FileNotFoundError(f"Không có predictions_*.jsonl hay partial_*.jsonl trong {d}")
        for path in files:
            lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
            for i, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if path.name.startswith("partial_") and i == len(lines) - 1:
                        break
                    raise
                reusable.setdefault((row["system"], int(row["k"]), row["qid"]), row)
    return reusable


def find_reusable(
    reuse: Mapping[tuple[str, int, str], Mapping[str, Any]] | None,
    system: str,
    k: int,
    sample: Mapping[str, Any],
    retrieved: Mapping[str, tuple[list[str], float]],
) -> Mapping[str, Any] | None:
    """Dòng kết quả cũ của câu này nếu cùng câu hỏi và cùng ngữ cảnh đúng thứ tự, nếu không thì `None`."""
    old = (reuse or {}).get((system, k, sample["qid"]))
    if old is None or old["question"] != sample["question"]:
        return None
    return old if old["context_ids"] == retrieved[sample["qid"]][0][:k] else None


def _build_row(
    s: Mapping[str, Any], system: str, k: int, contexts: list[Mapping[str, Any]], result: Mapping[str, Any], raw: str,
    retrieval_sec: float, answer_sec: float,
) -> dict[str, Any]:
    out = validate_grounded_answer(result, contexts)
    return {
        "qid": s["qid"], "domain": s["domain"], "is_impossible": s["is_impossible"],
        "question": s["question"], "answers": list(s["answers"]), "positive_ids": list(s["positive_ids"]),
        "system": system, "k": k, "contexts": contexts, "context_ids": [c["id"] for c in contexts],
        "predicted_answer": out["answer"], "cited_ids": out["cited_ids"], "raw_output": raw,
        "retrieval_sec": retrieval_sec, "answer_sec": answer_sec, "latency_sec": retrieval_sec + answer_sec,
    }


def _prediction_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """Dòng ghi ra tệp: bỏ văn bản đoạn (dựng lại được từ `context_ids`)."""
    return {key: v for key, v in row.items() if key != "contexts"}


def _jsonl_line(row: Mapping[str, Any]) -> str:
    return json.dumps(_prediction_record(row), ensure_ascii=False) + "\n"


def run_evaluation(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    *,
    systems: Sequence[str],
    k_values: Sequence[int],
    reader_factory: Callable[[str], Any],
    release: Callable[[Any], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    retrieved: Mapping[str, tuple[list[str], float]] | None = None,
    reuse: Mapping[tuple[str, int, str], Mapping[str, Any]] | None = None,
    save_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Chạy mọi hệ thống ở mọi mức k; trả về một dòng cho mỗi (hệ thống, k, câu hỏi).

    Args:
        retrieved: kết quả `retrieve_all` có sẵn (khi đó `retriever` là `None`), để nơi gọi giải phóng mô hình truy hồi
            khỏi GPU trước khi nạp bộ trả lời.
        reuse: kết quả cũ từ `load_reusable_rows`. Một dòng chỉ được dùng lại khi cùng câu hỏi và cùng các đoạn ngữ
            cảnh theo đúng thứ tự; câu còn lại chạy mới.
        save_dir: nếu có, ghi từng câu ngay khi trả lời xong vào `partial_<hệ thống>_k<k>.jsonl`, để lần chạy hỏng
            giữa chừng không mất các câu đã xong.

    k lớn nhất chạy trước: prompt dài nhất tốn VRAM nhất, nên nếu thiếu VRAM thì biết ngay từ đầu.
    """
    bad = [s for s in systems if s not in SYSTEMS]
    if bad or not systems:
        raise ValueError(f"systems phải là tập con khác rỗng của {SYSTEMS}, nhận {list(systems)}")
    if not k_values or any(int(k) < 1 for k in k_values):
        raise ValueError(f"k_values phải khác rỗng và mọi k >= 1, nhận {list(k_values)}")
    ks = sorted({int(k) for k in k_values})
    k_max = ks[-1]

    if retrieved is None:
        retrieved = retrieve_all(samples, retriever, k_max, clock)

    rows: list[dict[str, Any]] = []
    for system in systems:
        reader = None  # nạp khi gặp câu đầu tiên phải trả lời mới
        for k in reversed(ks):
            started = time.perf_counter()
            contexts = {s["qid"]: [corpus[cid] for cid in retrieved[s["qid"]][0][:k]]  # dùng chung đoạn của kho
                        for s in samples}
            done: dict[str, dict[str, Any]] = {}
            for s in samples:
                old = find_reusable(reuse, system, k, s, retrieved)
                if old is not None:
                    done[s["qid"]] = _build_row(
                        s, system, k, contexts[s["qid"]], {"answer": old["predicted_answer"], "cited_ids": old["cited_ids"]},
                        old["raw_output"], old["retrieval_sec"], old["answer_sec"])
            n_reused = len(done)

            target = os.devnull
            if save_dir is not None:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                target = Path(save_dir) / f"partial_{system}_k{k}.jsonl"
            with open(target, "w", encoding="utf-8") as partial:
                # Ghi lại câu dùng lại trước: `target` có thể chính là tệp vừa đọc.
                partial.writelines(_jsonl_line(row) for row in done.values())
                partial.flush()
                for s in samples:
                    if s["qid"] in done:
                        continue
                    if reader is None:
                        reader = reader_factory(system)
                    start = clock()
                    result, raw = _answer(reader, s["question"], contexts[s["qid"]])
                    answer_sec = clock() - start
                    row = _build_row(s, system, k, contexts[s["qid"]], result, raw, retrieved[s["qid"]][1], answer_sec)
                    done[s["qid"]] = row
                    partial.write(_jsonl_line(row))
                    partial.flush()
            rows.extend(done[s["qid"]] for s in samples)
            print(f"[eval_rag] {system} k={k}: {len(samples)} câu, dùng lại {n_reused}, "
                  f"{(time.perf_counter() - started) / 60:.1f} phút", flush=True)
        if reader is not None and release is not None:
            release(reader)
        reader = None  # bỏ tham chiếu cuối cùng, nếu không mô hình cũ còn nằm trên GPU khi nạp hệ thống sau
        free_gpu_memory()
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
                       [_prediction_record(r) for r in rows if r["system"] == system and r["k"] == k])
            (out / f"partial_{system}_k{k}.jsonl").unlink(missing_ok=True)  # đã có bản đầy đủ

    payload = {**(extra or {}), "metrics": dict(summary), "warnings": list(warnings)}
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary_table(out, summary)

    if audit:
        hm.write_audit_files(audit, audit_jsonl, audit_csv)
        if not Path(audit_qids_path).exists():  # lần đầu chốt tập chấm tay; các lần sau đọc lại tệp này
            hm.write_audit_qids(audit_qids_path, hm.audit_qids(audit))


def write_summary_table(out: Path, summary: Mapping[str, float]) -> None:
    """`summary_table.csv`: mỗi dòng một (k, hệ thống, phạm vi), mỗi cột một chỉ số; chỉ số không có thì để trống."""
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


def resummarize(out_dir: str | Path, *, latency_target_sec: float) -> dict[str, Any]:
    """Tính lại chỉ số từ `predictions_*.jsonl` đã lưu trong `out_dir`, không chạy lại mô hình.

    Dùng khi sửa cách chấm sau một lần chạy GPU. Predictions không lưu văn bản đoạn nên ngữ cảnh được dựng lại từ
    `context_ids` (chỉ có `id`, đủ cho kiểm tra trích dẫn); faithfulness NLI cần văn bản đoạn nên giữ nguyên điểm của
    lần chạy gốc. Lần đầu chạy, `summary.json` gốc được chép sang `summary_before_resummarize.json`. Predictions và
    tệp chấm tay không bị ghi lại.

    Returns:
        Nội dung `summary.json` mới (có thêm `"resummarized": true`).
    """
    out = Path(out_dir)
    summary_path = out / "summary.json"
    old = json.loads(summary_path.read_text(encoding="utf-8"))
    pred_files = sorted(out.glob("predictions_*.jsonl"))
    if not pred_files:
        raise FileNotFoundError(f"Không có predictions_*.jsonl trong {out}")
    rows = [{**r, "contexts": [{"id": cid} for cid in r["context_ids"]]} for p in pred_files for r in load_jsonl(p)]
    k_values = sorted({int(r["k"]) for r in rows})
    main_k = int(old.get("main_k", k_values[-1]))
    first = rows[0]["system"]
    samples = [{"qid": r["qid"]} for r in rows if r["system"] == first and int(r["k"]) == k_values[0]]
    summary, _, warnings = summarize(rows, samples, k_values=k_values, main_k=main_k,
                                     latency_target_sec=latency_target_sec)
    summary = {**summary, **{k: v for k, v in old.get("metrics", {}).items() if k.endswith("/faithfulness")}}

    backup = out / "summary_before_resummarize.json"
    if not backup.exists():
        backup.write_bytes(summary_path.read_bytes())
    payload = {**{k: v for k, v in old.items() if k not in ("metrics", "warnings")}, "resummarized": True,
               "metrics": summary, "warnings": list(dict.fromkeys([*old.get("warnings", []), *warnings]))}
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary_table(out, summary)
    return payload


def _fmt(metric: str, value: float | None) -> str:
    """Số đếm (`n`, `n_has_answer`, ...) in số nguyên, tỉ lệ và giây in 4 chữ số thập phân."""
    if value is None:
        return ""
    return str(int(value)) if metric == "n" or metric.startswith("n_") else f"{value:.4f}"


# ---------------------------------------------------------------- thành phần thật
def make_reader_factory(config: Mapping[str, Any]) -> Callable[[str], Any]:
    """`system -> reader`: Qwen zero-shot/QLoRA (`RAGGenerator`) hoặc `ExtractiveReader` từ `extractive.checkpoint_dir`.

    Reader trích xuất dùng `prompt.refusal_text` làm câu từ chối để được chấm từ chối giống hai hệ thống sinh.
    """
    def factory(system: str) -> Any:
        if system in ("zero_shot", "qlora"):
            from src.generation.generator import RAGGenerator

            return RAGGenerator(config, use_lora_adapter=system == "qlora")
        from src.qa.reader import ExtractiveReader  # US2 (T036, T038)

        return ExtractiveReader.from_pretrained(_resolve(config["extractive"]["checkpoint_dir"]),
                                                refusal_text=config["prompt"]["refusal_text"])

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
    parser.add_argument("--reuse-predictions", nargs="+", metavar="DIR", default=[],
                        help="Thư mục kết quả cũ: câu nào đã có (cùng hệ thống, k, câu hỏi và ngữ cảnh) thì không chạy lại")
    parser.add_argument("--resummarize", metavar="DIR",
                        help="Chỉ tính lại chỉ số từ predictions_*.jsonl đã lưu trong DIR (không chạy mô hình)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(_resolve(args.config), args.override)
    ev, audit_cfg = config["eval"], config["audit"]
    if args.resummarize:
        out = _resolve(args.resummarize)
        payload = resummarize(out, latency_target_sec=float(ev["latency_target_sec"]))
        print(f"[eval_rag] đã tính lại {len(payload['metrics'])} chỉ số từ predictions trong {out}")
        return 0
    reuse = load_reusable_rows([_resolve(d) for d in args.reuse_predictions])  # sai đường dẫn thì dừng ngay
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
        train_path = _resolve(config["qlora_data"]["train_path"])
        n_train = check_no_training_overlap(samples, train_path)
        if n_train is None:
            warnings.append(f"Không có {train_path}: chưa kiểm tra trùng câu với dữ liệu huấn luyện QLoRA")
        else:
            print(f"[eval_rag] không câu đánh giá nào trùng {n_train} câu huấn luyện QLoRA ({train_path})")
        retriever = build_retriever(mode, corpus, load_config(_resolve(ev["retrieval_config"])))
        reader_factory = make_reader_factory(config)
        nli_scorer = hm.NLIScorer(config["nli_model"]) if ev.get("use_nli") and not args.no_nli else None
        audit_paths = {"audit_jsonl": _resolve(audit_cfg["output_jsonl"]), "audit_csv": _resolve(audit_cfg["output_csv"]),
                       "audit_qids_path": _resolve(audit_cfg["qids_path"])}

    samples = limit_per_domain(samples, args.limit if args.limit is not None else ev.get("max_questions_per_domain"),
                               seed)
    print(f"[eval_rag] {len(samples)} câu, hệ thống {systems}, k = {k_values} (k chính {main_k}), truy hồi '{mode}'"
          f"{' (giả lập)' if args.mock else ''}")

    retrieved = retrieve_all(samples, retriever, k_values[-1])
    del retriever  # bge-m3 (và reranker) rời GPU trước khi nạp Qwen
    free_gpu_memory()
    rows = run_evaluation(samples, corpus, None, systems=systems, k_values=k_values, reader_factory=reader_factory,
                          retrieved=retrieved, reuse=reuse, save_dir=out_dir)
    reused = {f"{system}/k{k}": n for system in systems for k in k_values
              if (n := sum(find_reusable(reuse, system, k, s, retrieved) is not None for s in samples))}
    summary, audit, more = summarize(
        rows, samples, k_values=k_values, main_k=main_k, latency_target_sec=float(ev["latency_target_sec"]),
        nli_scorer=nli_scorer, audit_sample_size=int(config["audit_sample_size"]),
        double_annotated_size=int(audit_cfg["double_annotated"]), seed=seed, strata=audit_cfg["strata"],
        fixed_qids=hm.read_audit_qids(audit_paths["audit_qids_path"]))
    warnings += more
    write_outputs(out_dir, rows, summary, audit, warnings, **audit_paths,
                  extra={"mock": bool(args.mock), "retriever_mode": mode, "systems": systems, "k_values": k_values,
                         "main_k": main_k, "n_questions": len(samples), "qa_metrics_source": hm.QA_METRICS_SOURCE,
                         **({"reused": reused} if reused else {})})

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
