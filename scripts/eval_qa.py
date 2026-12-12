"""Đánh giá Extractive QA trên UIT-ViQuAD 2.0: EM/F1 (HasAns, NoAns, Overall), ablation và Extractive RAG (T038).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo (cần checkpoint của `scripts/train_qa.py`, gồm `qa_meta.json`):

    # Thử toàn bộ luồng không cần GPU hay checkpoint: dữ liệu, reader và retriever giả lập
    python scripts/eval_qa.py --mock --output-dir outputs/eval_qa_mock

    # Chấm hai checkpoint trên tập Test (ablation tách từ: XLM-R không tách từ, PhoBERT có tách từ)
    python scripts/eval_qa.py --config configs/qa_xlmr.yaml configs/qa_phobert.yaml --output-dir outputs/eval_qa
    # Ablation lúc suy luận: cửa sổ trượt khác lúc huấn luyện, đường cong EM/F1 theo τ_null
    python scripts/eval_qa.py --config configs/qa_phobert.yaml --windows 192:48 384:128 --sweep-threshold
    # Thêm Extractive RAG cơ sở: retriever của US1 lấy k đoạn thay cho đoạn đúng
    python scripts/eval_qa.py --config configs/qa_phobert.yaml --rag --k 5

Luồng chấm một checkpoint:

1. Đọc `qa_meta.json` (τ_null, cửa sổ trượt, tách từ) **trước** khi nạp dữ liệu, để checkpoint sai báo lỗi ngay.
2. Nạp câu hỏi Test kèm đoạn đúng (`load_test_samples`, dựa trên bộ nạp ViQuAD của T033).
3. Với mỗi cửa sổ (cửa sổ của checkpoint, rồi từng `--windows`): `span_predictor(question, [context])` cho
   `{"text", "delta"}` thô của từng câu (Δ = s_null − s_best), áp τ_null của checkpoint (**không dò lại trên Test**)
   rồi chấm bằng `evaluate_qa`. `--sweep-threshold` ghi thêm EM/F1 theo từng τ trong `model.null_threshold_grid`
   để vẽ đường cong; τ dùng để báo cáo vẫn là τ đã dò trên Val nội bộ.
4. `--rag`: `ExtractiveReader` đọc k đoạn do retriever trả về (cùng bộ truy hồi với `eval_rag.py`); câu từ chối
   (`cited_ids == []`) tính là "không có đáp án". Ghi thêm tỉ lệ câu có đoạn đúng nằm trong k đoạn
   (`gold_in_context`) để tách lỗi truy hồi khỏi lỗi đọc hiểu. Bảng so sánh chính giữa Extractive RAG, zero-shot
   và QLoRA lấy từ `eval_rag.py`; ở đây đo EM/F1 giảm bao nhiêu khi thay đoạn đúng bằng đoạn truy hồi.

Kết quả gộp dần vào `<output-dir>/summary.json` theo contracts/config-and-cli.md:
`{"models": {"<tên run>": {"overall"|"has_ans"|"no_ans": {"em", "f1", "count"}, "null_threshold": τ, ...}},
"rag": {"<tên run>+rag-k<k>": {...}}}`. Tên run là `experiment.name`, thêm `@max_len:stride` với cửa sổ ablation.
Chạy lại cùng tên run thì ghi đè mục đó, các run khác giữ nguyên.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.qa.reader as reader_mod  # noqa: E402  (tra build_span_predictor lúc chạy để kiểm thử thay được)
from src.evaluation.qa_metrics import evaluate_qa  # noqa: E402
from src.qa.postprocess import apply_null_threshold  # noqa: E402
from src.runtime import init_wandb, load_config, load_jsonl, set_seed, validate_evaluation_sample  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
MOCK_RUN_NAME = "mock-extractive-reader"
MOCK_TAU = 0.0


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- cửa sổ trượt khi suy luận
def parse_window(text: str) -> tuple[int, int]:
    """`"256:64"` → `(256, 64)`; cần đúng hai số nguyên với `max_len > 0` và `0 ≤ stride < max_len`."""
    parts = text.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Cửa sổ cần dạng max_len:stride (ví dụ 256:64), nhận {text!r}")
    try:
        max_len, stride = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"Cửa sổ cần hai số nguyên max_len:stride, nhận {text!r}") from None
    return reader_mod.check_window(max_len, stride)


def run_name(base: str, window: tuple[int, int] | None = None) -> str:
    """Tên run trong summary: `experiment.name`, thêm `@max_len:stride` khi chấm với cửa sổ ablation."""
    return base if window is None else f"{base}@{window[0]}:{window[1]}"


# ---------------------------------------------------------------- đọc hiểu trên đoạn đúng
def collect_raw_predictions(span_predictor: Any, samples: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Đọc từng câu trên đúng đoạn của nó: `qid -> {"text", "delta"}` (chưa áp ngưỡng).

    Raises:
        ValueError: `span_predictor` không trả đúng một kết quả cho một đoạn.
    """
    raw: dict[str, dict[str, Any]] = {}
    for sample in samples:
        out = list(span_predictor(str(sample["question"]), [str(sample["context"])]))
        if len(out) != 1:
            raise ValueError(f"span_predictor trả {len(out)} kết quả cho một đoạn (câu {sample['qid']})")
        raw[str(sample["qid"])] = {"text": str(out[0]["text"]), "delta": float(out[0]["delta"])}
    return raw


def score_raw(raw: Mapping[str, Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], tau: float) -> dict[str, Any]:
    """Áp τ (trả lời khi Δ ≤ τ) rồi chấm EM/F1 theo `evaluate_qa`; thêm khóa `null_threshold`."""
    return {**evaluate_qa(apply_null_threshold(raw, float(tau)), samples), "null_threshold": float(tau)}


def threshold_sweep(
    raw: Mapping[str, Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], grid: Sequence[float]
) -> list[dict[str, float]]:
    """EM/F1 theo từng τ của lưới (tăng dần): cho thấy đánh đổi giữa câu có đáp án và câu không có đáp án."""
    rows = []
    for tau in sorted({float(t) for t in grid}):
        s = score_raw(raw, samples, tau)
        rows.append({"tau": tau, "em": s["overall"]["em"], "f1": s["overall"]["f1"],
                     "has_ans_em": s["has_ans"]["em"], "has_ans_f1": s["has_ans"]["f1"],
                     "no_ans_em": s["no_ans"]["em"], "no_ans_f1": s["no_ans"]["f1"]})
    return rows


# ---------------------------------------------------------------- Extractive RAG cơ sở
def run_extractive_rag(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    reader: Any,
    k: int,
) -> dict[str, Any]:
    """Retriever lấy k đoạn, reader trả lời; từ chối tính là "không có đáp án".

    Dùng được với `Retriever` của US1 lẫn `MockRetriever` (cùng `retrieve(query, k) -> [(chunk_id, score)]`).
    `gold_in_context` là tỉ lệ câu có đáp án mà ít nhất một `positive_ids` nằm trong k đoạn.
    """
    predictions: dict[str, str] = {}
    hits: list[bool] = []
    for sample in samples:
        ids = [str(cid) for cid, _ in retriever.retrieve(str(sample["question"]), k)]
        result = reader.answer(str(sample["question"]), [dict(corpus[cid]) for cid in ids])
        predictions[str(sample["qid"])] = str(result["answer"]) if result.get("cited_ids") else ""
        if not sample["is_impossible"] and sample.get("positive_ids"):
            hits.append(bool(set(sample["positive_ids"]) & set(ids)))
    entry: dict[str, Any] = dict(evaluate_qa(predictions, samples))
    entry["k"] = int(k)
    entry["gold_in_context"] = sum(hits) / len(hits) if hits else 0.0
    return entry


# ---------------------------------------------------------------- summary.json
def merge_summary(
    path: str | Path,
    models: Mapping[str, Any],
    *,
    rag: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Gộp các run mới vào `summary.json` có sẵn (cùng tên thì ghi đè), ghi lại và trả nội dung mới."""
    file_path = Path(path)
    summary: dict[str, Any] = {"models": {}, "rag": {}}
    if file_path.is_file():
        summary.update(json.loads(file_path.read_text(encoding="utf-8")))
    summary["models"] = {**summary.get("models", {}), **dict(models)}
    summary["rag"] = {**summary.get("rag", {}), **dict(rag or {})}
    summary.update(dict(extra or {}))
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


def format_row(name: str, entry: Mapping[str, Any]) -> str:
    return (f"{name:<36} EM {entry['overall']['em']:.4f}  F1 {entry['overall']['f1']:.4f}  "
            f"| HasAns F1 {entry['has_ans']['f1']:.4f}  NoAns F1 {entry['no_ans']['f1']:.4f}  "
            f"| n = {entry['overall']['count']}")


# ---------------------------------------------------------------- dữ liệu thật
def load_test_samples(config: Mapping[str, Any], *, split: str = "test") -> list[dict[str, Any]]:
    """Câu hỏi ViQuAD kèm đoạn đúng (`qid`, `question`, `context`, `answers`, `is_impossible`).

    `split="test"` là `validation` gốc của ViQuAD; `"val"` là Val nội bộ (đọc từ `data/splits/wiki_val_titles.txt`).
    Dùng bộ nạp và chia tập ViQuAD của T033 (`src/qa/data_utils.py`, Nguyễn Bảo Duy), cùng cách gọi với
    `scripts/train_qa.py`, nên Val ở đây đúng là Val đã dùng để dò τ_null.

    Raises:
        ValueError: `split` khác "test"/"val", hoặc danh sách chia tập không khớp dữ liệu.
    """
    if split not in ("test", "val"):
        raise ValueError(f"split phải là 'test' hoặc 'val', nhận {split!r}")
    from src.qa import data_utils

    splits = data_utils.load_viquad_splits(config["data"], seed=int(config["experiment"]["seed"]),
                                           val_ratio=float(config["data"].get("val_ratio", 0.10)), root=ROOT)
    return splits.test if split == "test" else splits.val


def _load_rag_inputs(args: argparse.Namespace, seed: int) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], Any]:
    """Kho, câu Test có nhãn đoạn đúng (miền wiki) và retriever của US1, dùng chung cách dựng với `eval_rag.py`."""
    from src.demo.app import load_corpus
    from src.demo.retrievers import build_retriever

    corpus = load_corpus(_resolve(args.corpus))
    valid = frozenset(corpus)
    samples = [validate_evaluation_sample(r, valid_chunk_ids=valid) for r in load_jsonl(_resolve(args.rag_eval_file))]
    if args.limit:
        import random

        rng = random.Random(seed)
        samples = sorted(rng.sample(samples, min(args.limit, len(samples))), key=lambda s: s["qid"])
    retriever = build_retriever(args.retriever, corpus, load_config(_resolve(args.retrieval_config)))
    return corpus, samples, retriever


def evaluate_config(config: Mapping[str, Any], args: argparse.Namespace,
                    windows: Sequence[tuple[int, int]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Chấm một checkpoint: các run theo cửa sổ (và đường cong τ nếu cần), cùng Extractive RAG nếu `--rag`."""
    from src.qa.trainer import load_qa_meta

    checkpoint = _resolve(args.checkpoint_dir or config["reader"]["checkpoint_dir"])
    meta = load_qa_meta(checkpoint)                     # checkpoint sai báo lỗi trước khi nạp dữ liệu
    tau = float(meta["null_threshold"])
    base = str(config["experiment"]["name"])
    grid = config["model"]["null_threshold_grid"]
    samples = load_test_samples(config, split=args.split)
    if args.limit:
        samples = samples[: args.limit]
    print(f"[eval_qa] {base}: {len(samples)} câu ({args.split}), τ_null = {tau} từ {checkpoint}")

    default = (int(meta["max_len"]), int(meta["stride"]))
    models: dict[str, Any] = {}
    default_predictor = None
    for window in [None, *[w for w in windows if w != default]]:
        max_len, stride = window or default
        predictor = reader_mod.build_span_predictor(checkpoint, {**meta, "max_len": max_len, "stride": stride},
                                                    batch_size=args.batch_size)
        raw = collect_raw_predictions(predictor, samples)
        entry = {**score_raw(raw, samples, tau), "split": args.split, "max_len": max_len, "stride": stride,
                 "word_segment": bool(meta["word_segment"]), "model_name": meta["model_name"],
                 "checkpoint": str(checkpoint)}
        if args.sweep_threshold:
            entry["threshold_sweep"] = threshold_sweep(raw, samples, grid)
        name = run_name(base, window)
        models[name] = entry
        print(format_row(name, entry))
        if window is None:
            default_predictor = predictor
        else:
            del predictor
            gc.collect()

    rag: dict[str, Any] = {}
    if args.rag:
        corpus, rag_samples, retriever = _load_rag_inputs(args, int(config["experiment"]["seed"]))
        reader = reader_mod.ExtractiveReader(default_predictor, tau, refusal_text=config["reader"]["refusal_text"],
                                             empty_question_text=config["reader"]["empty_question_text"])
        name = f"{base}+rag-k{args.k}"
        rag[name] = {**run_extractive_rag(rag_samples, corpus, retriever, reader, args.k), "null_threshold": tau,
                     "retriever": args.retriever}
        print(format_row(name, rag[name]) + f"  | gold_in_context {rag[name]['gold_in_context']:.4f}")
    return models, rag


# ---------------------------------------------------------------- giả lập
def _mock_span_predictor(question: str, texts: Sequence[str]) -> list[dict[str, Any]]:
    """Dùng `MockExtractiveReader` trên từng đoạn: có span thì Δ = −1 (trả lời), không có thì Δ = +1 (từ chối)."""
    from tests.mocks import MockExtractiveReader

    out = []
    for text in texts:
        result = MockExtractiveReader().answer(question, [{"id": "doan", "text": text}])
        out.append({"text": result["answer"], "delta": -1.0} if result["cited_ids"] else {"text": "", "delta": 1.0})
    return out


def run_mock(output_dir: Path, k: int) -> dict[str, Any]:
    """Chấm reader giả lập trên đoạn đúng và Extractive RAG với `MockRetriever` của dữ liệu giả lập."""
    from tests.mocks import MockExtractiveReader, MockRetriever, load_mock_corpus

    corpus = load_mock_corpus()
    retriever = MockRetriever(corpus)
    samples = [validate_evaluation_sample(r, valid_chunk_ids=frozenset(corpus))
               for r in load_jsonl(FIXTURES / "mock_wiki_eval.jsonl")]
    with_context = []
    for s in samples:   # câu không đáp án không có đoạn đúng: đọc đoạn truy hồi đầu tiên
        cid = s["positive_ids"][0] if s["positive_ids"] else retriever.retrieve(s["question"], 1)[0][0]
        with_context.append({**s, "context": corpus[cid]["text"]})
    entry = {**score_raw(collect_raw_predictions(_mock_span_predictor, with_context), with_context, MOCK_TAU),
             "split": "mock"}
    rag = run_extractive_rag(samples, corpus, retriever, MockExtractiveReader(), k)
    summary = merge_summary(output_dir / "summary.json", {MOCK_RUN_NAME: entry},
                            rag={f"{MOCK_RUN_NAME}+rag-k{k}": {**rag, "null_threshold": MOCK_TAU}},
                            extra={"mock": True})
    print(format_row(MOCK_RUN_NAME, entry))
    return summary


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=["configs/qa_phobert.yaml"],
                        help="Một hoặc nhiều config reader (configs/qa_xlmr.yaml, configs/qa_phobert.yaml)")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value (áp cho mọi config)")
    parser.add_argument("--mock", action="store_true", help="Dữ liệu, reader và retriever giả lập (không cần GPU)")
    parser.add_argument("--output-dir", default="outputs/eval_qa", help="Thư mục ghi summary.json")
    parser.add_argument("--checkpoint-dir", help="Ghi đè reader.checkpoint_dir (chỉ khi có một --config)")
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Tập chấm (mặc định test)")
    parser.add_argument("--limit", type=int, help="Chỉ chấm N câu (chạy thử)")
    parser.add_argument("--batch-size", type=int, default=32, help="Số cửa sổ mỗi lô khi suy luận")
    parser.add_argument("--windows", nargs="*", default=[], help="Cửa sổ ablation max_len:stride, ví dụ 192:48")
    parser.add_argument("--sweep-threshold", action="store_true", help="Ghi EM/F1 theo từng τ của null_threshold_grid")
    parser.add_argument("--rag", action="store_true", help="Chạy thêm Extractive RAG cơ sở")
    parser.add_argument("--k", type=int, default=5, help="Số đoạn truy hồi cho Extractive RAG")
    parser.add_argument("--retriever", default="hybrid", choices=("bm25", "dense", "hybrid", "rerank"))
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--rag-eval-file", default="data/processed/wiki_test.jsonl",
                        help="Câu hỏi có nhãn đoạn đúng cho Extractive RAG")
    args = parser.parse_args(argv)
    if args.checkpoint_dir and len(args.config) > 1:
        parser.error("--checkpoint-dir chỉ dùng được với một --config")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    windows = [parse_window(w) for w in args.windows]
    out_dir = _resolve(args.output_dir)
    if args.mock:
        summary = run_mock(out_dir, args.k)
        print(f"[eval_qa] đã ghi {out_dir / 'summary.json'} ({len(summary['models'])} run, giả lập)")
        return 0

    models: dict[str, Any] = {}
    rag: dict[str, Any] = {}
    for config_path in args.config:
        config = load_config(_resolve(config_path), args.override)
        set_seed(int(config["experiment"]["seed"]))
        new_models, new_rag = evaluate_config(config, args, windows)
        models.update(new_models)
        rag.update(new_rag)
        run = init_wandb(config, run_name=f"eval-{config['experiment']['name']}", tags=["eval-qa", args.split])
        if run is not None:
            run.summary.update({f"{name}/{group}/{metric}": entry[group][metric]
                                for name, entry in {**new_models, **new_rag}.items()
                                for group in ("overall", "has_ans", "no_ans") for metric in ("em", "f1")})
            run.finish()

    summary = merge_summary(out_dir / "summary.json", models, rag=rag, extra={"mock": False})
    print(f"[eval_qa] đã ghi {out_dir / 'summary.json'} ({len(summary['models'])} run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
