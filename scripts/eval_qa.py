"""Đánh giá Extractive QA: EM/F1 (HasAns, NoAns, Overall), ablation và Extractive RAG cơ sở (T038).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    # Thử toàn bộ luồng không cần GPU: reader và retriever giả lập (tests/mocks.py), ghi summary.json
    python scripts/eval_qa.py --mock --output-dir outputs/eval_qa_mock

    # Chấm checkpoint trên Test (validation gốc của ViQuAD 2.0), ngưỡng τ_null lấy từ qa_meta.json
    python scripts/eval_qa.py --config configs/qa_phobert.yaml configs/qa_xlmr.yaml --output-dir outputs/eval_qa

    # Ablation lúc suy luận trên cùng checkpoint: độ dài cửa sổ/stride và quét ngưỡng no-answer
    python scripts/eval_qa.py --config configs/qa_phobert.yaml --windows 256:64 192:48 128:32 --sweep-threshold

    # Extractive RAG cơ sở: retriever + reader trên tập wiki_test của US1 (retriever thật hoặc --mock)
    python scripts/eval_qa.py --config configs/qa_phobert.yaml --rag --k 5

Đầu ra `<output-dir>/summary.json` (mặc định `experiment.output_dir` của config đầu tiên) theo contracts/config-and-cli.md:

    {"models": {"<tên run>": {"overall": {"em", "f1", "count"}, "has_ans": {...}, "no_ans": {...},
                              "null_threshold": τ, ...}}}

Chạy nhiều lần cùng `--output-dir` thì các run được gộp vào cùng tệp (cùng tên thì ghi đè). Tên run là `experiment.name`;
mỗi cấu hình `--windows` thêm hậu tố `@len<L>-stride<S>`, Extractive RAG thêm `+rag-k<k>`.

τ_null luôn lấy từ checkpoint (đã dò trên Val nội bộ), không dò lại trên Test (Constitution, Nguyên tắc VI). Bảng quét ngưỡng
(`--sweep-threshold`) chỉ để phân tích và vẽ đường cong, không dùng để chọn ngưỡng.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.qa_metrics import evaluate_qa  # noqa: E402
from src.qa.postprocess import apply_null_threshold, postprocess_qa_predictions  # noqa: E402
from src.runtime import load_config, set_seed  # noqa: E402

MOCK_RUN_NAME = "mock-extractive-rag (giả lập)"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def parse_windows(items: Sequence[str]) -> list[tuple[int, int]]:
    """`["256:64", "192:48"]` → `[(256, 64), (192, 48)]`; sai cú pháp báo `ValueError`."""
    windows = []
    for item in items:
        try:
            max_len, stride = (int(part) for part in item.split(":"))
        except ValueError:
            raise ValueError(f"--windows cần dạng max_len:stride (ví dụ 256:64), nhận {item!r}") from None
        windows.append((max_len, stride))
    return windows


# ---------------------------------------------------------------- chấm điểm
def score_predictions(predictions: Mapping[str, Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], tau: float) -> dict:
    """EM/F1 tại ngưỡng τ: giữ span khi Δ ≤ τ, ngược lại coi như không có đáp án."""
    return evaluate_qa(apply_null_threshold(predictions, tau), samples)


def threshold_sweep(
    predictions: Mapping[str, Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], grid: Sequence[float]
) -> list[dict[str, float]]:
    """EM/F1 overall, HasAns F1 và NoAns F1 tại từng τ trên lưới, để phân tích đánh đổi trả lời/từ chối."""
    rows = []
    for tau in sorted(float(t) for t in grid):
        scores = score_predictions(predictions, samples, tau)
        rows.append({
            "tau": tau,
            "em": scores["overall"]["em"],
            "f1": scores["overall"]["f1"],
            "has_ans_f1": scores["has_ans"]["f1"],
            "no_ans_f1": scores["no_ans"]["f1"],
        })
    return rows


def merge_summary(path: Path, models: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Gộp `models` vào `summary.json` hiện có (nếu có) rồi ghi lại."""
    summary: dict[str, Any] = {}
    if path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
    summary.setdefault("models", {}).update(models)
    summary.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def format_row(name: str, entry: Mapping[str, Any]) -> str:
    o, h, n = entry["overall"], entry["has_ans"], entry["no_ans"]
    return (
        f"{name:<44} EM {o['em']:.4f}  F1 {o['f1']:.4f}  | HasAns F1 {h['f1']:.4f}  NoAns F1 {n['f1']:.4f}"
        f"  | τ_null {entry.get('null_threshold', float('nan')):+.2f}  (n={int(o['count'])})"
    )


# ---------------------------------------------------------------- Extractive RAG
def to_prediction(result: Mapping[str, Any]) -> str:
    """Đáp án để chấm: từ chối (`cited_ids == []`) tính là không có đáp án (chuỗi rỗng)."""
    return str(result["answer"]) if result.get("cited_ids") else ""


def run_extractive_rag(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    reader: Any,
    k: int,
) -> dict[str, Any]:
    """Truy hồi k đoạn rồi để reader trích xuất; chấm EM/F1 và tỉ lệ có đoạn đúng trong ngữ cảnh.

    Dùng được với `Retriever` thật của US1 lẫn `MockRetriever` (cùng giao diện `retrieve(query, k)`).
    """
    predictions: dict[str, str] = {}
    gold_hit = gold_total = 0
    for sample in samples:
        ids = [cid for cid, _ in retriever.retrieve(sample["question"], k)]
        contexts = [dict(corpus[cid]) for cid in ids]
        predictions[str(sample["qid"])] = to_prediction(reader.answer(sample["question"], contexts))
        if not sample["is_impossible"]:
            gold_total += 1
            gold_hit += bool(set(sample["positive_ids"]) & set(ids))
    scores = evaluate_qa(predictions, samples)
    scores["gold_in_context"] = gold_hit / gold_total if gold_total else 0.0
    scores["k"] = k
    return scores


def _mock_rag_entry(k: int) -> dict[str, Any]:
    from src.runtime import load_jsonl, validate_evaluation_sample
    from tests.mocks import MockExtractiveReader, MockRetriever, load_mock_corpus

    corpus = load_mock_corpus()
    valid_ids = frozenset(corpus)
    records = load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl")
    samples = [validate_evaluation_sample(r, valid_chunk_ids=valid_ids) for r in records]
    entry = run_extractive_rag(samples, corpus, MockRetriever(corpus), MockExtractiveReader(), k)
    entry["null_threshold"] = 0.0
    return entry


def _real_rag_entry(config: Mapping[str, Any], reader: Any, args: argparse.Namespace) -> dict[str, Any]:
    from scripts.eval_rag import limit_per_domain, load_corpus, load_eval_samples
    from src.demo.retrievers import build_retriever

    retrieval_cfg = load_config(_resolve(args.retrieval_config))
    corpus = load_corpus(_resolve(args.corpus))
    samples = load_eval_samples({"wiki": _resolve(args.wiki_test)}, corpus)
    samples = limit_per_domain(samples, args.limit, int(config["experiment"]["seed"]))
    retriever = build_retriever(args.retriever_mode, corpus, retrieval_cfg)
    return run_extractive_rag(samples, corpus, retriever, reader, args.k)


# ---------------------------------------------------------------- chấm checkpoint
def evaluate_checkpoint(
    config: Mapping[str, Any], args: argparse.Namespace, checkpoint_dir: Path
) -> tuple[dict[str, dict[str, Any]], Any]:
    """Chấm một checkpoint trên tập `--split`; trả về (các mục summary theo tên run, reader cho chế độ RAG)."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    from src.qa.data_utils import load_viquad_splits
    from src.qa.encoding import layout_from_tokenizer, make_encoder, make_segmenter
    from src.qa.reader import ExtractiveReader
    from src.qa.sliding_window import build_dataset_features
    from src.qa.trainer import _predict_logits, load_qa_meta

    meta = load_qa_meta(checkpoint_dir)
    seed = int(config["experiment"]["seed"])
    splits = load_viquad_splits(config["data"], seed=seed, root=ROOT)
    samples = splits.test if args.split == "test" else splits.val
    if args.limit:
        samples = samples[: args.limit]
    print(f"Tập {args.split}: {len(samples)} câu; {json.dumps(splits.report, ensure_ascii=False)}")

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForQuestionAnswering.from_pretrained(str(checkpoint_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    encoder, layout = make_encoder(tokenizer), layout_from_tokenizer(tokenizer)
    segmenter = make_segmenter(bool(meta["word_segment"]), meta.get("segmenter"), args.vncorenlp_dir)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    tau = float(meta["null_threshold"])
    grid = config["model"]["null_threshold_grid"]
    base_name = str(config["experiment"]["name"])

    default_window = (int(meta["max_len"]), int(meta["stride"]))
    windows = [default_window, *[w for w in parse_windows(args.windows) if w != default_window]]
    entries: dict[str, dict[str, Any]] = {}
    for max_len, stride in windows:
        features, contexts, stats = build_dataset_features(
            samples, encoder, layout, max_len=max_len, stride=stride, segmenter=segmenter
        )
        start, end = _predict_logits(
            model, features, batch_size=args.batch_size, pad_token_id=pad_id, device=device, use_amp=device.type == "cuda"
        )
        predictions = postprocess_qa_predictions(
            features, start, end, contexts, n_best_size=int(meta["n_best_size"]), max_answer_len=int(meta["max_answer_len"])
        )
        entry: dict[str, Any] = {
            **score_predictions(predictions, samples, tau),
            "null_threshold": tau,
            "split": args.split,
            "max_len": max_len,
            "stride": stride,
            "word_segment": bool(meta["word_segment"]),
            "num_features": len(features),
            "checkpoint": str(checkpoint_dir),
        }
        if args.sweep_threshold:
            entry["threshold_sweep"] = threshold_sweep(predictions, samples, grid)
        name = base_name if (max_len, stride) == default_window else f"{base_name}@len{max_len}-stride{stride}"
        entries[name] = entry
        print(format_row(name, entry))

    reader = ExtractiveReader.from_pretrained(checkpoint_dir, batch_size=args.batch_size, vncorenlp_dir=args.vncorenlp_dir)
    return entries, reader


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=["configs/qa_phobert.yaml"], help="Một hoặc nhiều config reader")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value (áp cho mọi config)")
    parser.add_argument("--mock", action="store_true", help="Reader, retriever và dữ liệu giả lập (không cần GPU/checkpoint)")
    parser.add_argument("--output-dir", help="Thư mục ghi summary.json (mặc định experiment.output_dir)")
    parser.add_argument("--checkpoint-dir", help="Ghi đè reader.checkpoint_dir (chỉ khi truyền một --config)")
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Tập chấm (mặc định test)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chấm N câu đầu (chạy thử)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--windows", nargs="*", default=[], help="Ablation suy luận: max_len:stride, ví dụ 256:64 192:48")
    parser.add_argument("--sweep-threshold", action="store_true", help="Ghi thêm đường cong EM/F1 theo τ_null")
    parser.add_argument("--rag", action="store_true", help="Chạy thêm Extractive RAG cơ sở (retriever + reader)")
    parser.add_argument("--k", type=int, default=5, help="Số đoạn truy hồi cho Extractive RAG")
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--retriever-mode", default="hybrid", choices=("bm25", "dense", "hybrid", "rerank"))
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--wiki-test", default="data/processed/wiki_test.jsonl")
    parser.add_argument("--vncorenlp-dir", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoint_dir and len(args.config) > 1:
        raise SystemExit("--checkpoint-dir chỉ dùng được với một --config")

    if args.mock:
        out_dir = _resolve(args.output_dir or "outputs/eval_qa_mock")
        entry = _mock_rag_entry(args.k)
        summary = merge_summary(out_dir / "summary.json", {MOCK_RUN_NAME: entry}, {"mock": True})
        print(format_row(MOCK_RUN_NAME, entry))
        print(f"Đã ghi {out_dir / 'summary.json'} ({len(summary['models'])} run)")
        return 0

    models: dict[str, Any] = {}
    out_dir: Path | None = _resolve(args.output_dir) if args.output_dir else None
    for config_path in args.config:
        config = load_config(_resolve(config_path), args.override)
        set_seed(int(config["experiment"]["seed"]))
        out_dir = out_dir or _resolve(config["experiment"]["output_dir"])
        checkpoint_dir = _resolve(args.checkpoint_dir or config["reader"]["checkpoint_dir"])
        entries, reader = evaluate_checkpoint(config, args, checkpoint_dir)
        models.update(entries)
        if args.rag:
            name = f"{config['experiment']['name']}+rag-k{args.k}"
            rag = _real_rag_entry(config, reader, args)
            rag["null_threshold"] = reader.null_threshold
            models[name] = rag
            print(format_row(name, rag) + f"  | gold_in_context {rag['gold_in_context']:.3f}")
        del reader

    assert out_dir is not None
    summary = merge_summary(out_dir / "summary.json", models)
    print(f"Đã ghi {out_dir / 'summary.json'} ({len(summary['models'])} run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
