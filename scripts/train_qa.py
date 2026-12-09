"""Huấn luyện mô hình đọc hiểu trích xuất (XLM-R / PhoBERT) và hiệu chỉnh ngưỡng no-answer (T037).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo (cần `python scripts/download_data.py --only viquad` trước):

    python scripts/train_qa.py --config configs/qa_xlmr.yaml
    python scripts/train_qa.py --config configs/qa_phobert.yaml
    python scripts/train_qa.py --config configs/qa_phobert.yaml --limit 200            # chạy thử 200 câu mỗi tập
    python scripts/train_qa.py --config configs/qa_phobert.yaml --override model.max_len=192 model.stride=48 \\
        experiment.name=qa-phobert-maxlen192 reader.checkpoint_dir=checkpoints/qa-phobert-maxlen192   # ablation

Luồng:
1. Nạp ViQuAD và chia Train / Val nội bộ / Test (`src/qa/data_utils.py`): Val đọc từ `data/splits/wiki_val_titles.txt`,
   Test là validation gốc và không được dùng ở đây.
2. Mã hóa thành các cửa sổ trượt có nhãn (`src/qa/sliding_window.py`); PhoBERT tách từ trước, offset đổi về ngữ cảnh gốc.
3. `train_extractive_qa` (`src/qa/trainer.py`): thẩm định Val sau mỗi `eval_steps` bước và cuối epoch, dò τ_null trên lưới
   `model.null_threshold_grid`, chỉ lưu checkpoint khi F1 overall tăng, kèm `qa_meta.json` (gồm τ_null).
4. Ghi `train_summary.json` vào `experiment.output_dir`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qa.data_utils import load_viquad_splits  # noqa: E402
from src.qa.encoding import layout_from_tokenizer, make_encoder, make_segmenter  # noqa: E402
from src.qa.sliding_window import build_dataset_features  # noqa: E402
from src.runtime import init_wandb, load_config, set_seed  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/qa_phobert.yaml", help="configs/qa_xlmr.yaml hoặc qa_phobert.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ dùng N câu đầu mỗi tập (chạy thử)")
    parser.add_argument("--vncorenlp-dir", default=None, help="Thư mục VnCoreNLP (ghi đè model.vncorenlp_dir)")
    return parser.parse_args(argv)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(_resolve(args.config), args.override)
    model_cfg, seed = config["model"], int(config["experiment"]["seed"])
    set_seed(seed)

    splits = load_viquad_splits(config["data"], seed=seed, root=ROOT)
    print(f"Chia tập: {json.dumps(splits.report, ensure_ascii=False)}")
    train, val = splits.train, splits.val
    if args.limit:
        train, val = train[: args.limit], val[: args.limit]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"])
    encoder, layout = make_encoder(tokenizer), layout_from_tokenizer(tokenizer)
    segmenter = make_segmenter(
        bool(model_cfg["word_segment"]), model_cfg.get("segmenter"), args.vncorenlp_dir or model_cfg.get("vncorenlp_dir")
    )
    window = {"max_len": int(model_cfg["max_len"]), "stride": int(model_cfg["stride"])}
    train_features, _, train_stats = build_dataset_features(train, encoder, layout, segmenter=segmenter, **window)
    val_features, val_contexts, val_stats = build_dataset_features(val, encoder, layout, segmenter=segmenter, **window)
    print(f"Train: {len(train)} câu → {len(train_features)} cửa sổ, nhãn {dict(train_stats)}")
    print(f"Val:   {len(val)} câu → {len(val_features)} cửa sổ, nhãn {dict(val_stats)}")

    from src.qa.trainer import train_extractive_qa

    wandb_run = init_wandb(config, tags=["qa", Path(args.config).stem])
    try:
        result = train_extractive_qa(
            config,
            train_features=train_features,
            val_features=val_features,
            val_contexts=val_contexts,
            val_samples=val,
            tokenizer=tokenizer,
            wandb_run=wandb_run,
        )
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    out_dir = _resolve(config["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        **result,
        "split_report": splits.report,
        "train_label_stats": dict(train_stats),
        "val_label_stats": dict(val_stats),
        "config": args.config,
        "overrides": list(args.override),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Xong. F1 Val tốt nhất {result['best_metric']:.4f} ở bước {result['best_step']}, "
        f"τ_null = {result['null_threshold']}, checkpoint: {result['checkpoint_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
