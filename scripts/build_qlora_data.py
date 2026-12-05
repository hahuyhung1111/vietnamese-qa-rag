"""Tạo dữ liệu huấn luyện QLoRA `qlora_{train,val}.jsonl` (T050, gọi T045).

Người sở hữu: Hà Huy Hưng

Cách chạy (từ thư mục gốc repo). Không cần GPU, chỉ cần tokenizer để đếm token:

    # Hiện tại: chưa có BM25 (T018) và danh sách bài val (T017) của US1
    python scripts/build_qlora_data.py --config configs/generation_qlora.yaml \
        --temp-val-split --override qlora_data.distractor_source=random

    # Khi US1 xong: đọc kho và các tập đã chia của T017, đoạn nhiễu từ BM25
    python scripts/build_qlora_data.py --config configs/generation_qlora.yaml \
        --corpus data/processed/corpus.jsonl \
        --train-samples data/processed/wiki_train_qa.jsonl --val-samples data/processed/wiki_val.jsonl

Kết quả: `qlora_data.train_path`, `qlora_data.val_path` và file thống kê `qlora_data.stats_path`
(số mẫu theo loại, phân bố số đoạn, vị trí đoạn vàng, số mẫu bị bỏ): dùng cho mục dữ liệu của báo cáo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generation import qlora_dataset as qd  # noqa: E402
from src.generation.prompts import PromptConfig  # noqa: E402
from src.runtime import load_config, load_jsonl, save_jsonl, set_seed  # noqa: E402

VIQUAD_TRAIN = ROOT / "data" / "raw" / "viquad" / "train.jsonl"
VAL_TITLES = ROOT / "data" / "splits" / "wiki_val_titles.txt"
TEMP_VAL_TITLES = ROOT / "outputs" / "temp_wiki_val_titles.txt"
TEMP_VAL_RATIO = 0.10


def show(path: Path) -> str:
    """Đường dẫn để in: tương đối với repo nếu nằm trong repo, ngược lại giữ nguyên (ví dụ /kaggle/working/...)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/generation_qlora.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--corpus", help="corpus.jsonl của US1 (T017); bỏ trống thì dựng kho từ ViQuAD thô")
    parser.add_argument("--train-samples", help="EvaluationSample train của T017 (đi kèm --corpus)")
    parser.add_argument("--val-samples", help="EvaluationSample val của T017 (đi kèm --corpus)")
    parser.add_argument(
        "--temp-val-split",
        action="store_true",
        help=f"Chưa có {VAL_TITLES.relative_to(ROOT)} thì tạm chọn 10%% số bài làm val (theo seed)",
    )
    return parser.parse_args()


def load_samples(args: argparse.Namespace, seed: int) -> tuple[list[dict], list[dict], dict[str, dict], str]:
    """Trả về (train, val, corpus, mô tả nguồn)."""
    if args.corpus:
        if not (args.train_samples and args.val_samples):
            sys.exit("--corpus cần đi kèm --train-samples và --val-samples")
        corpus = {c["id"]: c for c in load_jsonl(args.corpus)}
        return load_jsonl(args.train_samples), load_jsonl(args.val_samples), corpus, "T017 (corpus.jsonl)"

    if not VIQUAD_TRAIN.is_file():
        sys.exit(f"Thiếu {VIQUAD_TRAIN}. Chạy: python scripts/download_data.py --only viquad")
    samples, corpus = qd.viquad_rows_to_samples(load_jsonl(VIQUAD_TRAIN))
    if VAL_TITLES.is_file():
        val_titles = {line.strip() for line in VAL_TITLES.read_text(encoding="utf-8").splitlines() if line.strip()}
        source = f"ViQuAD thô + {VAL_TITLES.relative_to(ROOT)}"
    elif args.temp_val_split:
        val_titles = qd.make_temporary_val_titles((s["title"] for s in samples), TEMP_VAL_RATIO, seed)
        TEMP_VAL_TITLES.parent.mkdir(parents=True, exist_ok=True)
        TEMP_VAL_TITLES.write_text("\n".join(sorted(val_titles)) + "\n", encoding="utf-8")
        source = f"ViQuAD thô + danh sách val TẠM ({TEMP_VAL_TITLES.relative_to(ROOT)})"
        print(f"[cảnh báo] Chưa có {VAL_TITLES.relative_to(ROOT)}: dùng {len(val_titles)} bài val tạm theo seed {seed}.")
    else:
        sys.exit(f"Chưa có {VAL_TITLES.relative_to(ROOT)} (T017). Thêm --temp-val-split để chia tạm.")
    train, val = qd.split_by_titles(samples, val_titles)
    return train, val, corpus, source


def make_provider(
    config: dict[str, Any], corpus: dict[str, dict], pool_ids: list[str], seed: int
) -> qd.DistractorProvider:
    """Bộ lấy đoạn nhiễu trên `pool_ids` (đoạn wiki thuộc các bài của đúng tập đang tạo, xem `qd.distractor_pool`)."""
    source = config["qlora_data"]["distractor_source"]
    if source == "random":
        return qd.RandomDistractors(pool_ids, seed)
    if source == "bm25":
        try:
            from src.retrieval.bm25 import BM25Retriever  # T018 của Nguyễn Bảo Duy
        except ImportError:
            sys.exit(
                "Chưa có src/retrieval/bm25.py (T018). Tạm thời chạy với "
                "--override qlora_data.distractor_source=random"
            )
        # TODO(T018): sửa dòng khởi tạo theo chữ ký thật của BM25Retriever khi Duy viết xong.
        retriever = BM25Retriever([corpus[cid] for cid in pool_ids])
        return qd.RetrieverDistractors(retriever)
    sys.exit(f"qlora_data.distractor_source không hợp lệ: {source!r} (chọn 'bm25' hoặc 'random')")


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config, args.override)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    count_tokens = qd.make_token_counter(tokenizer, enable_thinking=bool(config.get("enable_thinking", False)))
    prompt = PromptConfig.from_config(config)

    train, val, corpus, source = load_samples(args, seed)
    print(f"Nguồn: {source} | câu hỏi train {len(train)}, val {len(val)} | kho {len(corpus)} đoạn")

    data_cfg = config["qlora_data"]
    all_stats: dict[str, Any] = {"source": source, "distractor_source": data_cfg["distractor_source"]}
    for split, samples, out_path in (("train", train, data_cfg["train_path"]), ("val", val, data_cfg["val_path"])):
        cfg = qd.QLoRADataConfig.from_config(config, split)
        # Đoạn nhiễu chỉ lấy từ bài của chính tập này: đoạn của bài val không lọt vào dữ liệu train.
        pool_ids = qd.distractor_pool(samples, corpus)
        provider = make_provider(config, corpus, pool_ids, seed)
        records, stats = qd.build_qlora_records(samples, corpus, provider, prompt, cfg, count_tokens, seed)
        path = ROOT / out_path
        path.parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(path, records)
        all_stats[split] = {**stats, "distractor_pool_size": len(pool_ids)}
        print(
            f"[{split}] {stats['total']} mẫu -> {show(path)} | theo loại {stats['by_kind']} | "
            f"tỉ lệ từ chối {stats['refusal_ratio']:.3f} | số đoạn {stats['num_contexts_histogram']} | "
            f"kho nhiễu {len(pool_ids)} đoạn"
        )

    stats_path = ROOT / data_cfg["stats_path"]
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Thống kê -> {show(stats_path)}")


if __name__ == "__main__":
    main()
