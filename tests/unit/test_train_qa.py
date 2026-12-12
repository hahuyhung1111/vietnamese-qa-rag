"""Kiểm thử kịch bản huấn luyện Extractive QA `scripts/train_qa.py` (T037), không cần GPU hay tải mô hình.

Người sở hữu: Hà Huy Hưng

Kịch bản nối các phần đã kiểm thử riêng: bộ nạp ViQuAD chống rò rỉ (T033) → cửa sổ trượt có nhãn (T032) →
`train_extractive_qa` (T035, dò τ_null trên Val nội bộ ở mỗi lần thẩm định, lưu `qa_meta.json`). Test thay bộ
nạp dữ liệu, tokenizer, config backbone và vòng lặp huấn luyện bằng bản giả, rồi kiểm tra:
- kiểm tra cấu hình chạy **trước** khi nạp dữ liệu (cửa sổ vượt số vị trí của mô hình, bộ tách từ không hoạt động);
- feature Train có nhãn span, Val được truyền đủ ngữ cảnh gốc và mẫu để dò τ_null;
- `train_summary.json` ghi τ_null, thống kê căn nhãn và báo cáo chia tập.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.qa import data_utils as du

ROOT = Path(__file__).resolve().parents[2]
PHOBERT_CONFIG = ROOT / "configs" / "qa_phobert.yaml"
XLMR_CONFIG = ROOT / "configs" / "qa_xlmr.yaml"


@pytest.fixture()
def tq():
    path = ROOT / "scripts" / "train_qa.py"
    assert path.is_file(), "chưa có scripts/train_qa.py (T037)"
    spec = importlib.util.spec_from_file_location("train_qa_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FastWhitespaceTokenizer:
    """Tokenizer "nhanh" giả: mỗi từ là một token, có offset ký tự."""

    is_fast = True
    cls_token_id = 0
    sep_token_id = 2
    pad_token_id = 1

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        matches = list(re.finditer(r"\S+", text))
        return {"input_ids": [1000 + i for i in range(len(matches))],
                "offset_mapping": [(m.start(), m.end()) for m in matches]}


def _row(qid: str, title: str, impossible: bool = False) -> dict[str, Any]:
    context = f"Bài {title} kể rằng thủ đô là Hà Nội từ năm 1010."
    answers = ({"text": [], "answer_start": []} if impossible
               else {"text": ["Hà Nội"], "answer_start": [context.index("Hà Nội")]})
    return {"id": qid, "title": title, "context": context, "question": f"Thủ đô ở đâu {qid}?",
            "answers": answers, "is_impossible": impossible}


def _splits() -> du.QADataSplits:
    train = [du.viquad_row_to_sample(_row(f"tr{i}", f"Bài {i % 3}", impossible=i % 4 == 3)) for i in range(8)]
    val = [du.viquad_row_to_sample(_row(f"va{i}", "Bài val", impossible=i == 2)) for i in range(4)]
    test = [du.viquad_row_to_sample(_row("te0", "Bài test"))]
    return du.QADataSplits(train=train, val=val, test=test,
                           report={"val_titles_source": "giả lập", "num_train": 8, "num_val": 4, "num_test": 1})


class TrainRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, config, **kwargs):
        self.calls.append({"config": config, **kwargs})
        return {"checkpoint_dir": config["reader"]["checkpoint_dir"], "best_metric": 0.61, "best_step": 3,
                "null_threshold": -1.5, "history": [{"step": 3, "f1": 0.61}], "epoch_losses": [2.0],
                "global_steps": 3, "skipped_amp_steps": 0, "peak_vram_gb": 0.0}


@pytest.fixture()
def fakes(tq, monkeypatch):
    """Thay mọi thứ cần mạng/GPU; trả các bộ ghi để test kiểm tra."""
    import src.qa.trainer as trainer_mod

    state = SimpleNamespace(train=TrainRecorder(), loaded=[], segmenter_calls=[])

    def load_splits(config):
        state.loaded.append(config["data"])
        return _splits()

    monkeypatch.setattr(tq, "load_splits", load_splits)
    monkeypatch.setattr(tq, "load_tokenizer", lambda name: FastWhitespaceTokenizer())
    monkeypatch.setattr(tq, "load_backbone_config",
                        lambda name: SimpleNamespace(model_type="xlm-roberta", max_position_embeddings=514))
    monkeypatch.setattr(trainer_mod, "train_extractive_qa", state.train)
    return state


def _args(tmp_path: Path, *extra: str, config: Path = XLMR_CONFIG) -> list[str]:
    return ["--config", str(config), "--override", "wandb.enabled=false",
            f"reader.checkpoint_dir={tmp_path / 'ckpt'}", f"experiment.output_dir={tmp_path / 'out'}",
            "model.max_len=24", "model.stride=4", *extra]


# ---------------------------------------------------------------- kiểm tra trước khi nạp dữ liệu
@pytest.mark.parametrize(
    "model_type,positions,max_len,ok",
    [("roberta", 258, 256, True), ("roberta", 258, 257, False), ("xlm-roberta", 514, 512, True),
     ("xlm-roberta", 514, 513, False), ("bert", 512, 512, True)],
)
def test_check_max_len_accounts_for_roberta_position_offset(tq, model_type, positions, max_len, ok):
    info = SimpleNamespace(model_type=model_type, max_position_embeddings=positions)
    if ok:
        tq.check_max_len(max_len, info)
    else:
        with pytest.raises(ValueError, match="max_len"):
            tq.check_max_len(max_len, info)


def test_check_segmenter_rejects_noop_segmentation(tq):
    tq.check_segmenter(None)                                       # không tách từ (XLM-R): bỏ qua
    tq.check_segmenter(lambda text: text.replace("Hà Nội", "Hà_Nội").replace("Đại học", "Đại_học"))
    with pytest.raises(RuntimeError, match="tách từ"):
        tq.check_segmenter(lambda text: text)                      # thiếu cả py_vncorenlp lẫn underthesea


def test_too_long_window_fails_before_loading_data(tq, fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(tq, "load_backbone_config",
                        lambda name: SimpleNamespace(model_type="roberta", max_position_embeddings=258))
    with pytest.raises(ValueError, match="max_len"):
        tq.main(_args(tmp_path, "model.max_len=384", config=PHOBERT_CONFIG))
    assert fakes.loaded == [] and fakes.train.calls == []


def test_noop_segmenter_fails_before_loading_data(tq, fakes, tmp_path, monkeypatch):
    from src.qa import encoding

    monkeypatch.setattr(encoding, "make_segmenter", lambda word_segment, backend="auto", vncorenlp_dir=None:
                        (lambda text: text))
    monkeypatch.setattr(tq, "load_backbone_config",
                        lambda name: SimpleNamespace(model_type="roberta", max_position_embeddings=258))
    with pytest.raises(RuntimeError, match="tách từ"):
        tq.main(_args(tmp_path, config=PHOBERT_CONFIG))
    assert fakes.loaded == [] and fakes.train.calls == []


# ---------------------------------------------------------------- luồng huấn luyện
def test_main_builds_labelled_features_and_passes_val_for_threshold(tq, fakes, tmp_path):
    assert tq.main(_args(tmp_path)) == 0
    (call,) = fakes.train.calls
    train_features, val_features = call["train_features"], call["val_features"]
    assert {f["example_id"] for f in train_features} == {f"tr{i}" for i in range(8)}
    labelled = [f for f in train_features if f["start_positions"] > 0]
    assert labelled and all(f["end_positions"] >= f["start_positions"] for f in labelled)
    assert all(len(f["input_ids"]) <= 24 for f in train_features + val_features)
    # Val nội bộ: đủ mẫu (để dò τ_null) và ngữ cảnh gốc (để cắt chuỗi đáp án).
    assert [s["qid"] for s in call["val_samples"]] == [f"va{i}" for i in range(4)]
    assert set(call["val_contexts"]) == {f"va{i}" for i in range(4)}
    assert call["val_contexts"]["va0"].startswith("Bài Bài val")
    assert isinstance(call["tokenizer"], FastWhitespaceTokenizer)
    assert Path(call["config"]["reader"]["checkpoint_dir"]) == tmp_path / "ckpt"


def test_main_writes_train_summary(tq, fakes, tmp_path):
    tq.main(_args(tmp_path))
    summary = json.loads((tmp_path / "out" / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["null_threshold"] == -1.5 and summary["best_metric"] == 0.61
    assert summary["model_name"] == "FacebookAI/xlm-roberta-base" and summary["word_segment"] is False
    assert (summary["max_len"], summary["stride"]) == (24, 4)
    assert summary["splits"]["num_val"] == 4 and summary["splits"]["used_train"] == 8
    assert summary["num_features"]["train"] == len(fakes.train.calls[0]["train_features"])
    align = summary["alignment"]
    assert align["train"]["no_answer"] == 2 and sum(align["train"].values()) == 8
    assert sum(align["val"].values()) == 4
    assert summary["training"]["history"] == [{"step": 3, "f1": 0.61}]


def test_limits_cut_train_and_val_for_smoke_runs(tq, fakes, tmp_path):
    assert tq.main(["--limit-train", "3", "--limit-val", "2", *_args(tmp_path)]) == 0
    (call,) = fakes.train.calls
    assert {f["example_id"] for f in call["train_features"]} == {"tr0", "tr1", "tr2"}
    assert [s["qid"] for s in call["val_samples"]] == ["va0", "va1"]
    summary = json.loads((tmp_path / "out" / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["used_train"] == 3 and summary["splits"]["used_val"] == 2


def test_relative_checkpoint_dir_is_resolved_from_repo_root(tq, fakes, tmp_path):
    args = _args(tmp_path)
    args[args.index(f"reader.checkpoint_dir={tmp_path / 'ckpt'}")] = "reader.checkpoint_dir=checkpoints/qa-thu"
    tq.main(args)
    assert Path(fakes.train.calls[0]["config"]["reader"]["checkpoint_dir"]) == ROOT / "checkpoints" / "qa-thu"


def test_load_splits_uses_t033_loader_with_repo_root(tq, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_loader(data_cfg, *, seed, val_ratio, root):
        seen.update(data_cfg=data_cfg, seed=seed, val_ratio=val_ratio, root=Path(root))
        return _splits()

    monkeypatch.setattr(du, "load_viquad_splits", fake_loader)
    from src.runtime import load_config

    config = load_config(PHOBERT_CONFIG)
    splits = tq.load_splits(config)
    assert len(splits.val) == 4
    assert seen["root"] == ROOT and seen["seed"] == 42 and seen["val_ratio"] == 0.10
    assert seen["data_cfg"]["wiki_val_titles_path"] == "data/splits/wiki_val_titles.txt"


@pytest.mark.parametrize("tau,edge", [(-1.5, False), (-6.0, True), (6.0, True)])
def test_summary_flags_threshold_on_grid_edge(tq, fakes, tmp_path, tau, edge, capsys, monkeypatch):
    original = fakes.train.__call__

    def with_tau(config, **kwargs):
        return {**original(config, **kwargs), "null_threshold": tau}

    import src.qa.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "train_extractive_qa", with_tau)
    tq.main(_args(tmp_path))
    summary = json.loads((tmp_path / "out" / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["null_threshold_at_grid_edge"] is edge
    assert ("mép lưới" in capsys.readouterr().out) is edge
