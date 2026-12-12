"""Kiểm thử đơn vị phần mô hình và đánh giá của US2 (T075, kèm kiểm tra config T028/T029).

Người sở hữu: Hà Huy Hưng

- `src/evaluation/qa_metrics.py` (T030): chuẩn hóa đáp án, EM, F1, `evaluate_qa` tách HasAns/NoAns.
- `src/qa/postprocess.py` (T034): chọn span qua nhiều cửa sổ, Δ = s_null − s_best, ngưỡng no-answer.
  Feature giả lập theo lược đồ điểm giao của T032 (tasks.md, Phase 4): `offset_mapping` tính theo ký tự
  của ngữ cảnh gốc, `None` ở token không thuộc ngữ cảnh; token 0 là `<s>` dùng làm điểm null.
- `configs/qa_{xlmr,phobert}.yaml` (T028, T029): đủ khóa theo contracts/config-and-cli.md.
- `src/qa/trainer.py` (T035): đọc config, đệm lô, thẩm định + dò τ_null, checkpoint an toàn, vòng lặp huấn
  luyện trên một mô hình cực nhỏ (CPU, không tải mạng).

Phần dữ liệu (căn span, cửa sổ trượt, chia ViQuAD) do Nguyễn Bảo Duy kiểm thử ở `test_qa_data_unit.py`.
"""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.runtime import load_config

ROOT = Path(__file__).resolve().parents[2]


# =============================================================== qa_metrics (T030)
@pytest.fixture(scope="module")
def qm():
    from src.evaluation import qa_metrics

    return qa_metrics


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Hà Nội", "hà nội"),
        ("  HÀ   NỘI.  ", "hà nội"),
        ("Hà_Nội", "hà nội"),  # dấu nối của tách từ PhoBERT không được tính là khác biệt
        ("\"Nghị định 97/CP\",", "nghị định 97 cp"),
        ("(số 144) đường Xuân Thủy!", "số 144 đường xuân thủy"),
        ("", ""),
    ],
)
def test_normalize_vietnamese_answer(qm, raw, expected):
    assert qm.normalize_vietnamese_answer(raw) == expected


def test_normalize_unifies_unicode_forms(qm):
    composed = unicodedata.normalize("NFC", "Thủy")
    decomposed = unicodedata.normalize("NFD", "Thủy")
    assert composed != decomposed
    assert qm.normalize_vietnamese_answer(composed) == qm.normalize_vietnamese_answer(decomposed)


@pytest.mark.parametrize(
    "text",
    ["Hà Nội [1].", "Thủ_đô (Việt Nam)!", "  A  b\tC ", "Nghị định 97/CP, ngày 10-12-1993", "Huế?"],
)
def test_normalize_matches_us3_fallback(qm, text):
    # hallucination_metrics dùng bản nội bộ khi chưa có qa_metrics; hai bản phải cho cùng kết quả
    # để số liệu US3 đã công bố không đổi khi chuyển sang qa_metrics.
    from src.evaluation.hallucination_metrics import _normalize_fallback

    assert qm.normalize_vietnamese_answer(text) == _normalize_fallback(text)


def test_exact_match_takes_max_over_ground_truths(qm):
    assert qm.compute_exact_match("hà nội.", ["Sài Gòn", "Hà Nội"]) == 1.0
    assert qm.compute_exact_match("Thủ đô Hà Nội", ["Hà Nội"]) == 0.0


def test_exact_match_no_answer_convention(qm):
    # SQuAD 2.0: câu không có đáp án đúng khi dự đoán rỗng.
    assert qm.compute_exact_match("", []) == 1.0
    assert qm.compute_exact_match("Hà Nội", []) == 0.0
    assert qm.compute_exact_match("", ["Hà Nội"]) == 0.0
    assert qm.compute_exact_match("", ["", "  "]) == 1.0


def test_f1_partial_overlap(qm):
    # pred: số 144 đường xuân thủy (5 từ); gold: 144 đường xuân thủy cầu giấy (6 từ); chung 4.
    p, r = 4 / 5, 4 / 6
    expected = 2 * p * r / (p + r)
    assert qm.compute_f1("số 144 đường Xuân Thủy", ["144 đường Xuân Thủy, Cầu Giấy"]) == pytest.approx(expected)


def test_f1_counts_repeated_tokens_once_each(qm):
    # pred "a a", gold "a": chung 1 → P = 1/2, R = 1 → F1 = 2/3.
    assert qm.compute_f1("a a", ["a"]) == pytest.approx(2 / 3)


def test_f1_max_over_ground_truths_and_empty_cases(qm):
    assert qm.compute_f1("Thủ đô là Hà Nội", ["Hà Nội", "Sài Gòn"]) == pytest.approx(4 / 7)
    assert qm.compute_f1("Huế", ["Hà Nội"]) == 0.0
    assert qm.compute_f1("", ["Hà Nội"]) == 0.0
    assert qm.compute_f1("", []) == 1.0
    assert qm.compute_f1("Hà Nội", []) == 0.0


def _samples() -> list[dict[str, Any]]:
    return [
        {"qid": "q1", "answers": ["Hà Nội"], "is_impossible": False},
        {"qid": "q2", "answers": ["số 144 đường Xuân Thủy"], "is_impossible": False},
        {"qid": "q3", "answers": [], "is_impossible": True},
        {"qid": "q4", "answers": [], "is_impossible": True},
    ]


def test_evaluate_qa_reports_three_groups(qm):
    preds = {"q1": "Hà Nội", "q2": "144 đường Xuân Thủy", "q3": "", "q4": "Huế"}
    out = qm.evaluate_qa(preds, _samples())
    assert set(out) == {"overall", "has_ans", "no_ans"}
    f1_q2 = 2 * (4 / 4) * (4 / 5) / (1 + 4 / 5)
    assert out["has_ans"]["count"] == 2
    assert out["has_ans"]["em"] == pytest.approx(0.5)
    assert out["has_ans"]["f1"] == pytest.approx((1.0 + f1_q2) / 2)
    assert out["no_ans"] == {"em": pytest.approx(0.5), "f1": pytest.approx(0.5), "count": 2}
    assert out["overall"]["count"] == 4
    assert out["overall"]["em"] == pytest.approx(2 / 4)
    assert out["overall"]["f1"] == pytest.approx((1.0 + f1_q2 + 1.0 + 0.0) / 4)


def test_evaluate_qa_missing_prediction_raises(qm):
    with pytest.raises(ValueError, match="q4"):
        qm.evaluate_qa({"q1": "Hà Nội", "q2": "", "q3": ""}, _samples())


def test_evaluate_qa_answerable_sample_without_answers_raises(qm):
    with pytest.raises(ValueError):
        qm.evaluate_qa({"x": "a"}, [{"qid": "x", "answers": [], "is_impossible": False}])


def test_evaluate_qa_empty_group_has_zero_count(qm):
    out = qm.evaluate_qa({"q1": "Hà Nội"}, _samples()[:1])
    assert out["no_ans"] == {"em": 0.0, "f1": 0.0, "count": 0}
    assert out["overall"]["count"] == 1


# =============================================================== postprocess (T034)
CONTEXT = "Hà Nội là thủ đô của Việt Nam."
# token: 0 <s> | 1 câu hỏi | 2 </s> | 3 Hà | 4 Nội | 5 là | 6 thủ | 7 đô | 8 của | 9 Việt | 10 Nam | 11 </s>
OFFSETS: list[tuple[int, int] | None] = [
    None, None, None, (0, 2), (3, 6), (7, 9), (10, 13), (14, 16), (17, 20), (21, 25), (26, 29), None,
]


@pytest.fixture(scope="module")
def pp():
    from src.qa import postprocess

    return postprocess


def _logits(n: int, values: dict[int, float]) -> np.ndarray:
    arr = np.zeros(n, dtype=np.float32)
    for i, v in values.items():
        arr[i] = v
    return arr


def _feature(example_id: str, offsets: list[tuple[int, int] | None]) -> dict[str, Any]:
    return {"example_id": example_id, "offset_mapping": offsets}


def test_offsets_fixture_matches_context():
    assert [CONTEXT[s:e] for s, e in OFFSETS[3:11]] == ["Hà", "Nội", "là", "thủ", "đô", "của", "Việt", "Nam"]


def test_best_span_skips_question_tokens_and_reversed_spans(pp):
    # start cao ở token 10, end cao ở token 3: cặp (10, 3) có end < start nên bị loại.
    start = _logits(12, {0: 1.0, 1: 10.0, 5: 5.0, 10: 8.0})
    end = _logits(12, {0: 1.0, 1: 10.0, 3: 8.0, 6: 5.0})
    out = pp.postprocess_qa_predictions(
        [_feature("q1", OFFSETS)], np.stack([start]), np.stack([end]), {"q1": CONTEXT},
        n_best_size=20, max_answer_len=40,
    )
    pred = out["q1"]
    # (1,1) = 20 điểm nhưng là token câu hỏi; (10,3), (10,6), (5,3) ngược chiều. Tốt nhất hợp lệ: (5,6) = 10.
    assert pred["text"] == "là thủ"
    assert (pred["start_char"], pred["end_char"]) == (7, 13)
    assert pred["delta"] == pytest.approx(2.0 - 10.0)


def test_max_answer_len_limits_span_length(pp):
    start = _logits(12, {3: 5.0})
    end = _logits(12, {4: 2.0, 10: 6.0})
    args = ([_feature("q1", OFFSETS)], np.stack([start]), np.stack([end]), {"q1": CONTEXT})
    long = pp.postprocess_qa_predictions(*args, n_best_size=20, max_answer_len=40)["q1"]
    short = pp.postprocess_qa_predictions(*args, n_best_size=20, max_answer_len=3)["q1"]
    assert long["text"] == "Hà Nội là thủ đô của Việt Nam"
    assert short["text"] == "Hà Nội"


def test_spans_are_aggregated_across_windows(pp):
    # Ví dụ q1 bị cắt làm 2 cửa sổ chồng lấp; ví dụ q2 nằm gọn trong 1 cửa sổ.
    win_a = OFFSETS[:8] + [None] * 4                       # Hà .. đô
    win_b = [None, None, None, None, None, (14, 16), (17, 20), (21, 25), (26, 29), None, None, None]
    features = [_feature("q1", win_a), _feature("q2", OFFSETS), _feature("q1", win_b)]
    start = np.stack([
        _logits(12, {0: 1.5, 3: 3.0}),      # q1 cửa sổ A: "Hà" .. ; null = 3
        _logits(12, {0: 0.0, 6: 2.0}),      # q2
        _logits(12, {0: 0.5, 7: 4.5}),      # q1 cửa sổ B: "Việt" .. ; null = 1
    ])
    end = np.stack([
        _logits(12, {0: 1.5, 4: 3.0}),
        _logits(12, {0: 0.0, 7: 2.0}),
        _logits(12, {0: 0.5, 8: 4.5}),
    ])
    contexts = {"q1": CONTEXT, "q2": CONTEXT}
    out = pp.postprocess_qa_predictions(features, start, end, contexts, n_best_size=20, max_answer_len=40)
    assert set(out) == {"q1", "q2"}
    assert out["q1"]["text"] == "Việt Nam"
    assert out["q1"]["delta"] == pytest.approx(min(3.0, 1.0) - 9.0)
    assert out["q2"]["text"] == "thủ đô"
    assert out["q2"]["delta"] == pytest.approx(0.0 - 4.0)


def test_no_valid_span_gives_empty_text_and_infinite_delta(pp):
    offsets = [None] * 12
    out = pp.postprocess_qa_predictions(
        [_feature("q1", offsets)], np.zeros((1, 12)), np.zeros((1, 12)), {"q1": CONTEXT},
        n_best_size=20, max_answer_len=40,
    )
    assert out["q1"]["text"] == ""
    assert math.isinf(out["q1"]["delta"]) and out["q1"]["delta"] > 0


def test_n_best_size_limits_candidates(pp):
    # Chỉ xét n_best_size chỉ số start/end có logit cao nhất (như SQuAD 2.0 gốc).
    start = _logits(12, {1: 9.0, 3: 1.0})
    end = _logits(12, {1: 9.0, 4: 1.0})
    args = ([_feature("q1", OFFSETS)], np.stack([start]), np.stack([end]), {"q1": CONTEXT})
    assert pp.postprocess_qa_predictions(*args, n_best_size=1, max_answer_len=40)["q1"]["text"] == ""
    assert pp.postprocess_qa_predictions(*args, n_best_size=20, max_answer_len=40)["q1"]["text"] == "Hà Nội"


def test_logits_and_features_count_mismatch_raises(pp):
    with pytest.raises(ValueError):
        pp.postprocess_qa_predictions(
            [_feature("q1", OFFSETS)], np.zeros((2, 12)), np.zeros((2, 12)), {"q1": CONTEXT},
            n_best_size=20, max_answer_len=40,
        )


def test_apply_null_threshold(pp):
    preds = {
        "a": {"text": "Hà Nội", "delta": -1.0},
        "b": {"text": "Huế", "delta": 0.5},
        "c": {"text": "Đà Nẵng", "delta": 0.5000001},
        "d": {"text": "", "delta": math.inf},
    }
    assert pp.apply_null_threshold(preds, 0.5) == {"a": "Hà Nội", "b": "Huế", "c": "", "d": ""}
    assert pp.apply_null_threshold(preds, 100.0)["d"] == ""


def test_search_null_threshold_picks_best_f1_and_smallest_tie(pp):
    preds = {
        "q1": {"text": "Hà Nội", "delta": -2.0},
        "q2": {"text": "Huế", "delta": 1.0},
        "q3": {"text": "Đà Nẵng", "delta": 3.0},
    }
    samples = [
        {"qid": "q1", "answers": ["Hà Nội"], "is_impossible": False},
        {"qid": "q2", "answers": [], "is_impossible": True},
        {"qid": "q3", "answers": ["Đà Nẵng"], "is_impossible": False},
    ]
    # τ = -5: 1/3; τ = 0: 2/3; τ = 2: 1/3; τ = 5: 2/3 → hòa giữa 0 và 5, chọn τ nhỏ hơn.
    tau, score = pp.search_null_threshold(preds, samples, grid=[5.0, 2.0, -5.0, 0.0])
    assert tau == 0.0
    assert score == pytest.approx(2 / 3)


def test_search_null_threshold_rejects_empty_grid(pp):
    with pytest.raises(ValueError):
        pp.search_null_threshold({}, [], grid=[])


# =============================================================== configs (T028, T029)
REQUIRED_KEYS = ("model_name", "word_segment", "max_len", "stride", "n_best_size", "max_answer_len", "null_threshold_grid")


@pytest.mark.parametrize(
    "name,model,segment,max_len,stride",
    [
        ("qa_xlmr", "FacebookAI/xlm-roberta-base", False, 384, 128),
        ("qa_phobert", "vinai/phobert-base-v2", True, 256, 64),
    ],
)
def test_qa_configs_follow_contract(name, model, segment, max_len, stride):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    model_cfg = cfg["model"]
    for key in REQUIRED_KEYS:
        assert key in model_cfg, key
    assert model_cfg["model_name"] == model
    assert model_cfg["word_segment"] is segment
    assert (model_cfg["max_len"], model_cfg["stride"]) == (max_len, stride)
    assert 0 < model_cfg["stride"] < model_cfg["max_len"]
    grid = model_cfg["null_threshold_grid"]
    assert len(grid) >= 3 and grid == sorted(grid)
    assert isinstance(cfg["experiment"]["seed"], int)
    assert cfg["training"]["fp16"] is True
    assert cfg["data"]["wiki_val_titles_path"] == "data/splits/wiki_val_titles.txt"


def test_phobert_config_fits_position_embeddings():
    cfg = load_config(ROOT / "configs" / "qa_phobert.yaml")["model"]
    assert cfg["max_len"] <= 256  # max_position_embeddings = 258 (gồm 2 vị trí đệm)
    assert cfg["segmenter"] in {"py_vncorenlp", "underthesea", "auto"}


def test_qa_config_override_works():
    cfg = load_config(ROOT / "configs" / "qa_xlmr.yaml", overrides=["model.max_len=256", "model.stride=64"])
    assert (cfg["model"]["max_len"], cfg["model"]["stride"]) == (256, 64)


# =============================================================== trainer (T035)
# Phần thuần (config, đệm lô, ghép logit, thẩm định, checkpoint) chạy không cần torch. Vòng lặp huấn luyện
# dùng một BertForQuestionAnswering cực nhỏ khởi tạo ngẫu nhiên từ config (không tải mạng), chạy trên CPU.
@pytest.fixture(scope="module")
def tr():
    from src.qa import trainer

    return trainer


@pytest.mark.parametrize("name", ["qa_xlmr", "qa_phobert"])
def test_training_config_reads_yaml(tr, name):
    raw = load_config(ROOT / "configs" / f"{name}.yaml")
    cfg = tr.QATrainingConfig.from_config(raw)
    assert cfg.model_name == raw["model"]["model_name"]
    assert (cfg.max_len, cfg.stride) == (raw["model"]["max_len"], raw["model"]["stride"])
    assert cfg.train_batch_size == raw["training"]["per_device_train_batch_size"]
    assert cfg.grad_accum == raw["training"]["gradient_accumulation_steps"]
    assert cfg.null_threshold_grid == tuple(float(t) for t in raw["model"]["null_threshold_grid"])
    assert cfg.seed == 42 and cfg.fp16 is True and cfg.metric_for_best_model == "f1"
    assert cfg.checkpoint_dir == Path(raw["reader"]["checkpoint_dir"])


@pytest.mark.parametrize(
    "override",
    [
        "training.per_device_train_batch_size=0",
        "training.gradient_accumulation_steps=0",
        "training.num_train_epochs=0",
        "training.eval_steps=0",
        "training.metric_for_best_model=loss",
        "model.null_threshold_grid=[]",
    ],
)
def test_training_config_rejects_invalid_values(tr, override):
    raw = load_config(ROOT / "configs" / "qa_xlmr.yaml", overrides=[override])
    with pytest.raises(ValueError):
        tr.QATrainingConfig.from_config(raw)


def test_pad_feature_batch_pads_to_longest(tr):
    features = [
        {"input_ids": [0, 5, 6, 2], "attention_mask": [1, 1, 1, 1], "start_positions": 1, "end_positions": 2},
        {"input_ids": [0, 7, 2], "attention_mask": [1, 1, 1], "start_positions": 0, "end_positions": 0},
    ]
    batch = tr.pad_feature_batch(features, [1, 0], pad_token_id=9)
    assert batch["input_ids"] == [[0, 7, 2, 9], [0, 5, 6, 2]]
    assert batch["attention_mask"] == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert batch["start_positions"] == [0, 1] and batch["end_positions"] == [0, 2]
    no_labels = tr.pad_feature_batch(features, [0], pad_token_id=9, with_labels=False)
    assert set(no_labels) == {"input_ids", "attention_mask"}


def test_pad_feature_batch_requires_labels_for_training(tr):
    with pytest.raises(KeyError):
        tr.pad_feature_batch([{"input_ids": [0, 2], "attention_mask": [1, 1]}], [0], pad_token_id=1)


def test_stack_ragged_logits_fills_missing_positions(tr):
    out = tr.stack_ragged_logits([np.array([[1.0, 2.0]]), np.array([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])])
    assert out.shape == (3, 3)
    assert out[0, :2].tolist() == [1.0, 2.0] and out[0, 2] == tr.LOGIT_PAD_VALUE
    assert out[2].tolist() == [6.0, 7.0, 8.0]


def test_evaluate_span_logits_tunes_threshold(tr):
    # q1 có đáp án "Hà Nội" (token 3..4); q2 không có đáp án nhưng span tốt nhất vẫn có điểm cao.
    features = [_feature("q1", OFFSETS), _feature("q2", OFFSETS)]
    start = np.stack([_logits(len(OFFSETS), {0: 1.0, 3: 6.0}), _logits(len(OFFSETS), {0: 5.0, 5: 3.0})])
    end = np.stack([_logits(len(OFFSETS), {0: 1.0, 4: 6.0}), _logits(len(OFFSETS), {0: 5.0, 5: 3.0})])
    samples = [
        {"qid": "q1", "answers": ["Hà Nội"], "is_impossible": False},
        {"qid": "q2", "answers": [], "is_impossible": True},
    ]
    report = tr.evaluate_span_logits(
        features, start, end, contexts={"q1": CONTEXT, "q2": CONTEXT}, samples=samples,
        grid=[-12.0, 0.0, 12.0], n_best_size=20, max_answer_len=40,
    )
    # Δ(q1) = 2 − 12 = −10 phải được trả lời, Δ(q2) = 10 − 6 = 4 phải bị từ chối: chỉ τ = 0 làm được cả hai.
    assert report["null_threshold"] == 0.0
    assert report["f1"] == report["em"] == 1.0
    assert report["has_ans_f1"] == 1.0 and report["no_ans_f1"] == 1.0
    assert report["count"] == 2


class _FakeModel:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def save_pretrained(self, path):
        if self.fail:
            raise OSError("đĩa đầy")
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "config.json").write_text("{}", encoding="utf-8")
        (Path(path) / "model.safetensors").write_bytes(b"0")


class _FakeTokenizer:
    pad_token_id = 0

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _meta(tau: float = -1.5) -> dict[str, Any]:
    return {"model_name": "m", "word_segment": False, "max_len": 384, "stride": 128,
            "n_best_size": 20, "max_answer_len": 40, "null_threshold": tau}


def test_save_and_load_qa_checkpoint(tr, tmp_path):
    ckpt = tmp_path / "qa"
    tr.save_qa_checkpoint(ckpt, model=_FakeModel(), tokenizer=_FakeTokenizer(), meta=_meta(-1.5))
    assert (ckpt / "config.json").is_file() and (ckpt / "tokenizer_config.json").is_file()
    assert tr.load_qa_meta(ckpt)["null_threshold"] == -1.5
    # Lưu đè bằng checkpoint tốt hơn: thay thế trọn vẹn, không để lại thư mục tạm.
    tr.save_qa_checkpoint(ckpt, model=_FakeModel(), tokenizer=_FakeTokenizer(), meta=_meta(0.5))
    assert tr.load_qa_meta(ckpt)["null_threshold"] == 0.5
    assert [p.name for p in tmp_path.iterdir()] == ["qa"]


def test_failed_save_keeps_previous_checkpoint(tr, tmp_path):
    ckpt = tmp_path / "qa"
    tr.save_qa_checkpoint(ckpt, model=_FakeModel(), tokenizer=_FakeTokenizer(), meta=_meta(-1.5))
    with pytest.raises(OSError):
        tr.save_qa_checkpoint(ckpt, model=_FakeModel(fail=True), tokenizer=_FakeTokenizer(), meta=_meta(0.5))
    assert tr.load_qa_meta(ckpt)["null_threshold"] == -1.5
    assert [p.name for p in tmp_path.iterdir()] == ["qa"]


def test_save_rejects_incomplete_meta(tr, tmp_path):
    meta = _meta()
    del meta["null_threshold"]
    with pytest.raises(ValueError):
        tr.save_qa_checkpoint(tmp_path / "qa", model=_FakeModel(), tokenizer=_FakeTokenizer(), meta=meta)
    assert not (tmp_path / "qa").exists()


def test_load_qa_meta_errors(tr, tmp_path):
    with pytest.raises(FileNotFoundError):
        tr.load_qa_meta(tmp_path / "khong_co")
    (tmp_path / "qa").mkdir()
    (tmp_path / "qa" / tr.QA_META_FILENAME).write_text('{"model_name": "m"}', encoding="utf-8")
    with pytest.raises(ValueError):
        tr.load_qa_meta(tmp_path / "qa")


# ------------------------------------------------ vòng lặp huấn luyện trên mô hình cực nhỏ
CLS, SEP, PAD, START_MARK, END_MARK = 1, 2, 0, 7, 8


def _toy_example(qid: str, rng: np.random.Generator, answerable: bool) -> tuple[dict, str, dict]:
    """Một cửa sổ: <s> q q </s> c1..c8 </s>. Đáp án là đoạn từ token 7 tới token 8 (vị trí ngẫu nhiên)."""
    ctx_ids = [int(t) for t in rng.integers(10, 30, size=8)]
    if answerable:
        i = int(rng.integers(0, 6))
        j = int(rng.integers(i + 1, 8))
        ctx_ids[i], ctx_ids[j] = START_MARK, END_MARK
    words = [f"t{t}" for t in ctx_ids]
    context = " ".join(words)
    offsets, pos = [], 0
    for w in words:
        offsets.append((pos, pos + len(w)))
        pos += len(w) + 1
    input_ids = [CLS, int(rng.integers(10, 30)), int(rng.integers(10, 30)), SEP, *ctx_ids, SEP]
    offset_mapping = [None, None, None, None, *offsets, None]
    if answerable:
        s, e = 4 + i, 4 + j
        answer = context[offsets[i][0]:offsets[j][1]]
    else:
        s = e = 0
        answer = ""
    feature = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "offset_mapping": offset_mapping,
               "example_id": qid, "start_positions": s, "end_positions": e}
    sample = {"qid": qid, "answers": [answer] if answer else [], "is_impossible": not answerable}
    return feature, context, sample


def _toy_data(n: int, seed: int, prefix: str):
    rng = np.random.default_rng(seed)
    feats, contexts, samples = [], {}, []
    for k in range(n):
        f, c, s = _toy_example(f"{prefix}{k}", rng, answerable=k % 4 != 0)
        feats.append(f)
        contexts[f["example_id"]] = c
        samples.append(s)
    return feats, contexts, samples


def _toy_config(tmp_path: Path, **training) -> dict[str, Any]:
    cfg = load_config(ROOT / "configs" / "qa_xlmr.yaml")
    cfg["wandb"]["enabled"] = False
    cfg["experiment"]["seed"] = 0
    cfg["reader"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg["training"].update({"learning_rate": 5e-3, "num_train_epochs": 12, "per_device_train_batch_size": 8,
                            "per_device_eval_batch_size": 16, "gradient_accumulation_steps": 1,
                            "warmup_ratio": 0.0, "weight_decay": 0.0, "eval_steps": 1000, **training})
    return cfg


def _tiny_model(seed: int = 0):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.BertConfig(vocab_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=64, max_position_embeddings=32, pad_token_id=PAD)
    return transformers.BertForQuestionAnswering(config)


def test_training_learns_toy_task_and_saves_best(tr, tmp_path):
    model = _tiny_model()
    train = _toy_data(64, seed=1, prefix="tr")
    val = _toy_data(16, seed=2, prefix="va")
    summary = tr.train_extractive_qa(
        _toy_config(tmp_path), train_features=train[0], val_features=val[0], val_contexts=val[1],
        val_samples=val[2], model=model, tokenizer=_FakeTokenizer(),
    )
    losses = summary["epoch_losses"]
    assert len(losses) == 12 and losses[-1] < 0.5 * losses[0]
    assert summary["best_metric"] >= 0.9
    assert summary["best_metric"] == max(h["f1"] for h in summary["history"])

    meta = tr.load_qa_meta(tmp_path / "ckpt")
    assert meta["null_threshold"] == summary["null_threshold"]
    assert meta["best_metric"] == summary["best_metric"] and meta["global_step"] == summary["best_step"]
    from transformers import AutoModelForQuestionAnswering

    reloaded = AutoModelForQuestionAnswering.from_pretrained(tmp_path / "ckpt")
    assert reloaded.config.hidden_size == 32


def test_training_evaluates_every_eval_steps_and_each_epoch(tr, tmp_path):
    # 64 feature, lô 8, tích lũy 2 → 4 bước cập nhật mỗi epoch; eval_steps=3 → thẩm định ở bước 3, 4, 6, 8.
    train = _toy_data(64, seed=1, prefix="tr")
    val = _toy_data(8, seed=2, prefix="va")
    summary = tr.train_extractive_qa(
        _toy_config(tmp_path, num_train_epochs=2, gradient_accumulation_steps=2, eval_steps=3),
        train_features=train[0], val_features=val[0], val_contexts=val[1], val_samples=val[2],
        model=_tiny_model(), tokenizer=_FakeTokenizer(),
    )
    assert [h["step"] for h in summary["history"]] == [3, 4, 6, 8]
    assert summary["global_steps"] == 8


def test_training_is_reproducible_with_same_seed(tr, tmp_path):
    train = _toy_data(32, seed=1, prefix="tr")
    val = _toy_data(8, seed=2, prefix="va")
    runs = []
    for k in range(2):
        cfg = _toy_config(tmp_path / str(k), num_train_epochs=2)
        runs.append(tr.train_extractive_qa(cfg, train_features=train[0], val_features=val[0], val_contexts=val[1],
                                           val_samples=val[2], model=_tiny_model(), tokenizer=_FakeTokenizer()))
    assert runs[0]["epoch_losses"] == runs[1]["epoch_losses"]
    assert runs[0]["history"] == runs[1]["history"]


def test_training_rejects_val_sample_without_features(tr, tmp_path):
    train = _toy_data(8, seed=1, prefix="tr")
    val = _toy_data(4, seed=2, prefix="va")
    with pytest.raises(ValueError):
        tr.train_extractive_qa(
            _toy_config(tmp_path), train_features=train[0], val_features=val[0][:2], val_contexts=val[1],
            val_samples=val[2], model=_tiny_model(), tokenizer=_FakeTokenizer(),
        )


# =============================================================== reader từ checkpoint (T038)
# `make_span_predictor(featurize, predict_logits, n_best_size=, max_answer_len=)` ghép cửa sổ trượt, mô hình và
# hậu xử lý thành `span_predictor(question, texts)` cho `ExtractiveReader`:
#   featurize(question, context, example_id) -> list feature (lược đồ T032, ít nhất example_id và offset_mapping)
#   predict_logits(features) -> (start_logits, end_logits), mảng [F, L]
# Mỗi đoạn nhận example_id riêng theo vị trí, nên hai đoạn trùng nội dung vẫn cho hai kết quả.
CONTEXT2 = "Sông Hồng dài."
OFFSETS2: list[tuple[int, int] | None] = [None, None, None, (0, 4), (5, 9), (10, 14)] + [None] * 6


def _window_logits(context: str) -> tuple[np.ndarray, np.ndarray]:
    if context == CONTEXT:   # span "Hà Nội" (token 3..4) chắc chắn: s_best = 5 + 5, s_null = 0.5 + 0.5
        return _logits(12, {0: 0.5, 3: 5.0}), _logits(12, {0: 0.5, 3: 1.0, 4: 5.0})
    return _logits(12, {0: 4.0, 3: 1.0}), _logits(12, {0: 4.0, 3: 1.0})   # null mạnh: s_null = 8, s_best = 2


class _FakeWindowing:
    """Cửa sổ trượt và mô hình giả: mỗi đoạn một cửa sổ 12 token, logit theo nội dung đoạn."""

    def __init__(self, empty_for: frozenset[str] = frozenset()):
        self.empty_for = empty_for
        self.featurize_calls: list[tuple[str, str, str]] = []
        self.logit_calls: list[list[str]] = []

    def featurize(self, question: str, context: str, example_id: str) -> list[dict[str, Any]]:
        self.featurize_calls.append((question, context, example_id))
        if context in self.empty_for:
            return []
        feature = _feature(example_id, OFFSETS if context == CONTEXT else OFFSETS2)
        feature["context"] = context
        return [feature]

    def predict_logits(self, features):
        self.logit_calls.append([str(f["example_id"]) for f in features])
        pairs = [_window_logits(f["context"]) for f in features]
        return np.stack([s for s, _ in pairs]), np.stack([e for _, e in pairs])


@pytest.fixture(scope="module")
def rd():
    from src.qa import reader

    return reader


def _predictor(rd, windowing: _FakeWindowing, **kwargs):
    kwargs = {"n_best_size": 20, "max_answer_len": 40, **kwargs}
    return rd.make_span_predictor(windowing.featurize, windowing.predict_logits, **kwargs)


def test_span_predictor_returns_best_span_and_delta_per_text_in_order(rd):
    windowing = _FakeWindowing()
    out = _predictor(rd, windowing)("Thủ đô?", [CONTEXT, CONTEXT2])
    assert [r["text"] for r in out] == ["Hà Nội", "Sông"]
    assert out[0]["delta"] == pytest.approx(1.0 - 10.0)
    assert out[1]["delta"] == pytest.approx(8.0 - 2.0)
    # Một lần gọi mô hình cho mọi cửa sổ của mọi đoạn.
    assert len(windowing.logit_calls) == 1 and len(windowing.logit_calls[0]) == 2


def test_span_predictor_keeps_duplicate_texts_apart(rd):
    windowing = _FakeWindowing()
    out = _predictor(rd, windowing)("Thủ đô?", [CONTEXT2, CONTEXT, CONTEXT])
    assert [r["text"] for r in out] == ["Sông", "Hà Nội", "Hà Nội"]
    ids = [example_id for _, _, example_id in windowing.featurize_calls]
    assert len(set(ids)) == 3


def test_span_predictor_respects_max_answer_len(rd):
    out = _predictor(rd, _FakeWindowing(), max_answer_len=1)("Thủ đô?", [CONTEXT])
    assert out[0]["text"] == "Hà"


def test_span_predictor_text_without_windows_is_refused(rd):
    windowing = _FakeWindowing(empty_for=frozenset({CONTEXT2}))
    out = _predictor(rd, windowing)("Thủ đô?", [CONTEXT2, CONTEXT])
    assert out[0] == {"text": "", "delta": math.inf}
    assert out[1]["text"] == "Hà Nội"


def test_span_predictor_skips_model_when_nothing_to_read(rd):
    windowing = _FakeWindowing(empty_for=frozenset({CONTEXT}))
    predict = _predictor(rd, windowing)
    assert predict("Thủ đô?", []) == []
    assert predict("Thủ đô?", [CONTEXT]) == [{"text": "", "delta": math.inf}]
    assert windowing.logit_calls == []


def _write_meta(path: Path, **overrides) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    meta = {**_meta(-1.5), **overrides}
    (path / "qa_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


class _BuildRecorder:
    def __init__(self, spans: list[tuple[str, float]] | None = None):
        self.spans = spans or [("Hà Nội", -3.0)]
        self.calls: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []

    def __call__(self, checkpoint_dir, meta, **kwargs):
        self.calls.append((Path(checkpoint_dir), dict(meta), kwargs))

        def predict(question, texts):
            return [{"text": t, "delta": d} for (t, d), _ in zip(self.spans, texts)]

        return predict


def test_from_pretrained_reads_tau_and_window_from_meta(rd, tmp_path, monkeypatch):
    ckpt = _write_meta(tmp_path / "qa")
    build = _BuildRecorder()
    monkeypatch.setattr(rd, "build_span_predictor", build)
    reader = rd.ExtractiveReader.from_pretrained(ckpt, refusal_text="Không biết.")
    assert reader.null_threshold == -1.5
    assert reader.refusal_text == "Không biết."
    (path, meta, _), = build.calls
    assert path == ckpt and meta["max_len"] == 384 and meta["stride"] == 128
    contexts = [{"id": "c1", "text": CONTEXT}]
    assert reader.answer("Thủ đô?", contexts) == {"answer": "Hà Nội", "cited_ids": ["c1"]}


def test_from_pretrained_overrides_tau_and_window(rd, tmp_path, monkeypatch):
    ckpt = _write_meta(tmp_path / "qa")
    build = _BuildRecorder(spans=[("Hà Nội", -3.0)])
    monkeypatch.setattr(rd, "build_span_predictor", build)
    reader = rd.ExtractiveReader.from_pretrained(ckpt, null_threshold=-5.0, max_len=192, stride=48, batch_size=8)
    assert reader.null_threshold == -5.0
    (_, meta, kwargs), = build.calls
    assert (meta["max_len"], meta["stride"]) == (192, 48)
    assert meta["n_best_size"] == 20 and meta["word_segment"] is False      # các khóa khác giữ nguyên
    assert kwargs.get("batch_size") == 8
    # Δ = −3 > τ = −5: từ chối.
    assert reader.answer("Thủ đô?", [{"id": "c1", "text": CONTEXT}])["cited_ids"] == []


def test_from_pretrained_rejects_bad_window_before_loading(rd, tmp_path, monkeypatch):
    ckpt = _write_meta(tmp_path / "qa")
    build = _BuildRecorder()
    monkeypatch.setattr(rd, "build_span_predictor", build)
    with pytest.raises(ValueError):
        rd.ExtractiveReader.from_pretrained(ckpt, max_len=128, stride=128)
    assert build.calls == []


def test_from_pretrained_missing_or_incomplete_meta(rd, tmp_path, monkeypatch):
    build = _BuildRecorder()
    monkeypatch.setattr(rd, "build_span_predictor", build)
    with pytest.raises(FileNotFoundError, match="qa_meta.json"):
        rd.ExtractiveReader.from_pretrained(tmp_path / "khong_co")
    ckpt = tmp_path / "thieu"
    ckpt.mkdir()
    (ckpt / "qa_meta.json").write_text(json.dumps({"model_name": "m"}), encoding="utf-8")
    with pytest.raises(ValueError, match="null_threshold"):
        rd.ExtractiveReader.from_pretrained(ckpt)
    assert build.calls == []


# =============================================================== reader dựng từ checkpoint: cửa sổ trượt (T038)
# `_windowing_factory` nối reader với cửa sổ trượt của T032: từ tokenizer và `qa_meta.json` dựng hàm
# `featurize(question, context, example_id)` cho bước suy luận. Bộ mã hóa giả: mỗi từ là một token.
import re  # noqa: E402

LONG_TEXT = " ".join(f"từ{i}" for i in range(20))


class _FastWhitespaceTokenizer:
    """Tokenizer "nhanh" giả: mỗi từ cách nhau bằng khoảng trắng là một token, có offset ký tự."""

    is_fast = True
    cls_token_id = 0
    sep_token_id = 2

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        self.texts.append(text)
        matches = list(re.finditer(r"\S+", text))
        return {"input_ids": [1000 + i for i in range(len(matches))],
                "offset_mapping": [(m.start(), m.end()) for m in matches]}


def _inference_meta(**overrides) -> dict[str, Any]:
    return {"model_name": "m", "word_segment": False, "segmenter": None, "max_len": 12, "stride": 2,
            "n_best_size": 20, "max_answer_len": 40, "null_threshold": 0.0, **overrides}


def test_windowing_factory_builds_inference_windows_from_meta(rd):
    from src.qa.sliding_window import FEATURE_KEYS

    featurize = rd._windowing_factory()(_FastWhitespaceTokenizer(), _inference_meta())
    features = featurize("câu hỏi mẫu", LONG_TEXT, "7")
    # sức chứa = 12 − 3 token câu hỏi − 4 token đặc biệt = 5; bước 5 − 2 = 3 → cửa sổ bắt đầu ở 0, 3, ..., 15
    assert len(features) == 6
    for f in features:
        assert set(FEATURE_KEYS) <= set(f)
        assert f["example_id"] == "7" and len(f["input_ids"]) <= 12
        assert (f["start_positions"], f["end_positions"]) == (0, 0)      # suy luận: không có nhãn
        spans = [LONG_TEXT[a:b] for a, b in (o for o in f["offset_mapping"] if o is not None)]
        assert spans and all(re.fullmatch(r"từ\d+", s) for s in spans)
    assert features[0]["offset_mapping"][:6] == [None] * 6               # <s> + 3 token câu hỏi + </s></s>


def test_windowing_factory_respects_question_max_len_and_window_override(rd):
    make = rd._windowing_factory()
    short_q = make(_FastWhitespaceTokenizer(), _inference_meta(question_max_len=1))("a b c d e", LONG_TEXT, "0")
    assert short_q[0]["offset_mapping"][:4] == [None] * 4 and short_q[0]["offset_mapping"][4] is not None
    wide = make(_FastWhitespaceTokenizer(), _inference_meta(max_len=40, stride=4))("câu hỏi", LONG_TEXT, "0")
    assert len(wide) == 1


def test_windowing_factory_uses_segmenter_from_meta_and_maps_back_to_raw(rd, monkeypatch):
    from src.qa import encoding

    calls: list[tuple] = []

    def fake_make_segmenter(word_segment, backend="auto", vncorenlp_dir=None):
        calls.append((word_segment, backend, vncorenlp_dir))
        return (lambda text: text.replace("Hà Nội", "Hà_Nội")) if word_segment else None

    monkeypatch.setattr(encoding, "make_segmenter", fake_make_segmenter)
    meta = _inference_meta(word_segment=True, segmenter="underthesea", vncorenlp_dir="/vncorenlp", max_len=32)
    featurize = rd._windowing_factory()(_FastWhitespaceTokenizer(), meta)
    context = "Thủ đô là Hà Nội ."
    (feature,) = featurize("Thủ đô ở đâu ?", context, "0")
    assert calls == [(True, "underthesea", "/vncorenlp")]
    spans = [context[a:b] for a, b in (o for o in feature["offset_mapping"] if o is not None)]
    assert "Hà Nội" in spans                         # token "Hà_Nội" ánh xạ về chuỗi gốc chưa tách từ


def test_windowing_factory_encodes_each_context_once(rd):
    tokenizer = _FastWhitespaceTokenizer()
    featurize = rd._windowing_factory()(tokenizer, _inference_meta())
    featurize("câu một", LONG_TEXT, "0")
    featurize("câu hai", LONG_TEXT, "0")
    assert tokenizer.texts.count(LONG_TEXT) == 1     # nhiều câu hỏi cùng đoạn văn: mã hóa đoạn một lần


def test_span_predictor_from_factory_returns_raw_text_span(rd):
    featurize = rd._windowing_factory()(_FastWhitespaceTokenizer(), _inference_meta(max_len=32))
    context = "Thủ đô của Việt Nam là Hà Nội ."

    def predict_logits(features):
        width = max(len(f["input_ids"]) for f in features)
        start, end = np.zeros((len(features), width)), np.zeros((len(features), width))
        for row, f in enumerate(features):
            for i, off in enumerate(f["offset_mapping"]):
                word = context[off[0]:off[1]] if off else None
                start[row, i] = 6.0 if word == "Hà" else 0.0
                end[row, i] = 6.0 if word == "Nội" else 0.0
        return start, end

    predictor = rd.make_span_predictor(featurize, predict_logits, n_best_size=20, max_answer_len=40)
    (out,) = predictor("Thủ đô của Việt Nam là gì ?", [context])
    assert out["text"] == "Hà Nội" and out["delta"] == pytest.approx(-12.0)


def test_training_config_reads_question_max_len_and_vncorenlp_dir(tr):
    raw = load_config(ROOT / "configs" / "qa_phobert.yaml")
    cfg = tr.QATrainingConfig.from_config(raw)
    assert cfg.question_max_len == raw["model"]["question_max_len"]
    assert cfg.vncorenlp_dir == raw["model"]["vncorenlp_dir"]
    raw["model"].pop("question_max_len")
    assert tr.QATrainingConfig.from_config(raw).question_max_len == 64


def test_saved_meta_keeps_inference_window_settings(tr, tmp_path):
    model = _tiny_model()
    train = _toy_data(16, seed=1, prefix="tr")
    val = _toy_data(8, seed=2, prefix="va")
    cfg = _toy_config(tmp_path, num_train_epochs=1)
    cfg["model"]["question_max_len"] = 48
    tr.train_extractive_qa(cfg, train_features=train[0], val_features=val[0], val_contexts=val[1],
                           val_samples=val[2], model=model, tokenizer=_FakeTokenizer())
    meta = tr.load_qa_meta(tmp_path / "ckpt")
    assert meta["question_max_len"] == 48 and "vncorenlp_dir" in meta and "segmenter" in meta


def test_windowing_factory_rejects_noop_segmenter_for_segmented_checkpoint(rd, monkeypatch):
    from src.qa import encoding

    monkeypatch.setattr(encoding, "make_segmenter", lambda word_segment, backend="auto", vncorenlp_dir=None:
                        (lambda text: text))
    with pytest.raises(RuntimeError, match="tách từ"):
        rd._windowing_factory()(_FastWhitespaceTokenizer(), _inference_meta(word_segment=True))
