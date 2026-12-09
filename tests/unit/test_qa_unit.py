"""Kiểm thử đơn vị phần mô hình và đánh giá của US2 (T075, kèm kiểm tra config T028/T029).

Người sở hữu: Hà Huy Hưng

- `src/evaluation/qa_metrics.py` (T030): chuẩn hóa đáp án, EM, F1, `evaluate_qa` tách HasAns/NoAns.
- `src/qa/postprocess.py` (T034): chọn span qua nhiều cửa sổ, Δ = s_null − s_best, ngưỡng no-answer.
  Feature giả lập theo lược đồ điểm giao của T032 (tasks.md, Phase 4): `offset_mapping` tính theo ký tự
  của ngữ cảnh gốc, `None` ở token không thuộc ngữ cảnh; token 0 là `<s>` dùng làm điểm null.
- `configs/qa_{xlmr,phobert}.yaml` (T028, T029): đủ khóa theo contracts/config-and-cli.md.

Phần dữ liệu (căn span, cửa sổ trượt, chia ViQuAD) do Nguyễn Bảo Duy kiểm thử ở `test_qa_data_unit.py`.
"""

from __future__ import annotations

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
