"""Hậu xử lý đầu ra Extractive QA: chọn span qua nhiều cửa sổ trượt và ngưỡng no-answer SQuAD 2.0 (T034).

Người sở hữu: Hà Huy Hưng

Đầu vào từ mô hình cho một lô F feature (mỗi feature là một cửa sổ trượt của một câu hỏi), độ dài L token:
    start_logits, end_logits : mảng [F, L]
    features[f]["example_id"] : qid của câu hỏi sinh ra cửa sổ f
    features[f]["offset_mapping"] : list độ dài L; phần tử i là (c_start, c_end) theo ký tự của ngữ cảnh gốc
        (chưa tách từ) nếu token i thuộc đoạn văn, và None nếu là token câu hỏi, token đặc biệt hoặc đệm.
        Token 0 là <s> (CLS), dùng làm điểm "không có đáp án". Lược đồ này do T032 (`sliding_window.py`) trả về.

Với một câu hỏi có tập cửa sổ W, s(w)_i và e(w)_j là logit start/end của token i, j trong cửa sổ w:

    s_null = min_{w ∈ W} ( s(w)_0 + e(w)_0 )
    s_best = max_{w ∈ W, (i, j) hợp lệ} ( s(w)_i + e(w)_j )
    Δ      = s_null − s_best

Cặp (i, j) hợp lệ khi: i và j đều thuộc đoạn văn (offset khác None), i ≤ j, j − i + 1 ≤ max_answer_len,
và i, j cùng nằm trong n_best_size chỉ số có logit start (tương ứng end) cao nhất của cửa sổ đó. Giới hạn
n_best_size giảm số cặp phải xét từ L² xuống n_best_size².

Quyết định: trả lời bằng span tốt nhất nếu Δ ≤ τ_null, ngược lại "không có đáp án" (chuỗi rỗng). τ_null được
dò một lần trên Val nội bộ bằng `search_null_threshold` (chọn τ trên lưới cho F1 overall cao nhất), rồi giữ
nguyên khi chạy Test. Lấy min cho s_null (thay vì điểm null của từng cửa sổ) vì cửa sổ không chứa đáp án luôn
có điểm null cao; dùng min để cửa sổ "tự tin là có đáp án" nhất quyết định.

Không có cặp hợp lệ nào (mọi token đều ngoài đoạn văn) thì text = "" và Δ = +∞, tức luôn từ chối.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.evaluation.qa_metrics import evaluate_qa

Offset = Sequence[int] | None


def _top_indices(logits: np.ndarray, n: int) -> np.ndarray:
    """Chỉ số của n logit lớn nhất, giảm dần; hòa thì chỉ số nhỏ đứng trước (sắp xếp ổn định)."""
    return np.argsort(-logits, kind="stable")[:n]


def _best_span_in_window(
    start: np.ndarray,
    end: np.ndarray,
    offsets: Sequence[Offset],
    n_best_size: int,
    max_answer_len: int,
) -> tuple[float, int, int] | None:
    """Cặp (i, j) hợp lệ có s_i + e_j lớn nhất trong một cửa sổ; trả (điểm, c_start, c_end) hoặc None."""
    best: tuple[float, int, int] | None = None
    for i in _top_indices(start, n_best_size):
        if i >= len(offsets) or offsets[i] is None:
            continue
        for j in _top_indices(end, n_best_size):
            if j >= len(offsets) or offsets[j] is None or j < i or j - i + 1 > max_answer_len:
                continue
            score = float(start[i]) + float(end[j])
            if best is None or score > best[0]:
                best = (score, int(offsets[i][0]), int(offsets[j][1]))
    return best


def postprocess_qa_predictions(
    features: Sequence[Mapping[str, Any]],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    contexts: Mapping[str, str],
    n_best_size: int = 20,
    max_answer_len: int = 40,
) -> dict[str, dict[str, Any]]:
    """Gộp logit của mọi cửa sổ về từng câu hỏi, trả span tốt nhất và Δ = s_null − s_best.

    Args:
        features: F feature, mỗi feature có `example_id` và `offset_mapping` (xem docstring module).
        start_logits, end_logits: mảng [F, L] (numpy, hoặc tensor đã `.cpu().numpy()`).
        contexts: `example_id -> ngữ cảnh gốc`, dùng để cắt chuỗi đáp án theo offset ký tự.
        n_best_size: số chỉ số start/end điểm cao nhất được xét trong mỗi cửa sổ.
        max_answer_len: số token tối đa của span.

    Returns:
        `{example_id: {"text", "delta", "start_char", "end_char", "null_score", "best_score"}}`, theo thứ tự
        xuất hiện đầu tiên của câu hỏi. Không có span hợp lệ: text = "", start/end = None, delta = +∞.
    """
    start_logits = np.asarray(start_logits, dtype=np.float64)
    end_logits = np.asarray(end_logits, dtype=np.float64)
    if start_logits.shape != end_logits.shape or start_logits.ndim != 2:
        raise ValueError(f"start/end logits phải cùng dạng [F, L], nhận {start_logits.shape} và {end_logits.shape}")
    if start_logits.shape[0] != len(features):
        raise ValueError(f"Có {len(features)} feature nhưng {start_logits.shape[0]} dòng logit")

    null_score: dict[str, float] = {}
    best: dict[str, tuple[float, int, int] | None] = {}
    for f, feature in enumerate(features):
        qid = str(feature["example_id"])
        start, end = start_logits[f], end_logits[f]
        null_score[qid] = min(null_score.get(qid, math.inf), float(start[0] + end[0]))
        span = _best_span_in_window(start, end, feature["offset_mapping"], n_best_size, max_answer_len)
        current = best.get(qid)
        if span is not None and (current is None or span[0] > current[0]):
            best[qid] = span
        else:
            best.setdefault(qid, None)

    results: dict[str, dict[str, Any]] = {}
    for qid, span in best.items():
        if span is None:
            results[qid] = {"text": "", "delta": math.inf, "start_char": None, "end_char": None,
                            "null_score": null_score[qid], "best_score": None}
            continue
        score, c_start, c_end = span
        results[qid] = {
            "text": contexts[qid][c_start:c_end],
            "delta": null_score[qid] - score,
            "start_char": c_start,
            "end_char": c_end,
            "null_score": null_score[qid],
            "best_score": score,
        }
    return results


def apply_null_threshold(predictions: Mapping[str, Mapping[str, Any]], tau: float) -> dict[str, str]:
    """`qid -> đáp án`: giữ span khi Δ ≤ τ và span khác rỗng, ngược lại chuỗi rỗng (không có đáp án)."""
    return {
        qid: str(pred["text"]) if float(pred["delta"]) <= tau and str(pred["text"]).strip() else ""
        for qid, pred in predictions.items()
    }


def search_null_threshold(
    predictions: Mapping[str, Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    grid: Sequence[float],
    metric: str = "f1",
) -> tuple[float, float]:
    """Dò τ_null trên lưới, chọn τ cho `metric` overall cao nhất (`evaluate_qa`); hòa thì lấy τ nhỏ nhất.

    Chỉ gọi trên Val nội bộ. Trả về (τ tốt nhất, điểm tương ứng trong [0, 1]).
    """
    if not grid:
        raise ValueError("Lưới ngưỡng null_threshold_grid rỗng")
    best_tau, best_score = math.nan, -math.inf
    for tau in sorted(float(t) for t in grid):
        score = evaluate_qa(apply_null_threshold(predictions, tau), samples)["overall"][metric]
        if score > best_score:
            best_tau, best_score = tau, score
    return best_tau, best_score
