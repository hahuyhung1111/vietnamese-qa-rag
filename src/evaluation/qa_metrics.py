"""Độ đo đọc hiểu trích xuất: chuẩn hóa đáp án tiếng Việt, Exact Match và F1 theo SQuAD 2.0 (T030).

Người sở hữu: Hà Huy Hưng

Ký hiệu: `norm(s)` là chuỗi sau chuẩn hóa, `tok(s) = norm(s).split()` là túi từ (multiset) theo khoảng trắng.
Với một câu hỏi có tập đáp án chuẩn G (có thể nhiều đáp án do nhiều người gán nhãn):

    EM(p, G) = max_{g ∈ G} 1[norm(p) = norm(g)]

    F1(p, g) = 2 · P · R / (P + R),   P = |tok(p) ∩ tok(g)| / |tok(p)|,   R = |tok(p) ∩ tok(g)| / |tok(g)|
    F1(p, G) = max_{g ∈ G} F1(p, g)

trong đó ∩ là giao multiset (một từ lặp k lần chỉ được tính tối đa min(k_p, k_g) lần).

Câu không có đáp án (SQuAD 2.0): G rỗng (hoặc chỉ gồm chuỗi rỗng) được coi là G = {""}. Dự đoán
"không có đáp án" là chuỗi rỗng, nên EM = F1 = 1 khi norm(p) = "" và 0 trong mọi trường hợp khác.
Khi một trong hai phía rỗng còn phía kia khác rỗng, F1 = 0.

Chuẩn hóa tiếng Việt: Unicode NFC (gộp dạng dựng sẵn và dạng tổ hợp dấu), chữ thường, thay mọi ký tự
dấu câu (nhóm Unicode P*, gồm cả dấu nối "_" của tách từ PhoBERT) bằng khoảng trắng, gộp khoảng trắng.
Không bỏ mạo từ như bản tiếng Anh vì tiếng Việt không có mạo từ tương ứng. Phép chuẩn hóa này trùng với
bản dự phòng trong `src/evaluation/hallucination_metrics.py`, nên số liệu US3 không đổi khi chuyển sang
dùng file này.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

GROUPS = ("overall", "has_ans", "no_ans")


def normalize_vietnamese_answer(text: str) -> str:
    """NFC, chữ thường, dấu câu (Unicode P*) thành khoảng trắng, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def _gold_list(ground_truths: Sequence[str]) -> list[str]:
    """Bỏ đáp án rỗng; danh sách rỗng nghĩa là câu không có đáp án, khi đó dùng [""]."""
    golds = [g for g in ground_truths if normalize_vietnamese_answer(g)]
    return golds or [""]


def _f1_single(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    """F1 túi từ giữa một dự đoán và một đáp án chuẩn (đã tách từ sau chuẩn hóa)."""
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    """EM(p, G) = max_g 1[norm(p) = norm(g)]; G rỗng được coi là {""} (câu không có đáp án)."""
    pred = normalize_vietnamese_answer(prediction)
    return float(any(pred == normalize_vietnamese_answer(g) for g in _gold_list(ground_truths)))


def compute_f1(prediction: str, ground_truths: list[str]) -> float:
    """F1(p, G) = max_g F1 túi từ(p, g); G rỗng được coi là {""} (câu không có đáp án)."""
    pred_tokens = normalize_vietnamese_answer(prediction).split()
    return max(_f1_single(pred_tokens, normalize_vietnamese_answer(g).split()) for g in _gold_list(ground_truths))


def evaluate_qa(predictions: Mapping[str, str], samples: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Tính EM/F1 trung bình cho toàn tập và tách riêng câu có đáp án / không có đáp án.

    Args:
        predictions: `qid -> chuỗi đáp án dự đoán`; dự đoán "không có đáp án" phải là chuỗi rỗng `""`.
        samples: các `EvaluationSample` (cần `qid`, `answers`, `is_impossible`).

    Returns:
        `{"overall": {"em", "f1", "count"}, "has_ans": {...}, "no_ans": {...}}`, với em/f1 trong [0, 1].
        Nhóm không có câu nào có `count = 0` và em = f1 = 0.0.

    Raises:
        ValueError: thiếu dự đoán cho một `qid`, hoặc câu có đáp án mà `answers` rỗng.
    """
    missing = [str(s["qid"]) for s in samples if s["qid"] not in predictions]
    if missing:
        raise ValueError(f"Thiếu dự đoán cho {len(missing)} câu hỏi, ví dụ: {missing[:5]}")

    scores: dict[str, list[tuple[float, float]]] = {g: [] for g in GROUPS}
    for sample in samples:
        impossible = bool(sample["is_impossible"])
        golds = [] if impossible else list(sample["answers"])
        if not impossible and not any(normalize_vietnamese_answer(g) for g in golds):
            raise ValueError(f"Câu {sample['qid']} có is_impossible=False nhưng không có đáp án chuẩn")
        pred = predictions[sample["qid"]]
        pair = (compute_exact_match(pred, golds), compute_f1(pred, golds))
        scores["overall"].append(pair)
        scores["no_ans" if impossible else "has_ans"].append(pair)

    result: dict[str, dict[str, float]] = {}
    for group, pairs in scores.items():
        n = len(pairs)
        result[group] = {
            "em": sum(em for em, _ in pairs) / n if n else 0.0,
            "f1": sum(f1 for _, f1 in pairs) / n if n else 0.0,
            "count": n,
        }
    return result
