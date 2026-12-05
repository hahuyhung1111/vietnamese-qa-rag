"""Độ đo đánh giá truy hồi tự cài đặt từ đầu: Recall@k và MRR@k theo từng miền (T015).

Người sở hữu: Nguyễn Bảo Duy

Công thức toán học (Information Retrieval):
-------------------------------------------
Cho một câu hỏi :math:`q` với tập mã đoạn văn chứa bằng chứng đúng
:math:`R_q = \\text{positive\\_ids}` (:math:`|R_q| \\ge 1`) và danh sách xếp hạng dự đoán
:math:`D_q = [d_1, d_2, \\dots, d_m]`, ký hiệu tập top-:math:`k` duy nhất là
:math:`D_{q,k} = \\text{unique}(D_q[:k])`:

1. **Recall@k** (tỷ lệ đoạn bằng chứng đúng được truy hồi trong top-:math:`k`):

   .. math::

      \\text{Recall@}k(q) = \\frac{|D_{q,k} \\cap R_q|}{|R_q|} \\in [0, 1]

   (Khi :math:`|R_q| = 1`, công thức tương đương với chỉ báo nhị phân :math:`\\mathbb{I}[R_q \\subseteq D_{q,k}]`.)

2. **Reciprocal Rank@k** (nghịch đảo thứ hạng của đoạn đúng xuất hiện đầu tiên trong top-:math:`k`):

   .. math::

      \\text{RR@}k(q) =
      \\begin{cases}
        \\dfrac{1}{r_q}, & \\text{nếu } r_q = \\min\\{i \\in \\{1,\\dots,k\\} : d_i \\in R_q\\} \\text{ tồn tại} \\\\
        0, & \\text{ngược lại}
      \\end{cases}

3. **Trung bình vĩ mô trên tập câu hỏi hợp lệ** :math:`Q = \\{q : |R_q| \\ge 1\\}`
   (tính riêng cho `overall` và từng miền `wiki`, `law`, `edu`):

   .. math::

      \\text{Recall@}k = \\frac{1}{|Q|} \\sum_{q \\in Q} \\text{Recall@}k(q),
      \\qquad
      \\text{MRR@}k = \\frac{1}{|Q|} \\sum_{q \\in Q} \\text{RR@}k(q)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def _validate_k(k: int) -> int:
    """Kiểm tra tham số cắt ngưỡng top-k phải là số nguyên dương."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")
    return k


def recall_at_k(
    ranked_ids: Sequence[str],
    positive_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Tính `Recall@k` cho một câu hỏi theo công thức `|unique(ranked_ids[:k]) ∩ positive_ids| / |positive_ids|`.

    Công thức toán học:
        Recall@k(q) = |D_{q,k} ∩ R_q| / |R_q|

    Trong đó:
        - `D_{q,k}` là tập không trùng lặp các `chunk_id` trong `k` kết quả đầu tiên `ranked_ids[:k]`.
        - `R_q = positive_ids` là tập các `chunk_id` dương tính của câu hỏi `q`.

    Args:
        ranked_ids: Danh sách `chunk_id` xếp hạng giảm dần theo điểm truy hồi.
        positive_ids: Tập `chunk_id` chứa bằng chứng đúng.
        k: Ngưỡng top-`k` (`k >= 1`).

    Returns:
        Giá trị `Recall@k` trong `[0.0, 1.0]`. Trả về `0.0` nếu `positive_ids` rỗng.
    """
    cutoff = _validate_k(k)
    if not positive_ids:
        return 0.0

    top_k_unique = set(ranked_ids[:cutoff])
    hits = len(top_k_unique & set(positive_ids))
    return float(hits) / float(len(positive_ids))


def reciprocal_rank_at_k(
    ranked_ids: Sequence[str],
    positive_ids: set[str] | frozenset[str],
    k: int = 10,
) -> float:
    """Tính `Reciprocal Rank@k` (`RR@k`) cho một câu hỏi.

    Công thức toán học:
        RR@k(q) = 1 / rank_q   nếu tồn tại phần tử đầu tiên d_{rank_q} ∈ positive_ids với 1 <= rank_q <= k
        RR@k(q) = 0.0          nếu không có phần tử dương tính nào trong top-k

    Args:
        ranked_ids: Danh sách `chunk_id` xếp hạng giảm dần theo điểm truy hồi.
        positive_ids: Tập `chunk_id` chứa bằng chứng đúng.
        k: Ngưỡng top-`k` (`k >= 1`, mặc định `10`).

    Returns:
        Giá trị `RR@k` trong `[0.0, 1.0]`.
    """
    cutoff = _validate_k(k)
    if not positive_ids:
        return 0.0

    pos_set = set(positive_ids)
    for rank, chunk_id in enumerate(ranked_ids[:cutoff], start=1):
        if chunk_id in pos_set:
            return 1.0 / float(rank)
    return 0.0


def _aggregate_group_metrics(
    qids: Sequence[str],
    predictions: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, set[str] | frozenset[str]],
    ks: tuple[int, ...],
    mrr_k: int,
) -> dict[str, float]:
    """Tính trung bình vĩ mô `Recall@k` (với mọi `k` trong `ks`) và `MRR@mrr_k` cho một nhóm câu hỏi."""
    n = len(qids)
    metrics: dict[str, float] = {}
    if n == 0:
        for k in ks:
            metrics[f"Recall@{k}"] = 0.0
        metrics[f"MRR@{mrr_k}"] = 0.0
        metrics["count"] = 0.0
        return metrics

    for k in ks:
        total_recall = sum(
            recall_at_k(predictions.get(qid, ()), ground_truth[qid], k=k) for qid in qids
        )
        metrics[f"Recall@{k}"] = total_recall / float(n)

    total_rr = sum(
        reciprocal_rank_at_k(predictions.get(qid, ()), ground_truth[qid], k=mrr_k)
        for qid in qids
    )
    metrics[f"MRR@{mrr_k}"] = total_rr / float(n)
    metrics["count"] = float(n)
    return metrics


def evaluate_retrieval(
    predictions: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, set[str] | frozenset[str]],
    domains: Mapping[str, str] | None = None,
    ks: tuple[int, ...] = (1, 5, 10, 20),
    mrr_k: int = 10,
) -> dict[str, dict[str, float]]:
    """Đánh giá truy hồi với `Recall@1, 5, 10, 20` và `MRR@10` báo cáo tách biệt theo từng miền.

    Theo `data-model.md`, các câu hỏi có `positive_ids` rỗng (ví dụ câu `is_impossible=True`
    không có đoạn bằng chứng) được loại khỏi mẫu số đánh giá truy hồi.

    Args:
        predictions: Ánh xạ `{qid: ranked_chunk_ids}`.
        ground_truth: Ánh xạ `{qid: set_of_positive_chunk_ids}`.
        domains: Ánh xạ tùy chọn `{qid: domain}` (ví dụ `"wiki"`, `"law"`, `"edu"`).
        ks: Bộ giá trị `k` cần tính `Recall@k` (mặc định `(1, 5, 10, 20)`).
        mrr_k: Giá trị `k` cho `MRR@k` (mặc định `10`).

    Returns:
        Từ điển dạng:
        `{"overall": {"Recall@1": ..., "MRR@10": ..., "count": ...}, "wiki": {...}, "law": {...}}`.
    """
    validated_ks = tuple(_validate_k(k) for k in ks)
    validated_mrr_k = _validate_k(mrr_k)

    # Chỉ tính trên các câu hỏi có ít nhất 1 đoạn dương tính (len(positive_ids) >= 1)
    valid_qids = [qid for qid, positives in ground_truth.items() if len(positives) >= 1]

    report: dict[str, dict[str, float]] = {
        "overall": _aggregate_group_metrics(
            valid_qids, predictions, ground_truth, validated_ks, validated_mrr_k
        )
    }

    if domains is not None:
        domain_groups: dict[str, list[str]] = {}
        for qid in valid_qids:
            domain = domains.get(qid)
            if domain is None:
                continue
            domain_groups.setdefault(domain, []).append(qid)

        for domain_name in sorted(domain_groups.keys()):
            report[domain_name] = _aggregate_group_metrics(
                domain_groups[domain_name],
                predictions,
                ground_truth,
                validated_ks,
                validated_mrr_k,
            )

    return report
