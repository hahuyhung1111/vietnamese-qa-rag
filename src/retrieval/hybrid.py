r"""Bộ truy hồi kết hợp Hybrid Reciprocal Rank Fusion (RRF) có trọng số tự cài đặt (T021).

Người sở hữu: Nguyễn Bảo Duy

Công thức toán học (Weighted Reciprocal Rank Fusion):
-----------------------------------------------------
Vì điểm BM25 không bị chặn trên trong khi cosine similarity của Dense nằm trong :math:`[-1, 1]`,
hợp nhất trực tiếp theo điểm thô dễ bị lệch thang đo. Hybrid RRF hợp nhất dựa trên thứ hạng
:math:`r(d) \in \{1, 2, \dots, M\}` của tài liệu :math:`d` trong danh sách ứng viên từ hai nhánh:

.. math::

   \text{Score}_{\text{RRF}}(d) =
   w_{\text{bm25}} \cdot \frac{\mathbb{I}[d \in L_{\text{bm25}}]}{k_{\text{rrf}} + r_{\text{bm25}}(d)}
   + w_{\text{dense}} \cdot \frac{\mathbb{I}[d \in L_{\text{dense}}]}{k_{\text{rrf}} + r_{\text{dense}}(d)}

Trong đó:
- :math:`k_{\text{rrf}} > 0` là hằng số làm mượt thứ hạng (mặc định :math:`k_{\text{rrf}} = 60`).
- :math:`w_{\text{bm25}}, w_{\text{dense}} \ge 0` (với :math:`w_{\text{bm25}} + w_{\text{dense}} > 0`)
  là trọng số đóng góp của nhánh từ khóa BM25 và nhánh ngữ nghĩa Dense.
- :math:`r_{\text{bm25}}(d), r_{\text{dense}}(d)` lần lượt là thứ hạng bắt đầu từ `1` của đoạn :math:`d`
  trong hai danh sách ứng viên :math:`L_{\text{bm25}}`, :math:`L_{\text{dense}}`.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.retrieval.base import Retriever, validate_retrieval_candidates


def reciprocal_rank_fusion(
    bm25_results: Sequence[tuple[str, float]],
    dense_results: Sequence[tuple[str, float]],
    *,
    k_rrf: int = 60,
    w_bm25: float = 0.5,
    w_dense: float = 0.5,
) -> list[tuple[str, float]]:
    r"""Hợp nhất hai danh sách xếp hạng theo công thức Weighted RRF.

    Công thức:
        Score_RRF(d) = w_bm25 / (k_rrf + r_bm25(d)) + w_dense / (k_rrf + r_dense(d))

    Args:
        bm25_results: Danh sách `(chunk_id, score)` đã xếp hạng từ nhánh BM25.
        dense_results: Danh sách `(chunk_id, score)` đã xếp hạng từ nhánh Dense.
        k_rrf: Hằng số làm mượt thứ hạng (`k_rrf >= 1`, mặc định `60`).
        w_bm25: Trọng số cho nhánh BM25 (`>= 0`).
        w_dense: Trọng số cho nhánh Dense (`>= 0`).

    Returns:
        Danh sách `(chunk_id, rrf_score)` không trùng lặp sắp xếp giảm dần theo `rrf_score`.
    """
    if isinstance(k_rrf, bool) or not isinstance(k_rrf, int) or k_rrf < 1:
        raise ValueError(f"k_rrf phải là số nguyên >= 1, nhận được {k_rrf!r}")
    if w_bm25 < 0.0 or w_dense < 0.0 or (w_bm25 + w_dense) <= 0.0:
        raise ValueError(
            f"Trọng số phải thỏa mãn w_bm25 >= 0, w_dense >= 0 và w_bm25 + w_dense > 0; "
            f"nhận được w_bm25={w_bm25!r}, w_dense={w_dense!r}"
        )

    fused: dict[str, float] = {}

    if w_bm25 > 0.0:
        seen_bm25: set[str] = set()
        rank = 0
        for chunk_id, _ in bm25_results:
            if chunk_id in seen_bm25:
                continue
            seen_bm25.add(chunk_id)
            rank += 1
            fused[chunk_id] = fused.get(chunk_id, 0.0) + float(w_bm25) / float(k_rrf + rank)

    if w_dense > 0.0:
        seen_dense: set[str] = set()
        rank = 0
        for chunk_id, _ in dense_results:
            if chunk_id in seen_dense:
                continue
            seen_dense.add(chunk_id)
            rank += 1
            fused[chunk_id] = fused.get(chunk_id, 0.0) + float(w_dense) / float(k_rrf + rank)

    ranked = [(cid, float(score)) for cid, score in fused.items()]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


class HybridRRFRetriever:
    """Bộ truy hồi kết hợp BM25 + Dense qua Weighted RRF tuân thủ Protocol `Retriever`."""

    def __init__(
        self,
        bm25_retriever: Retriever,
        dense_retriever: Retriever,
        *,
        k_rrf: int = 60,
        w_bm25: float = 0.5,
        w_dense: float = 0.5,
        candidate_pool_k: int = 50,
    ) -> None:
        if isinstance(k_rrf, bool) or not isinstance(k_rrf, int) or k_rrf < 1:
            raise ValueError(f"k_rrf phải là số nguyên >= 1, nhận được {k_rrf!r}")
        if w_bm25 < 0.0 or w_dense < 0.0 or (w_bm25 + w_dense) <= 0.0:
            raise ValueError(
                f"Trọng số RRF không hợp lệ: w_bm25={w_bm25!r}, w_dense={w_dense!r}"
            )
        if isinstance(candidate_pool_k, bool) or not isinstance(candidate_pool_k, int) or candidate_pool_k < 1:
            raise ValueError(
                f"candidate_pool_k phải là số nguyên >= 1, nhận được {candidate_pool_k!r}"
            )

        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.k_rrf = k_rrf
        self.w_bm25 = float(w_bm25)
        self.w_dense = float(w_dense)
        self.candidate_pool_k = candidate_pool_k

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi song song từ BM25 & Dense, hợp nhất bằng Weighted RRF và trả về top-`k`."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

        if not isinstance(query, str) or not query.strip():
            return []

        pool_k = max(k, self.candidate_pool_k)
        bm25_candidates = self.bm25_retriever.retrieve(query, k=pool_k) if self.w_bm25 > 0 else []
        dense_candidates = self.dense_retriever.retrieve(query, k=pool_k) if self.w_dense > 0 else []

        if not bm25_candidates and not dense_candidates:
            return []

        fused = reciprocal_rank_fusion(
            bm25_candidates,
            dense_candidates,
            k_rrf=self.k_rrf,
            w_bm25=self.w_bm25,
            w_dense=self.w_dense,
        )
        return validate_retrieval_candidates(query, fused[:k], k=k)
