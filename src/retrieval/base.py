"""Hợp đồng giao diện truy hồi thống nhất (`Retriever`) và hàm kiểm định ứng viên truy hồi.

Người sở hữu: Nguyễn Bảo Duy

Mọi bộ truy hồi (BM25, Dense zero-shot, Dense DPR, Hybrid RRF, Cross-Encoder Reranker
và MockRetriever) đều tuân thủ Protocol `Retriever` được định nghĩa tại đây.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class Retriever(Protocol):
    """Giao diện chuẩn cho toàn bộ các bộ truy hồi trong phân hệ `src/retrieval/`."""

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi tối đa `k` đoạn tài liệu liên quan nhất cho câu hỏi đầu vào.

        Args:
            query: Chuỗi câu hỏi tiếng Việt.
            k: Số lượng kết quả tối đa cần trả về (`k >= 1`).

        Returns:
            Danh sách tối đa `k` cặp `(chunk_id, score)` sắp xếp giảm dần theo `score`.
            Nếu `query` rỗng hoặc toàn khoảng trắng, trả về `[]`.
        """
        ...


def validate_retrieval_candidates(
    query: str,
    candidates: Sequence[tuple[str, float]],
    k: int = 10,
) -> list[tuple[str, float]]:
    """Kiểm định và chuẩn hóa danh sách `RetrievalCandidate` theo `data-model.md`.

    Các bất biến bắt buộc:
        1. `k >= 1`.
        2. Nếu `query` rỗng hoặc toàn khoảng trắng -> trả về `[]`.
        3. `0 <= len(candidates) <= k`.
        4. Mỗi phần tử là cặp `(chunk_id, score)` với `chunk_id` không rỗng và `score` là số thực hữu hạn.
        5. Không chứa `chunk_id` trùng lặp.
        6. Thứ tự giảm dần đơn điệu theo `score`: `score[i] >= score[i + 1]`.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

    if not isinstance(query, str) or not query.strip():
        return []

    if len(candidates) > k:
        raise ValueError(
            f"Số lượng ứng viên truy hồi ({len(candidates)}) vượt quá giới hạn k={k}"
        )

    validated: list[tuple[str, float]] = []
    seen_ids: set[str] = set()
    prev_score: float | None = None

    for idx, item in enumerate(candidates):
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(
                f"RetrievalCandidate tại vị trí {idx} phải là tuple (chunk_id, score)"
            )
        chunk_id, raw_score = item

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"RetrievalCandidate.chunk_id tại vị trí {idx} phải là chuỗi không rỗng"
            )
        if chunk_id in seen_ids:
            raise ValueError(f"Danh sách ứng viên truy hồi chứa chunk_id trùng lặp: {chunk_id!r}")

        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise TypeError(
                f"RetrievalCandidate.score tại vị trí {idx} phải là số thực, nhận được {type(raw_score).__name__}"
            )
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(
                f"RetrievalCandidate.score tại vị trí {idx} phải là số thực hữu hạn, nhận được {score!r}"
            )

        if prev_score is not None and score > prev_score:
            raise ValueError(
                f"Danh sách ứng viên truy hồi phải sắp xếp giảm dần theo score: "
                f"vị trí {idx - 1} ({prev_score}) < vị trí {idx} ({score})"
            )

        seen_ids.add(chunk_id)
        prev_score = score
        validated.append((chunk_id, score))

    return validated
