"""Giao diện công khai của phân hệ Extractive QA `src/qa/` (US2).

Người sở hữu: Hà Huy Hưng (tệp này); `span_alignment.py`, `sliding_window.py`, `data_utils.py`: Nguyễn Bảo Duy.
"""

from __future__ import annotations

from src.qa.postprocess import apply_null_threshold, postprocess_qa_predictions, search_null_threshold
from src.qa.reader import ExtractiveReader

__all__ = [
    "ExtractiveReader",
    "apply_null_threshold",
    "postprocess_qa_predictions",
    "search_null_threshold",
]
