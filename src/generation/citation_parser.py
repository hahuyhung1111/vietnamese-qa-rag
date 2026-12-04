"""Hậu xử lý câu trả lời của LLM: tách trích dẫn [n] và nhận diện câu từ chối (T044).

Người sở hữu: Hà Huy Hưng

Luồng xử lý trong `postprocess_answer(raw_text, contexts, ...)`:

1. Tách mọi số trong ký hiệu trích dẫn: "[1]", "[ 2 ]", "[1, 3]", "[1][2]".
2. Bỏ số nằm ngoài [1, len(contexts)] (ví dụ [0] hoặc [6] khi chỉ có 5 đoạn), khử trùng lặp
   nhưng giữ thứ tự xuất hiện, rồi đổi số n thành contexts[n - 1]["id"].
3. Nhận diện từ chối: câu trả lời chứa một cụm trong `refusal_patterns` (so khớp sau khi chuẩn hóa
   Unicode NFC, chữ thường, gộp khoảng trắng) VÀ không còn trích dẫn hợp lệ nào.
   - Cần điều kiện thứ hai vì mô hình có thể trả lời một phần: "Không tìm thấy thông tin về học phí,
     nhưng tối đa 24 tín chỉ [1]." Đây là câu trả lời có căn cứ, không phải từ chối.
   - Giới hạn đã biết: câu từ chối mà vẫn gắn trích dẫn hợp lệ ("Không tìm thấy thông tin [1].")
     sẽ bị tính là câu trả lời. Bộ đo ảo giác và chấm tay sẽ phát hiện trường hợp này.
4. Khi từ chối thì `cited_ids = []` (hợp đồng GroundedAnswer). Đầu ra rỗng được thay bằng câu
   từ chối chuẩn.

Văn bản trả lời giữ nguyên ký hiệu [n] để demo hiển thị; `strip_citations` dùng khi chấm EM/F1.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from src.runtime import validate_grounded_answer

# Một cặp ngoặc vuông chứa một hoặc nhiều số cách nhau bởi dấu phẩy: [1], [ 2 ], [1, 3].
CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")


def extract_citation_numbers(text: str) -> list[int]:
    """Trả về mọi số trích dẫn theo thứ tự xuất hiện, giữ cả số trùng và số ngoài phạm vi.

    Danh sách thô này được lưu vào `raw_citations` của bản ghi kiểm định ảo giác.
    """
    numbers: list[int] = []
    for match in CITATION_RE.finditer(text):
        numbers.extend(int(part) for part in match.group(1).split(","))
    return numbers


def citations_to_ids(numbers: Iterable[int], contexts: Sequence[Mapping[str, Any]]) -> list[str]:
    """Đổi số trích dẫn (đánh từ 1) thành `chunk_id`, bỏ số ngoài phạm vi và số trùng."""
    ids: list[str] = []
    seen: set[str] = set()
    for n in numbers:
        if 1 <= n <= len(contexts):
            chunk_id = str(contexts[n - 1]["id"])
            if chunk_id not in seen:
                seen.add(chunk_id)
                ids.append(chunk_id)
    return ids


def normalize_for_matching(text: str) -> str:
    """Chuẩn hóa để so khớp cụm từ chối: Unicode NFC, chữ thường, gộp mọi khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    return _WHITESPACE_RE.sub(" ", text).strip()


def is_refusal(text: str, refusal_patterns: Iterable[str]) -> bool:
    """True nếu văn bản chứa ít nhất một cụm từ chối (chỉ xét nội dung chữ, chưa xét trích dẫn)."""
    normalized = normalize_for_matching(text)
    return any(normalize_for_matching(p) in normalized for p in refusal_patterns)


def strip_citations(text: str) -> str:
    """Bỏ ký hiệu [n] và dọn khoảng trắng thừa, dùng trước khi chấm EM/F1 và "Chứa đáp án"."""
    text = CITATION_RE.sub("", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def postprocess_answer(
    raw_text: str,
    contexts: Sequence[Mapping[str, Any]],
    refusal_patterns: Iterable[str],
    refusal_text: str,
) -> dict[str, Any]:
    """Chuyển văn bản thô của LLM thành `GroundedAnswer` đúng hợp đồng.

    Returns:
        {"answer": str, "cited_ids": list[str]}; `cited_ids` chỉ chứa id có trong `contexts`,
        không trùng, và bằng [] khi từ chối.
    """
    answer = raw_text.strip()
    if not answer:
        return validate_grounded_answer({"answer": refusal_text, "cited_ids": []}, contexts, is_abstained=True)

    cited_ids = citations_to_ids(extract_citation_numbers(answer), contexts)
    abstained = not cited_ids and is_refusal(answer, refusal_patterns)
    if abstained:
        cited_ids = []
    return validate_grounded_answer({"answer": answer, "cited_ids": cited_ids}, contexts, is_abstained=abstained)
