"""Bộ mã hóa văn bản thành (token id, offset ký tự) cho Extractive QA, dùng chung cho XLM-R và PhoBERT (T032).

Người sở hữu: Nguyễn Bảo Duy

`sliding_window.py` chỉ cần một hàm `encoder(text) -> (ids, offsets)` không kèm token đặc biệt, trong đó
`offsets[i] = (c_start, c_end)` là đoạn ký tự của token i trên đúng chuỗi `text` đưa vào. Tách như vậy để kiểm thử
cửa sổ trượt bằng bộ mã hóa giả lập, không cần tải mô hình.

Với tokenizer nhanh (`is_fast`, ví dụ XLM-R) dùng thẳng `return_offsets_mapping`. PhoBERT có thể chỉ có tokenizer
chậm (BPE, không có offset), nên đường dự phòng mã hóa **từng từ** (các từ cách nhau bằng khoảng trắng, đúng định dạng
văn bản tách từ của PhoBERT): token con của một từ có dạng "xin@@", "chào" nên độ dài mỗi token con (bỏ "@@") cộng dồn
từ đầu từ ra offset ký tự. Token `<unk>` phủ phần còn lại của từ.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Encoder = Callable[[str], "tuple[list[int], list[tuple[int, int]]]"]

_WORD_RE = re.compile(r"\S+")
BPE_CONTINUATION = "@@"


@dataclass(frozen=True)
class PairLayout:
    """Cách ghép cặp (câu hỏi, đoạn văn): `<s> Q </s></s> C </s>` (RoBERTa/XLM-R/PhoBERT) hoặc `<s> Q </s> C </s>`."""

    cls_id: int
    sep_id: int
    double_sep: bool = True

    @property
    def between(self) -> list[int]:
        """Các token đặc biệt đứng giữa câu hỏi và đoạn văn."""
        return [self.sep_id, self.sep_id] if self.double_sep else [self.sep_id]

    @property
    def num_special(self) -> int:
        """Tổng số token đặc biệt trong một cửa sổ (đầu, giữa và cuối)."""
        return 1 + len(self.between) + 1


def layout_from_tokenizer(tokenizer: Any) -> PairLayout:
    """Lấy `<s>`, `</s>` từ tokenizer; các mô hình họ RoBERTa dùng hai `</s>` giữa câu hỏi và đoạn văn."""
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None:
        cls_id = tokenizer.bos_token_id
    if sep_id is None:
        sep_id = tokenizer.eos_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer thiếu token <s>/</s> (cls/sep hoặc bos/eos)")
    return PairLayout(cls_id=int(cls_id), sep_id=int(sep_id), double_sep=True)


def make_segmenter(
    word_segment: bool, backend: str | None = "auto", vncorenlp_dir: str | None = None
) -> Callable[[str], str] | None:
    """Hàm tách từ cho PhoBERT (dùng lại `segment_vietnamese_words` của US1), hoặc None khi `word_segment=False`."""
    if not word_segment:
        return None
    from src.retrieval.tokenizers import segment_vietnamese_words

    def segment(text: str) -> str:
        return segment_vietnamese_words(text, backend=backend or "auto", vncorenlp_dir=vncorenlp_dir)  # type: ignore[arg-type]

    return segment


def make_encoder(tokenizer: Any) -> Encoder:
    """Dựng hàm mã hóa (ids, offsets) từ tokenizer Hugging Face, dùng đường nhanh nếu có."""
    if getattr(tokenizer, "is_fast", False):

        def encode_fast(text: str) -> tuple[list[int], list[tuple[int, int]]]:
            out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            return list(out["input_ids"]), [(int(a), int(b)) for a, b in out["offset_mapping"]]

        return encode_fast

    unk = getattr(tokenizer, "unk_token", None)

    def encode_by_word(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in _WORD_RE.finditer(text):
            word, w_start, w_end = match.group(), match.start(), match.end()
            pieces = tokenizer.tokenize(word)
            piece_ids = tokenizer.convert_tokens_to_ids(pieces)
            cursor = w_start
            for piece, piece_id in zip(pieces, piece_ids):
                if piece == unk:
                    length = w_end - cursor
                else:
                    length = len(piece[: -len(BPE_CONTINUATION)] if piece.endswith(BPE_CONTINUATION) else piece)
                end = min(w_end, cursor + length)
                ids.append(int(piece_id))
                offsets.append((cursor, end))
                cursor = end
            if pieces:  # token cuối của từ phủ tới hết từ dù độ dài token con không cộng đúng
                last_start, _ = offsets[-1]
                offsets[-1] = (last_start, w_end)
        return ids, offsets

    return encode_by_word
