"""Căn chỉnh vị trí đáp án giữa văn bản gốc, văn bản đã tách từ và token con của PhoBERT (T031).

Người sở hữu: Nguyễn Bảo Duy

Bài toán. ViQuAD gán đáp án bằng vị trí ký tự `answer_start` trên ngữ cảnh gốc `raw`. PhoBERT chỉ nhận văn bản đã
tách từ, các âm tiết của một từ nối bằng `_` ("Đại_học Quốc_gia Hà_Nội ,"). Bộ tách từ (VnCoreNLP/underthesea) còn:
    - chuẩn hóa Unicode NFC và gộp khoảng trắng (độ dài chuỗi thay đổi),
    - chèn `_` giữa các âm tiết của một từ ghép,
    - chèn dấu cách quanh dấu câu ("Hà Nội," → "Hà_Nội ,").
Nên vị trí ký tự trên `raw` không dùng được trên `segmented`. Module này dựng hai bảng ánh xạ ký tự và chuyển đổi
theo ba chiều: raw ↔ segmented ↔ token con (BPE).

Thuật toán căn hai chuỗi (`align_texts`).
    1. Chuẩn hóa `raw` về NFC theo từng cụm (một ký tự gốc cùng các dấu kết hợp đứng sau nó). Mỗi ký tự NFC nhớ
       đoạn [src_start, src_end) trong `raw` của cụm sinh ra nó, nên ký tự dựng sẵn và ký tự tổ hợp (decomposed)
       cùng quy về một vị trí.
    2. Duyệt hai con trỏ p (trên `raw` đã NFC, bỏ khoảng trắng) và q (trên `segmented`):
         - `segmented[q] == raw[p]`            → hai ký tự thật khớp nhau, ghi ánh xạ, tăng cả hai;
         - `segmented[q]` là `_` hoặc khoảng trắng mà không khớp → ký tự do bộ tách từ chèn, bỏ qua (ánh xạ -1);
         - còn lại (bộ tách từ đổi hoặc bỏ ký tự) → thử khớp lại trong cửa sổ nhìn trước RESYNC_WINDOW ký tự ở
           mỗi chuỗi; không được thì coi như thay thế (hai ký tự đi cùng nhau) và tăng `mismatches`.
       Ưu tiên khớp trước khi coi `_` là ký tự chèn nên văn bản gốc có sẵn `_` ("snake_case") vẫn đúng.
    3. Kết quả là `raw_to_seg[i]` (-1 với khoảng trắng hoặc ký tự bị bỏ) và `seg_to_raw[j]`/`seg_to_raw_end[j]`
       (-1 với ký tự chèn). Độ phức tạp O(|raw| + |segmented|).

Đổi đoạn [start, end) giữa hai hệ tọa độ: lấy ký tự thật đầu tiên và cuối cùng nằm trong đoạn rồi tra bảng. Ranh giới
rơi vào khoảng trắng hay ký tự chèn vì thế tự co vào trong, không bao giờ đọc ra ngoài đoạn.

Lệch ranh giới. Đáp án có thể bắt đầu hoặc kết thúc giữa một từ ("Hà" trong "Hà_Nội"). Khi đó đoạn đáp án trên
`segmented` vẫn đúng theo ký tự, nhưng `char_span_to_token_span` sẽ gán cả token chạm vào đoạn và trả cờ
`exact=False`; người gọi thống kê các mẫu này (xem `AnswerAlignment.status`).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

RESYNC_WINDOW = 3
SYNTHETIC_CHARS = frozenset({"_", " "})

STATUS_OK = "ok"  # đáp án nằm đúng vị trí gốc, căn thành công
STATUS_RELOCATED = "relocated"  # `answer_start` lệch, đã tìm lại đáp án trong ngữ cảnh
STATUS_UNALIGNED = "unaligned"  # không tìm thấy đáp án hoặc không căn được sang văn bản tách từ


@dataclass(frozen=True)
class TextAlignment:
    """Ánh xạ ký tự giữa văn bản gốc và văn bản đã tách từ.

    Attributes:
        raw: ngữ cảnh gốc, chưa tách từ.
        segmented: ngữ cảnh sau tách từ (có `_` và dấu cách chèn).
        raw_to_seg: độ dài |raw|; chỉ số ký tự tương ứng trên `segmented`, -1 nếu là khoảng trắng hoặc bị bỏ.
        seg_to_raw: độ dài |segmented|; chỉ số bắt đầu của ký tự gốc tương ứng, -1 nếu là ký tự chèn.
        seg_to_raw_end: như `seg_to_raw` nhưng là chỉ số kết thúc (loại trừ), để ký tự tổ hợp được cắt trọn.
        mismatches: số ký tự bộ tách từ đã đổi hoặc bỏ (0 với bộ tách từ chỉ chèn `_` và dấu cách).
    """

    raw: str
    segmented: str
    raw_to_seg: tuple[int, ...]
    seg_to_raw: tuple[int, ...]
    seg_to_raw_end: tuple[int, ...]
    mismatches: int

    def raw_span_to_seg(self, start: int, end: int) -> tuple[int, int] | None:
        """Đổi đoạn [start, end) trên `raw` sang đoạn trên `segmented`; None nếu đoạn không chứa ký tự nào."""
        start, end = max(0, start), min(len(self.raw), end)
        first = next((i for i in range(start, end) if self.raw_to_seg[i] >= 0), None)
        if first is None:
            return None
        last = next(i for i in range(end - 1, first - 1, -1) if self.raw_to_seg[i] >= 0)
        return self.raw_to_seg[first], self.raw_to_seg[last] + 1

    def seg_span_to_raw(self, start: int, end: int) -> tuple[int, int] | None:
        """Đổi đoạn [start, end) trên `segmented` sang đoạn trên `raw`; None nếu chỉ chứa ký tự chèn."""
        start, end = max(0, start), min(len(self.segmented), end)
        first = next((j for j in range(start, end) if self.seg_to_raw[j] >= 0), None)
        if first is None:
            return None
        last = next(j for j in range(end - 1, first - 1, -1) if self.seg_to_raw[j] >= 0)
        return self.seg_to_raw[first], self.seg_to_raw_end[last]

    def starts_mid_word(self, seg_start: int) -> bool:
        """True nếu `seg_start` nằm giữa một từ ghép (ký tự liền trước là `_` do bộ tách từ chèn)."""
        return (
            0 < seg_start <= len(self.segmented)
            and self.segmented[seg_start - 1] == "_"
            and self.seg_to_raw[seg_start - 1] < 0
        )

    def ends_mid_word(self, seg_end: int) -> bool:
        """True nếu `seg_end` (loại trừ) nằm giữa một từ ghép (ký tự ngay sau là `_` do bộ tách từ chèn)."""
        return (
            0 <= seg_end < len(self.segmented)
            and self.segmented[seg_end] == "_"
            and self.seg_to_raw[seg_end] < 0
        )


def _normalize_with_map(raw: str) -> tuple[list[str], list[int], list[int]]:
    """NFC theo cụm: trả (ký tự NFC, src_start, src_end) với src_* là đoạn của cụm gốc trong `raw`."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i, n = 0, len(raw)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(raw[j]):
            j += 1
        for ch in unicodedata.normalize("NFC", raw[i:j]):
            chars.append(ch)
            starts.append(i)
            ends.append(j)
        i = j
    return chars, starts, ends


def align_texts(raw: str, segmented: str) -> TextAlignment:
    """Dựng ánh xạ ký tự hai chiều giữa `raw` và `segmented` (xem docstring module)."""
    chars, src_start, src_end = _normalize_with_map(raw)
    # Chỉ so ký tự không phải khoảng trắng bên raw; chỉ số p trỏ vào danh sách các ký tự đó.
    real = [k for k, ch in enumerate(chars) if not ch.isspace()]
    raw_to_seg = [-1] * len(raw)
    seg_to_raw = [-1] * len(segmented)
    seg_to_raw_end = [-1] * len(segmented)
    mismatches = 0

    def link(k: int, q: int) -> None:
        for r in range(src_start[k], src_end[k]):
            raw_to_seg[r] = q
        seg_to_raw[q] = src_start[k]
        seg_to_raw_end[q] = src_end[k]

    p, q = 0, 0
    while p < len(real) and q < len(segmented):
        k = real[p]
        c, s = chars[k], segmented[q]
        if s == c:
            link(k, q)
            p += 1
            q += 1
        elif s in SYNTHETIC_CHARS or s.isspace():
            q += 1  # ký tự do bộ tách từ chèn
        else:
            # Bộ tách từ đã đổi hoặc bỏ ký tự: thử khớp lại bằng cách nhìn trước ở một trong hai chuỗi.
            skip_seg = next(
                (d for d in range(1, RESYNC_WINDOW + 1) if q + d < len(segmented) and segmented[q + d] == c), None
            )
            skip_raw = next(
                (d for d in range(1, RESYNC_WINDOW + 1) if p + d < len(real) and chars[real[p + d]] == s), None
            )
            mismatches += 1
            if skip_seg is not None and (skip_raw is None or skip_seg <= skip_raw):
                q += skip_seg  # ký tự lạ do bộ tách từ thêm vào
            elif skip_raw is not None:
                p += skip_raw  # ký tự gốc bị bộ tách từ bỏ
            else:
                link(k, q)  # thay thế một-một
                p += 1
                q += 1
    mismatches += len(real) - p  # ký tự gốc còn lại không có chỗ khớp
    mismatches += sum(1 for ch in segmented[q:] if ch not in SYNTHETIC_CHARS and not ch.isspace())
    return TextAlignment(
        raw=raw,
        segmented=segmented,
        raw_to_seg=tuple(raw_to_seg),
        seg_to_raw=tuple(seg_to_raw),
        seg_to_raw_end=tuple(seg_to_raw_end),
        mismatches=mismatches,
    )


def char_span_to_token_span(
    offsets: Sequence[tuple[int, int] | None], start: int, end: int
) -> tuple[int, int, bool] | None:
    """Đổi đoạn ký tự [start, end) sang chỉ số token (đầu, cuối) theo `offsets` của từng token.

    Args:
        offsets: offset (ký tự bắt đầu, ký tự kết thúc loại trừ) của mỗi token trong cùng hệ tọa độ với
            `start`/`end`; None cho token không thuộc văn bản (token đặc biệt).
        start, end: đoạn ký tự của đáp án.

    Returns:
        (first, last, exact): `first` là token đầu tiên có điểm kết thúc > start, `last` là token cuối cùng có
        điểm bắt đầu < end. `exact` là True khi biên token trùng đúng biên đáp án, False khi đáp án cắt giữa
        token con hoặc giữa từ. None nếu không token nào chạm đoạn.
    """
    if end <= start:
        return None
    first = next((i for i, o in enumerate(offsets) if o is not None and o[1] > start and o[0] < end), None)
    if first is None:
        return None
    last = max(i for i, o in enumerate(offsets) if o is not None and o[0] < end and o[1] > start)
    first_off, last_off = offsets[first], offsets[last]
    assert first_off is not None and last_off is not None
    return first, last, first_off[0] == start and last_off[1] == end


@dataclass(frozen=True)
class AnswerAlignment:
    """Kết quả căn đáp án.

    Attributes:
        raw_span: đoạn đáp án trên `raw` sau khi đã sửa nếu `answer_start` lệch; None nếu `unaligned`.
        seg_span: đoạn đáp án trên văn bản tách từ (bằng `raw_span` nếu không tách từ); None nếu `unaligned`.
        status: một trong STATUS_OK, STATUS_RELOCATED, STATUS_UNALIGNED.
        mid_word: đáp án bắt đầu hoặc kết thúc giữa một từ ghép (ranh giới lệch so với từ của bộ tách từ).
    """

    raw_span: tuple[int, int] | None
    seg_span: tuple[int, int] | None
    status: str
    mid_word: bool = False


def locate_answer(raw: str, answer_text: str, answer_start: int) -> tuple[tuple[int, int], str] | None:
    """Tìm đáp án tương đương NFC, trả offset trên `raw`, không cắt mất dấu tổ hợp.

    Giữ đường nhanh khi nhãn khớp nguyên văn. Nếu khác dạng Unicode hoặc vị trí bị lệch,
    tìm trên bản NFC có bảng offset rồi chọn lần gần `answer_start` nhất theo ký tự gốc.
    Độ dài đáp án NFC không được dùng để cắt trực tiếp ngữ cảnh NFD (và ngược lại).
    """
    if not answer_text:
        return None
    end = answer_start + len(answer_text)
    if 0 <= answer_start and raw[answer_start:end] == answer_text:
        return (answer_start, end), STATUS_OK
    chars, starts, ends = _normalize_with_map(raw)
    normalized = "".join(chars)
    target = unicodedata.normalize("NFC", answer_text)
    hits: list[tuple[int, int]] = []
    pos = normalized.find(target)
    while pos != -1:
        span = (starts[pos], ends[pos + len(target) - 1])
        # Một cụm có thể sinh nhiều code point NFC: không nhận khớp chỉ một phần cụm.
        if unicodedata.normalize("NFC", raw[slice(*span)]) == target:
            hits.append(span)
        pos = normalized.find(target, pos + 1)
    if not hits:
        return None
    best = min(hits, key=lambda h: (abs(h[0] - answer_start), h[0]))
    return best, STATUS_OK if best[0] == answer_start else STATUS_RELOCATED


def align_answer(
    raw: str,
    answer_text: str,
    answer_start: int,
    alignment: TextAlignment | None = None,
) -> AnswerAlignment:
    """Căn đáp án từ hệ tọa độ gốc sang hệ tọa độ mà tokenizer sẽ nhìn thấy.

    Args:
        raw: ngữ cảnh gốc.
        answer_text, answer_start: đáp án và vị trí ký tự bắt đầu trên `raw` theo nhãn của ViQuAD.
        alignment: kết quả `align_texts(raw, segmented)`; None khi mô hình không dùng văn bản tách từ.

    Returns:
        `AnswerAlignment`. `status` là `unaligned` khi không tìm thấy đáp án trong `raw`, hoặc khi đáp án toàn
        khoảng trắng/ký tự bị bộ tách từ bỏ.
    """
    located = locate_answer(raw, answer_text, answer_start)
    if located is None:
        return AnswerAlignment(None, None, STATUS_UNALIGNED)
    raw_span, status = located
    if alignment is None:
        return AnswerAlignment(raw_span, raw_span, status)
    seg_span = alignment.raw_span_to_seg(*raw_span)
    if seg_span is None:
        return AnswerAlignment(None, None, STATUS_UNALIGNED)
    mid_word = alignment.starts_mid_word(seg_span[0]) or alignment.ends_mid_word(seg_span[1])
    return AnswerAlignment(raw_span, seg_span, status, mid_word)
