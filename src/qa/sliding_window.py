"""Cửa sổ trượt có chồng lấp cho đoạn văn dài và gán nhãn span cho Extractive QA (T032).

Người sở hữu: Nguyễn Bảo Duy

Một đầu vào là (câu hỏi Q, ngữ cảnh C). Gọi |q| là số token câu hỏi (đã cắt còn tối đa `question_max_len`), `S` là số
token đặc biệt của một cửa sổ (`<s> Q </s></s> C </s>` nên S = 4). Sức chứa ngữ cảnh của một cửa sổ:

    cap = max_len − |q| − S

Ngữ cảnh có n token được chia thành các cửa sổ bắt đầu ở  w_k = k · (cap − stride),  k = 0, 1, …, dừng ở cửa sổ đầu
tiên có  w_k + cap ≥ n. Hai cửa sổ liền nhau chồng lên `stride` token, nên đáp án dài tối đa `stride` token luôn nằm
trọn trong ít nhất một cửa sổ. Bắt buộc 0 ≤ stride < cap.

Tensor của một cửa sổ (độ dài L = |q| + S + số token ngữ cảnh trong cửa sổ ≤ max_len):

    input_ids      [L]   = [<s>] + q + [</s>]×(1|2) + C[w : w+cap] + [</s>]
    attention_mask [L]   = 1 cho mọi vị trí (không đệm; trainer đệm động theo lô)
    offset_mapping [L]   = (c_start, c_end) theo ký tự của ngữ cảnh GỐC chưa tách từ nếu token thuộc ngữ cảnh,
                           None ở token đặc biệt và token câu hỏi
    example_id           = qid của câu hỏi
    start_positions, end_positions : chỉ số token đầu/cuối của đáp án trong cửa sổ

Mặt nạ vùng ngữ cảnh chính là điều kiện `offset_mapping[i] is not None`: `src/qa/postprocess.py` dùng nó để chỉ chọn
span trong đoạn văn, không chọn vào câu hỏi hay token đặc biệt.

Nhãn. Gọi (a, b) là chỉ số token ngữ cảnh đầu/cuối của đáp án. Cửa sổ chứa trọn đáp án (w ≤ a và b < w + cap) gán
(P + a − w, P + b − w) với P = |q| + 1 + (1|2) là chỉ số token ngữ cảnh đầu tiên. Ngược lại, hoặc khi câu hỏi không có
đáp án (`is_impossible`), gán (0, 0): token `<s>` ở vị trí 0 đóng vai "không có đáp án" (kiểu SQuAD 2.0), và
postprocess dùng logit của nó làm s_null.

Tách từ (PhoBERT). Câu hỏi và ngữ cảnh đi qua `segmenter` trước khi mã hóa. Token được mã hóa trên văn bản tách từ nên
offset của token được đổi ngược về ngữ cảnh gốc bằng `TextAlignment` (src/qa/span_alignment.py); nhãn đáp án đi
theo chiều ngược lại: raw → segmented → token. Không dùng tách từ thì hai hệ tọa độ trùng nhau.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.qa.encoding import Encoder, PairLayout
from src.qa.span_alignment import (
    STATUS_UNALIGNED,
    TextAlignment,
    align_answer,
    align_texts,
    char_span_to_token_span,
)

DEFAULT_QUESTION_MAX_LEN = 64
FEATURE_KEYS = ("input_ids", "attention_mask", "offset_mapping", "example_id", "start_positions", "end_positions")

Segmenter = Callable[[str], str]


@dataclass(frozen=True)
class EncodedContext:
    """Ngữ cảnh đã mã hóa một lần để dùng lại cho mọi câu hỏi cùng ngữ cảnh.

    Attributes:
        ids: token id của cả ngữ cảnh (chưa có token đặc biệt).
        enc_offsets: offset ký tự mỗi token trên chuỗi đã đưa vào bộ mã hóa (tách từ nếu có).
        raw_offsets: offset ký tự mỗi token trên ngữ cảnh gốc; None nếu token chỉ phủ ký tự do bộ tách từ chèn.
        alignment: ánh xạ raw ↔ tách từ; None khi không tách từ.
    """

    ids: list[int]
    enc_offsets: list[tuple[int, int]]
    raw_offsets: list[tuple[int, int] | None]
    alignment: TextAlignment | None


def encode_context(context: str, encoder: Encoder, segmenter: Segmenter | None = None) -> EncodedContext:
    """Mã hóa ngữ cảnh gốc, tách từ trước nếu có `segmenter`, và đổi offset về tọa độ ký tự của ngữ cảnh gốc."""
    if segmenter is None:
        ids, offsets = encoder(context)
        return EncodedContext(ids, offsets, list(offsets), None)
    alignment = align_texts(context, segmenter(context))
    ids, offsets = encoder(alignment.segmented)
    raw_offsets = [alignment.seg_span_to_raw(s, e) for s, e in offsets]
    return EncodedContext(ids, offsets, raw_offsets, alignment)


def window_starts(num_tokens: int, capacity: int, stride: int) -> list[int]:
    """Chỉ số token ngữ cảnh bắt đầu mỗi cửa sổ: w_k = k·(capacity − stride), dừng khi cửa sổ phủ tới hết ngữ cảnh."""
    if capacity < 1:
        raise ValueError(f"Không còn chỗ cho ngữ cảnh: sức chứa {capacity} (tăng max_len hoặc giảm question_max_len)")
    if not 0 <= stride < capacity:
        raise ValueError(f"stride phải thuộc [0, {capacity}) với sức chứa {capacity}, nhận {stride}")
    starts = [0]
    while starts[-1] + capacity < num_tokens:
        starts.append(starts[-1] + capacity - stride)
    return starts


def answer_token_span(
    encoded: EncodedContext, raw_context: str, answer_text: str, answer_start: int
) -> tuple[tuple[int, int] | None, str]:
    """Chỉ số token (đầu, cuối) của đáp án trong `encoded.ids` và nhãn trạng thái ('ok'/'relocated'/'unaligned'...).

    Trạng thái thêm `*_mid_word` khi đáp án lệch ranh giới từ hoặc token (tức nhãn phải mở rộng ra token chạm vào).
    """
    found = align_answer(raw_context, answer_text, answer_start, encoded.alignment)
    if found.status == STATUS_UNALIGNED or found.seg_span is None:
        return None, STATUS_UNALIGNED
    span = char_span_to_token_span(encoded.enc_offsets, *found.seg_span)
    if span is None:
        return None, STATUS_UNALIGNED
    first, last, exact = span
    status = found.status
    if found.mid_word or not exact:
        status += "_mid_word"
    return (first, last), status


def build_features(
    sample: Mapping[str, Any],
    encoder: Encoder,
    layout: PairLayout,
    *,
    max_len: int,
    stride: int,
    segmenter: Segmenter | None = None,
    question_max_len: int = DEFAULT_QUESTION_MAX_LEN,
    encoded_context: EncodedContext | None = None,
    stats: Counter | None = None,
) -> list[dict[str, Any]]:
    """Tạo các feature (cửa sổ trượt) của một mẫu, mỗi feature đủ 6 trường ở `FEATURE_KEYS`.

    Args:
        sample: cần `qid`, `question`, `context`, `answers`, `answer_starts`, `is_impossible` (như
            `src.qa.data_utils.viquad_row_to_sample`). Dùng đáp án đầu tiên làm nhãn huấn luyện.
        encoder: hàm `(text) -> (ids, offsets)` (src/qa/encoding.py).
        layout: id token đặc biệt và kiểu ghép cặp.
        max_len, stride: độ dài tối đa cửa sổ và số token chồng lấp.
        segmenter: hàm tách từ (PhoBERT) hoặc None.
        question_max_len: số token câu hỏi tối đa; câu hỏi dài hơn bị cắt.
        encoded_context: kết quả `encode_context` đã tính trước (cache theo ngữ cảnh).
        stats: bộ đếm trạng thái căn nhãn (`ok`, `relocated`, `*_mid_word`, `unaligned`, `no_answer`).

    Returns:
        Danh sách feature, ít nhất một cho mỗi mẫu (kể cả ngữ cảnh rỗng).
    """
    context = str(sample["context"])
    encoded = encoded_context or encode_context(context, encoder, segmenter)
    question = str(sample["question"])
    q_ids = encoder(segmenter(question) if segmenter else question)[0][:question_max_len]

    capacity = max_len - len(q_ids) - layout.num_special
    starts = window_starts(len(encoded.ids), capacity, stride)

    span: tuple[int, int] | None = None
    answers, answer_starts = list(sample.get("answers") or []), list(sample.get("answer_starts") or [])
    if sample.get("is_impossible") or not answers:
        status = "no_answer"
    else:
        start_char = int(answer_starts[0]) if answer_starts else -1
        span, status = answer_token_span(encoded, context, str(answers[0]), start_char)
    if stats is not None:
        stats[status] += 1

    prefix = [layout.cls_id, *q_ids, *layout.between]
    prefix_offsets: list[tuple[int, int] | None] = [None] * len(prefix)
    features: list[dict[str, Any]] = []
    for w in starts:
        chunk_ids = encoded.ids[w : w + capacity]
        input_ids = prefix + chunk_ids + [layout.sep_id]
        offsets = prefix_offsets + encoded.raw_offsets[w : w + capacity] + [None]
        start_pos = end_pos = 0
        if span is not None and w <= span[0] and span[1] < w + len(chunk_ids):
            start_pos = len(prefix) + span[0] - w
            end_pos = len(prefix) + span[1] - w
        features.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "offset_mapping": offsets,
                "example_id": str(sample["qid"]),
                "start_positions": start_pos,
                "end_positions": end_pos,
            }
        )
    return features


def build_dataset_features(
    samples: Iterable[Mapping[str, Any]],
    encoder: Encoder,
    layout: PairLayout,
    *,
    max_len: int,
    stride: int,
    segmenter: Segmenter | None = None,
    question_max_len: int = DEFAULT_QUESTION_MAX_LEN,
) -> tuple[list[dict[str, Any]], dict[str, str], Counter]:
    """Tạo feature cho cả tập mẫu, mã hóa mỗi ngữ cảnh khác nhau đúng một lần.

    Returns:
        (features, contexts, stats) với `contexts` là `qid -> ngữ cảnh gốc` (đầu vào của postprocess) và `stats`
        đếm trạng thái căn nhãn của từng câu hỏi.
    """
    cache: dict[str, EncodedContext] = {}
    features: list[dict[str, Any]] = []
    contexts: dict[str, str] = {}
    stats: Counter = Counter()
    for sample in samples:
        context = str(sample["context"])
        if context not in cache:
            cache[context] = encode_context(context, encoder, segmenter)
        contexts[str(sample["qid"])] = context
        features.extend(
            build_features(
                sample, encoder, layout, max_len=max_len, stride=stride, segmenter=segmenter,
                question_max_len=question_max_len, encoded_context=cache[context], stats=stats,
            )
        )
    return features, contexts, stats


def count_windows(features: Sequence[Mapping[str, Any]]) -> Counter:
    """Số cửa sổ của mỗi câu hỏi (`example_id -> số feature`), để kiểm tra đoạn dài bị chia đúng."""
    return Counter(str(f["example_id"]) for f in features)
