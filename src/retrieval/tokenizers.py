"""Chuẩn hóa Unicode NFC và tách đơn vị từ tiếng Việt cho phân hệ truy hồi (T014).

Người sở hữu: Nguyễn Bảo Duy

Cung cấp hai chế độ tách đơn vị từ (tokenization) tiếng Việt phục vụ đối sánh ablation
trên BM25 và tiền xử lý đầu vào cho Bi-encoder DPR (`vinai/phobert-base-v2`):
1. `syllable`: Chuẩn hóa Unicode NFC, hạ chữ thường và tách theo âm tiết / số liệu tiếng Việt.
2. `word`: Chuẩn hóa Unicode NFC và tách từ ghép tiếng Việt nối bằng dấu gạch dưới (`_`)
   thông qua `py_vncorenlp` (RDRSegmenter) kèm cơ chế dự phòng sang `underthesea`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from typing import Any, Literal

logger = logging.getLogger(__name__)

TokenizerMode = Literal["syllable", "word"]
SegmenterBackend = Literal["auto", "py_vncorenlp", "underthesea"]

VALID_TOKENIZER_MODES: frozenset[str] = frozenset({"syllable", "word"})
VALID_SEGMENTER_BACKENDS: frozenset[str] = frozenset({"auto", "py_vncorenlp", "underthesea"})

_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)
# Khớp âm tiết/số tiếng Việt (bỏ dấu câu và dấu gạch dưới đơn lẻ)
_SYLLABLE_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
# Khớp từ đơn hoặc từ ghép tiếng Việt nối bằng dấu '_' sau bước word segmentation
_WORD_TOKEN_RE = re.compile(r"[^\W_]+(?:_[^\W_]+)*", flags=re.UNICODE)

# Bộ đệm singleton cho VnCoreNLP (tránh khởi tạo lại JVM nhiều lần trong cùng tiến trình)
_VNCORENLP_CACHE: dict[str, Any] = {}


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về dạng Unicode NFC và gộp khoảng trắng thừa.

    Args:
        text: Chuỗi văn bản tiếng Việt đầu vào.

    Returns:
        Chuỗi đã chuẩn hóa Unicode NFC và rút gọn khoảng trắng liên tiếp thành một dấu cách.
    """
    if not isinstance(text, str):
        raise TypeError(f"Kỳ vọng chuỗi str, nhận được {type(text).__name__}")
    nfc_text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", nfc_text).strip()


def _load_vncorenlp_segmenter(save_dir: str | None = None) -> Callable[[str], str] | None:
    """Nạp bộ tách từ `py_vncorenlp` (annotator `wseg`); trả về `None` nếu không khả dụng."""
    cache_key = save_dir or "__default__"
    if cache_key in _VNCORENLP_CACHE:
        model = _VNCORENLP_CACHE[cache_key]
        if model is None:
            return None
        return lambda s: " ".join(model.word_segment(s))

    try:
        import py_vncorenlp

        kwargs: dict[str, Any] = {"annotators": ["wseg"]}
        if save_dir is not None:
            kwargs["save_dir"] = save_dir
        model = py_vncorenlp.VnCoreNLP(**kwargs)
        _VNCORENLP_CACHE[cache_key] = model
        return lambda s: " ".join(model.word_segment(s))
    except Exception as exc:  # pragma: no cover - phụ thuộc môi trường JVM/py_vncorenlp
        logger.debug("Không thể khởi tạo py_vncorenlp (%s); sẽ thử fallback underthesea.", exc)
        _VNCORENLP_CACHE[cache_key] = None
        return None


def _load_underthesea_segmenter() -> Callable[[str], str] | None:
    """Nạp bộ tách từ dự phòng `underthesea.word_tokenize(..., format='text')`."""
    try:
        from underthesea import word_tokenize

        return lambda s: str(word_tokenize(s, format="text"))
    except Exception as exc:  # pragma: no cover - phụ thuộc cài đặt underthesea
        logger.debug("Không thể nạp underthesea (%s).", exc)
        return None


def segment_vietnamese_words(
    text: str,
    *,
    backend: SegmenterBackend = "auto",
    vncorenlp_dir: str | None = None,
    segmenter: Callable[[str], str] | None = None,
) -> str:
    """Tách từ tiếng Việt nối âm tiết bằng dấu gạch dưới (`_`).

    Thứ tự ưu tiên khi `backend="auto"`:
        1. Hàm `segmenter` truyền trực tiếp (nếu có).
        2. `py_vncorenlp` (`VnCoreNLP(annotators=["wseg"])`).
        3. `underthesea` (`word_tokenize(text, format="text")`).
        4. Giữ nguyên văn bản đã chuẩn hóa NFC nếu cả hai thư viện đều không khả dụng.

    Args:
        text: Văn bản tiếng Việt đầu vào.
        backend: Bộ tách từ muốn dùng (`"auto"`, `"py_vncorenlp"`, `"underthesea"`).
        vncorenlp_dir: Đường dẫn thư mục mô hình VnCoreNLP tùy chọn.
        segmenter: Hàm tách từ tùy chỉnh `(str) -> str` phục vụ kiểm thử đơn vị.

    Returns:
        Chuỗi tiếng Việt đã chuẩn hóa NFC và nối từ ghép bằng `_`.
    """
    if backend not in VALID_SEGMENTER_BACKENDS:
        raise ValueError(
            f"backend={backend!r} không hợp lệ; giá trị cho phép: {sorted(VALID_SEGMENTER_BACKENDS)}"
        )

    cleaned = normalize_nfc(text)
    if not cleaned:
        return ""

    if segmenter is not None:
        return normalize_nfc(segmenter(cleaned))

    if backend in {"auto", "py_vncorenlp"}:
        vncore_fn = _load_vncorenlp_segmenter(save_dir=vncorenlp_dir)
        if vncore_fn is not None:
            return normalize_nfc(vncore_fn(cleaned))
        if backend == "py_vncorenlp":
            logger.warning("py_vncorenlp không khả dụng; chuyển dự phòng sang underthesea.")

    if backend in {"auto", "py_vncorenlp", "underthesea"}:
        uts_fn = _load_underthesea_segmenter()
        if uts_fn is not None:
            return normalize_nfc(uts_fn(cleaned))

    logger.warning(
        "Cả py_vncorenlp và underthesea đều không khả dụng; tạm dùng tách theo âm tiết NFC."
    )
    return cleaned


def tokenize_syllable(text: str) -> list[str]:
    """Tách văn bản tiếng Việt theo đơn vị âm tiết (syllable) sau chuẩn hóa NFC và hạ chữ thường.

    Args:
        text: Chuỗi văn bản tiếng Việt.

    Returns:
        Danh sách các âm tiết/số viết thường đã loại bỏ dấu câu.
    """
    cleaned = normalize_nfc(text).lower()
    if not cleaned:
        return []
    return _SYLLABLE_TOKEN_RE.findall(cleaned)


def tokenize_word(
    text: str,
    *,
    backend: SegmenterBackend = "auto",
    vncorenlp_dir: str | None = None,
    segmenter: Callable[[str], str] | None = None,
) -> list[str]:
    """Tách văn bản tiếng Việt theo đơn vị từ (word) giữ nguyên dấu nối `_` trong từ ghép.

    Args:
        text: Chuỗi văn bản tiếng Việt.
        backend: Bộ tách từ (`"auto"`, `"py_vncorenlp"`, `"underthesea"`).
        vncorenlp_dir: Đường dẫn thư mục VnCoreNLP (nếu cần).
        segmenter: Hàm tách từ tùy chỉnh `(str) -> str` (ưu tiên cao nhất).

    Returns:
        Danh sách token từ viết thường (ví dụ `["đại_học", "quốc_gia", "hà_nội"]`).
    """
    segmented = segment_vietnamese_words(
        text,
        backend=backend,
        vncorenlp_dir=vncorenlp_dir,
        segmenter=segmenter,
    ).lower()
    if not segmented:
        return []
    return _WORD_TOKEN_RE.findall(segmented)


def tokenize(
    text: str,
    mode: TokenizerMode = "syllable",
    *,
    backend: SegmenterBackend = "auto",
    vncorenlp_dir: str | None = None,
    segmenter: Callable[[str], str] | None = None,
) -> list[str]:
    """Hàm tiện ích tách token tiếng Việt thống nhất theo chế độ `syllable` hoặc `word`."""
    if mode not in VALID_TOKENIZER_MODES:
        raise ValueError(
            f"Chế độ tách từ không hợp lệ: {mode!r}. Giá trị cho phép: {sorted(VALID_TOKENIZER_MODES)}"
        )
    if mode == "syllable":
        return tokenize_syllable(text)
    return tokenize_word(
        text,
        backend=backend,
        vncorenlp_dir=vncorenlp_dir,
        segmenter=segmenter,
    )


class VietnameseTokenizer:
    """Bộ tách đơn vị từ tiếng Việt có trạng thái cấu hình cố định cho BM25 và DPR."""

    def __init__(
        self,
        mode: TokenizerMode = "syllable",
        *,
        backend: SegmenterBackend = "auto",
        vncorenlp_dir: str | None = None,
        segmenter: Callable[[str], str] | None = None,
    ) -> None:
        if mode not in VALID_TOKENIZER_MODES:
            raise ValueError(
                f"Chế độ tách từ không hợp lệ: {mode!r}. Giá trị cho phép: {sorted(VALID_TOKENIZER_MODES)}"
            )
        if backend not in VALID_SEGMENTER_BACKENDS:
            raise ValueError(
                f"backend={backend!r} không hợp lệ; giá trị cho phép: {sorted(VALID_SEGMENTER_BACKENDS)}"
            )
        self.mode: TokenizerMode = mode
        self.backend: SegmenterBackend = backend
        self.vncorenlp_dir: str | None = vncorenlp_dir
        self._segmenter: Callable[[str], str] | None = segmenter

    def segment(self, text: str) -> str:
        """Trả về chuỗi đã chuẩn hóa NFC (và tách từ nối `_` nếu `mode == 'word'`)."""
        if self.mode == "word":
            return segment_vietnamese_words(
                text,
                backend=self.backend,
                vncorenlp_dir=self.vncorenlp_dir,
                segmenter=self._segmenter,
            )
        return normalize_nfc(text)

    def tokenize(self, text: str) -> list[str]:
        """Tách chuỗi tiếng Việt thành danh sách token theo cấu hình của bộ tách từ."""
        return tokenize(
            text,
            mode=self.mode,
            backend=self.backend,
            vncorenlp_dir=self.vncorenlp_dir,
            segmenter=self._segmenter,
        )

    def __call__(self, text: str) -> list[str]:
        return self.tokenize(text)
