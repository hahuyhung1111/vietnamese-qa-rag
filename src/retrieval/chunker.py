"""Bộ phân đoạn văn bản dài đa miền bảo toàn tiêu đề gốc (T016).

Người sở hữu: Nguyễn Bảo Duy

Cắt các văn bản dài thuộc miền Bách khoa (Wikipedia / UIT-ViQuAD 2.0),
Pháp luật (Zalo AI Legal) và Giáo dục (Quy chế đào tạo ĐHQGHN - QĐ 3626)
theo cửa sổ trượt âm tiết có chồng lấp (`chunk_size`, `chunk_overlap`), đồng thời
bảo đảm mọi đoạn con (`CorpusChunk`) đều giữ nguyên tiêu đề gốc `title` và tuân thủ
đầy đủ hợp đồng schema trong `specs/001-vietnamese-qa-rag/data-model.md`.
"""

from __future__ import annotations

import re
from typing import Any

from src.retrieval.tokenizers import normalize_nfc
from src.runtime import validate_corpus_chunk

_CHAPTER_RE = re.compile(r"^(?:CHƯƠNG|Chương)\s+[IVXLCDM0-9]+[^\n]*", flags=re.UNICODE)
_ARTICLE_RE = re.compile(r"^(?:Điều|ĐIỀU)\s+(\d+[a-zA-Z]?)\s*[\.:]?\s*([^\n]*)", flags=re.UNICODE)


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Kiểm tra tính hợp lệ của tham số cửa sổ phân đoạn."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size phải là số nguyên >= 1, nhận được {chunk_size!r}")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError(f"chunk_overlap phải là số nguyên >= 0, nhận được {chunk_overlap!r}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) phải nhỏ hơn chunk_size ({chunk_size})"
        )


def chunk_text(
    text: str,
    *,
    chunk_size: int = 384,
    chunk_overlap: int = 50,
) -> list[str]:
    r"""Chia một chuỗi văn bản thành các đoạn con có chồng lấp theo số âm tiết/từ cách khoảng trắng.

    Cơ chế cửa sổ trượt:
        Cho văn bản gồm :math:`L` đơn vị tách theo khoảng trắng, kích thước cửa sổ :math:`W = \text{chunk\_size}`,
        độ chồng lấp :math:`O = \text{chunk\_overlap}` và bước trượt :math:`S = W - O`:

        - Nếu :math:`L \le W`: giữ nguyên 1 đoạn duy nhất.
        - Nếu :math:`L > W`: cắt các đoạn tại vị trí bắt đầu :math:`0, S, 2S, \dots` với độ dài tối đa :math:`W`,
          dừng ngay khi cửa sổ đã chạm tới cuối văn bản (:math:`\text{start} + W \ge L`).

    Args:
        text: Văn bản tiếng Việt đầu vào.
        chunk_size: Số từ/âm tiết tối đa mỗi đoạn con (mặc định 384).
        chunk_overlap: Số từ/âm tiết chồng lấp giữa hai đoạn liên tiếp (mặc định 50).

    Returns:
        Danh sách chuỗi đoạn con đã chuẩn hóa Unicode NFC; trả về `[]` nếu `text` rỗng.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)
    cleaned = normalize_nfc(text)
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) <= chunk_size:
        return [cleaned]

    step = chunk_size - chunk_overlap
    pieces: list[str] = []
    start = 0
    total_words = len(words)

    while start < total_words:
        end = min(start + chunk_size, total_words)
        pieces.append(" ".join(words[start:end]))
        if end >= total_words:
            break
        start += step

    return pieces


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    domain: str,
    source: str,
    *,
    chunk_size: int = 384,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Phân đoạn một văn bản thành danh sách `CorpusChunk` chuẩn hợp đồng và bảo toàn `title`.

    Quy ước định danh: `<domain>_<doc_id>_<chunk_idx>` (ví dụ `law_01824_0`, `law_01824_1`).
    Mọi đoạn con được tạo ra đều giữ nguyên `title` gốc đã chuẩn hóa NFC và được kiểm định
    qua `validate_corpus_chunk`.

    Args:
        doc_id: Mã định danh gốc của văn bản (không kèm tiền tố miền).
        title: Tiêu đề bài viết Wikipedia hoặc `<Tên văn bản> - <Chương/Điều>`.
        text: Nội dung văn bản gốc.
        domain: Miền tài liệu (`"wiki"`, `"law"`, hoặc `"edu"`).
        source: Nguồn gốc dữ liệu hoặc URL văn bản.
        chunk_size: Kích thước cửa sổ cắt đoạn (số âm tiết/từ).
        chunk_overlap: Độ chồng lấp giữa hai đoạn liên tiếp.

    Returns:
        Danh sách dict chuẩn `CorpusChunk`.
    """
    clean_doc_id = normalize_nfc(str(doc_id)).strip()
    clean_title = normalize_nfc(title)
    clean_source = normalize_nfc(source)

    if not clean_doc_id:
        raise ValueError("doc_id không được rỗng")
    if not clean_title:
        raise ValueError(f"title không được rỗng cho doc_id={clean_doc_id!r}")

    text_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not text_chunks:
        return []

    prefix = f"{domain}_"
    base_id = clean_doc_id if clean_doc_id.startswith(prefix) else f"{prefix}{clean_doc_id}"

    chunks: list[dict[str, Any]] = []
    for idx, piece in enumerate(text_chunks):
        chunk = validate_corpus_chunk(
            {
                "id": f"{base_id}_{idx}",
                "title": clean_title,
                "text": piece,
                "domain": domain,
                "source": clean_source,
            }
        )
        chunks.append(chunk)
    return chunks


def chunk_legal_article(
    doc_id: str,
    law_name: str,
    article_title: str,
    text: str,
    source: str,
    *,
    chunk_size: int = 384,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Phân đoạn một điều luật Zalo Legal và bảo toàn tiêu đề `<Tên văn bản> - <Điều>`."""
    clean_law = normalize_nfc(law_name)
    clean_article = normalize_nfc(article_title)

    if clean_law and clean_article and clean_article not in clean_law:
        full_title = f"{clean_law} - {clean_article}"
    else:
        full_title = clean_law or clean_article or f"Văn bản pháp luật {doc_id}"

    return chunk_document(
        doc_id=doc_id,
        title=full_title,
        text=text,
        domain="law",
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def parse_vnu_regulation_articles(
    raw_text: str,
    *,
    title_prefix: str = "Quy chế đào tạo ĐHQGHN (QĐ 3626)",
    source: str = "QĐ 3626/QĐ-ĐHQGHN",
    doc_prefix: str = "qd3626",
    chunk_size: int = 384,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Tách văn bản Quy chế đào tạo ĐHQGHN theo cấu trúc Chương/Điều và cắt đoạn giữ tiêu đề.

    Args:
        raw_text: Toàn văn quy chế đã trích xuất từ PDF/HTML/TXT.
        title_prefix: Tiền tố tên văn bản gắn lên mọi tiêu đề điều khoản.
        source: Nguồn văn bản (mặc định `"QĐ 3626/QĐ-ĐHQGHN"`).
        doc_prefix: Tiền tố mã tài liệu cho `chunk.id` (mặc định `"qd3626"`).
        chunk_size: Kích thước cửa sổ cắt đoạn.
        chunk_overlap: Độ chồng lấp giữa các đoạn.

    Returns:
        Danh sách `CorpusChunk` thuộc miền `"edu"`.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return []

    lines = [line.strip() for line in raw_text.splitlines()]
    current_chapter = ""
    current_article_num: str | None = None
    current_article_heading = ""
    buffer: list[str] = []
    articles: list[tuple[str, str, str]] = []

    def _flush() -> None:
        nonlocal current_article_num, current_article_heading, buffer
        if current_article_num is not None and buffer:
            body = " ".join(buffer).strip()
            if body:
                if current_chapter:
                    full_title = f"{title_prefix} - {current_chapter} - {current_article_heading}"
                else:
                    full_title = f"{title_prefix} - {current_article_heading}"
                articles.append((f"{doc_prefix}_d{current_article_num.lower()}", full_title, body))
        buffer = []

    for raw_line in lines:
        line = normalize_nfc(raw_line)
        if not line:
            continue

        if _CHAPTER_RE.match(line):
            _flush()
            current_article_num = None
            current_chapter = line
            continue

        art_match = _ARTICLE_RE.match(line)
        if art_match:
            _flush()
            current_article_num = art_match.group(1)
            art_desc = art_match.group(2).strip()
            current_article_heading = (
                f"Điều {current_article_num}"
                if not art_desc
                else f"Điều {current_article_num}. {art_desc}"
            )
            buffer.append(line)
            continue

        if current_article_num is not None:
            buffer.append(line)

    _flush()

    chunks: list[dict[str, Any]] = []
    for doc_id, full_title, body in articles:
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=full_title,
                text=body,
                domain="edu",
                source=source,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks
