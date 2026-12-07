"""Giao diện công khai của phân hệ Kho tài liệu & Truy hồi đa miền `src/retrieval/` (T023).

Người sở hữu: Nguyễn Bảo Duy

Xuất các thành phần nền tảng (Protocol `Retriever`, bộ tách từ tiếng Việt, bộ phân đoạn giữ tiêu đề,
pipeline chuẩn hóa kho chống rò rỉ) và tự động nạp thêm 4 cấp độ truy hồi (BM25, Dense, Hybrid RRF,
Cross-Encoder Reranker) khi các mô-đun tương ứng sẵn sàng.
"""

from __future__ import annotations

from src.retrieval.base import Retriever, validate_retrieval_candidates
from src.retrieval.chunker import (
    chunk_document,
    chunk_legal_article,
    chunk_text,
    parse_vnu_regulation_articles,
)
from src.retrieval.corpus_builder import (
    assert_no_data_leakage,
    build_corpus_pipeline,
    build_edu_domain,
    build_edu_eval_samples,
    build_viquad_domain,
    build_wikipedia_distractors,
    build_zalo_legal_domain,
    normalize_question_key,
    split_wiki_titles,
    write_split_ids,
)
from src.retrieval.tokenizers import (
    VietnameseTokenizer,
    normalize_nfc,
    segment_vietnamese_words,
    tokenize,
    tokenize_syllable,
    tokenize_word,
)

__all__: list[str] = [
    "Retriever",
    "validate_retrieval_candidates",
    "VietnameseTokenizer",
    "normalize_nfc",
    "segment_vietnamese_words",
    "tokenize",
    "tokenize_syllable",
    "tokenize_word",
    "chunk_text",
    "chunk_document",
    "chunk_legal_article",
    "parse_vnu_regulation_articles",
    "normalize_question_key",
    "split_wiki_titles",
    "assert_no_data_leakage",
    "write_split_ids",
    "build_viquad_domain",
    "build_wikipedia_distractors",
    "build_zalo_legal_domain",
    "build_edu_domain",
    "build_edu_eval_samples",
    "build_corpus_pipeline",
]

# Tự động xuất 4 cấp độ truy hồi sau khi Wave 3 (T018, T019, T021, T022) được cài đặt
try:
    from src.retrieval.bm25 import BM25Retriever

    __all__.append("BM25Retriever")
except ImportError:
    pass

try:
    from src.retrieval.dense import DenseRetriever

    __all__.append("DenseRetriever")
except ImportError:
    pass

try:
    from src.retrieval.hybrid import HybridRRFRetriever

    __all__.append("HybridRRFRetriever")
except ImportError:
    pass

try:
    from src.retrieval.reranker import CrossEncoderReranker

    __all__.append("CrossEncoderReranker")
except ImportError:
    pass
