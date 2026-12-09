r"""Bộ truy hồi từ khóa thưa Okapi BM25 tự cài đặt từ đầu (T018).

Người sở hữu: Nguyễn Bảo Duy

Công thức toán học (Okapi BM25 với Robertson–Zaragoza IDF):
-----------------------------------------------------------
Cho kho gồm :math:`N` đoạn tài liệu :math:`\{d_0, d_1, \dots, d_{N-1}\}` có độ dài
(tính theo số token sau bước tách âm tiết hoặc tách từ) lần lượt là :math:`|d_i|` và
độ dài trung bình toàn kho:

.. math::

   \text{avgdl} = \frac{1}{N} \sum_{i=0}^{N-1} |d_i|

Với mỗi từ khóa :math:`t` xuất hiện trong :math:`n_t` tài liệu (document frequency):

1. **Nghịch đảo tần suất tài liệu Robertson–Zaragoza (không âm)**:

   .. math::

      \text{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)

2. **Điểm tương đồng BM25 giữa truy vấn :math:`q` và tài liệu :math:`d`**:

   .. math::

      \text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot
      \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \dfrac{|d|}{\text{avgdl}}\right)}

   Trong đó:
   - :math:`f(t, d)` là số lần xuất hiện (term frequency) của từ :math:`t` trong tài liệu :math:`d`.
   - :math:`k_1 > 0` điều chỉnh độ bão hòa tần suất từ (mặc định :math:`k_1 = 1.5`).
   - :math:`b \in [0, 1]` điều chỉnh mức chuẩn hóa độ dài tài liệu (mặc định :math:`b = 0.75`).

Cài đặt sử dụng chỉ mục ngược `inverted_index: dict[str, list[tuple[int, int]]]` lưu
danh sách `(doc_idx, tf)` để chỉ duyệt các tài liệu thực sự chứa từ khóa truy vấn.
"""

from __future__ import annotations

import math
import pickle
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval.base import validate_retrieval_candidates
from src.retrieval.tokenizers import SegmenterBackend, TokenizerMode, VietnameseTokenizer


class BM25Retriever:
    """Bộ truy hồi Okapi BM25 tự cài đặt tuân thủ Protocol `Retriever`."""

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer_mode: TokenizerMode = "syllable",
        word_segmenter: SegmenterBackend = "auto",
        vncorenlp_dir: str | None = None,
        segmenter: Callable[[str], str] | None = None,
        include_title: bool = True,
    ) -> None:
        """Khởi tạo và lập chỉ mục ngược BM25 trên danh sách `CorpusChunk`.

        Args:
            chunks: Danh sách đoạn tài liệu chuẩn `CorpusChunk` (`id`, `title`, `text`).
            k1: Hệ số bão hòa term frequency (`k1 > 0`, mặc định `1.5`).
            b: Hệ số chuẩn hóa độ dài tài liệu (`0 <= b <= 1`, mặc định `0.75`).
            tokenizer_mode: `"syllable"` (âm tiết) hoặc `"word"` (tách từ tiếng Việt).
            word_segmenter: Backend tách từ (`"auto"`, `"py_vncorenlp"`, `"underthesea"`).
            vncorenlp_dir: Đường dẫn thư mục VnCoreNLP (nếu cần).
            segmenter: Hàm tách từ tùy chỉnh `(str) -> str` phục vụ kiểm thử.
            include_title: Nếu `True`, ghép `title` vào đầu `text` khi lập chỉ mục.
        """
        if k1 <= 0.0:
            raise ValueError(f"Tham số k1 phải > 0, nhận được {k1!r}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"Tham số b phải nằm trong [0, 1], nhận được {b!r}")

        self.k1: float = float(k1)
        self.b: float = float(b)
        self.tokenizer_mode: TokenizerMode = tokenizer_mode
        self.word_segmenter: SegmenterBackend = word_segmenter
        self.vncorenlp_dir: str | None = vncorenlp_dir
        self.include_title: bool = bool(include_title)

        self.tokenizer = VietnameseTokenizer(
            mode=tokenizer_mode,
            backend=word_segmenter,
            vncorenlp_dir=vncorenlp_dir,
            segmenter=segmenter,
        )

        self.doc_ids: list[str] = []
        self.doc_lengths: list[int] = []
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        # Bộ đệm mảng NumPy nội bộ tăng tốc tính điểm BM25 trên kho >100k đoạn (cùng công thức toán học)
        self._doc_norm: np.ndarray = np.zeros(0, dtype=np.float64)
        self._postings_np: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        self._build_index(chunks)

    def _compose_doc_text(self, chunk: Mapping[str, Any]) -> str:
        """Kết hợp tiêu đề và nội dung đoạn văn theo cờ `include_title`."""
        text = str(chunk.get("text", ""))
        if not self.include_title:
            return text
        title = str(chunk.get("title", "")).strip()
        return f"{title} {text}".strip() if title else text

    def _build_index(self, chunks: Sequence[Mapping[str, Any]]) -> None:
        """Xây dựng chỉ mục ngược, mảng độ dài tài liệu và bảng Robertson–Zaragoza IDF."""
        total_length = 0
        seen_ids: set[str] = set()

        for chunk in chunks:
            chunk_id = str(chunk["id"])
            if chunk_id in seen_ids:
                raise ValueError(f"BM25Retriever nhận được chunk_id trùng lặp: {chunk_id!r}")
            seen_ids.add(chunk_id)

            doc_idx = len(self.doc_ids)
            self.doc_ids.append(chunk_id)

            tokens = self.tokenizer.tokenize(self._compose_doc_text(chunk))
            dl = len(tokens)
            self.doc_lengths.append(dl)
            total_length += dl

            term_freqs = Counter(tokens)
            for term, tf in term_freqs.items():
                self.inverted_index.setdefault(term, []).append((doc_idx, tf))

        num_docs = len(self.doc_ids)
        self.avgdl = (float(total_length) / float(num_docs)) if num_docs > 0 else 0.0

        for term, postings in self.inverted_index.items():
            df = len(postings)
            # Công thức Robertson–Zaragoza IDF: ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
            self.idf[term] = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

        self._build_numpy_cache()

    def _build_numpy_cache(self) -> None:
        """Chuẩn bị mảng NumPy cho chỉ mục ngược và hệ số chuẩn hóa độ dài tài liệu."""
        num_docs = len(self.doc_ids)
        if num_docs == 0 or self.avgdl <= 0.0:
            self._doc_norm = np.zeros(0, dtype=np.float64)
            self._postings_np = {}
            return

        dl_arr = np.asarray(self.doc_lengths, dtype=np.float64)
        self._doc_norm = self.k1 * (1.0 - self.b + self.b * (dl_arr / self.avgdl))
        self._postings_np = {
            term: (
                np.fromiter((doc_idx for doc_idx, _ in postings), dtype=np.int32, count=len(postings)),
                np.fromiter((tf for _, tf in postings), dtype=np.float64, count=len(postings)),
            )
            for term, postings in self.inverted_index.items()
        }

    def _score_query_tokens_array(self, query_tokens: Sequence[str]) -> np.ndarray:
        """Tính vector điểm BM25 kích thước `(N,)` bằng NumPy theo đúng công thức Okapi BM25."""
        num_docs = len(self.doc_ids)
        scores = np.zeros(num_docs, dtype=np.float64)
        if not query_tokens or num_docs == 0 or self.avgdl <= 0.0:
            return scores

        k1_plus_1 = self.k1 + 1.0
        doc_norm = self._doc_norm
        postings_np = self._postings_np
        idf_map = self.idf

        for term in query_tokens:
            entry = postings_np.get(term)
            if entry is None:
                continue
            doc_idx_arr, tf_arr = entry
            idf_t = idf_map[term]
            term_scores = idf_t * (tf_arr * k1_plus_1) / (tf_arr + doc_norm[doc_idx_arr])
            scores[doc_idx_arr] += term_scores

        return scores

    def score_query_tokens(self, query_tokens: Sequence[str]) -> dict[int, float]:
        """Tính điểm BM25 cho toàn bộ tài liệu chứa ít nhất một token trong `query_tokens`."""
        scores_arr = self._score_query_tokens_array(query_tokens)
        nonzero_idx = np.flatnonzero(scores_arr > 0.0)
        return {int(idx): float(scores_arr[idx]) for idx in nonzero_idx}

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi tối đa `k` cặp `(chunk_id, bm25_score)` sắp xếp giảm dần theo điểm BM25."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

        if not isinstance(query, str) or not query.strip():
            return []

        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []

        scores_arr = self._score_query_tokens_array(query_tokens)
        nonzero_idx = np.flatnonzero(scores_arr > 0.0)
        if nonzero_idx.size == 0:
            return []

        nonzero_scores = scores_arr[nonzero_idx]
        if nonzero_idx.size > k:
            # Dùng argpartition O(M) để chỉ chọn top-k thay vì sắp xếp toàn bộ >100k tài liệu
            top_rel = np.argpartition(-nonzero_scores, k - 1)[:k]
            cand_indices = nonzero_idx[top_rel]
        else:
            cand_indices = nonzero_idx

        ranked = [
            (self.doc_ids[int(doc_idx)], float(scores_arr[int(doc_idx)]))
            for doc_idx in cand_indices
            if math.isfinite(float(scores_arr[int(doc_idx)]))
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return validate_retrieval_candidates(query, ranked[:k], k=k)

    def save(self, path: str | Path) -> None:
        """Lưu toàn bộ chỉ mục ngược, thống kê độ dài và siêu tham số BM25 ra tệp nhị phân."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "tokenizer_mode": self.tokenizer_mode,
            "word_segmenter": self.word_segmenter,
            "vncorenlp_dir": self.vncorenlp_dir,
            "include_title": self.include_title,
            "doc_ids": self.doc_ids,
            "doc_lengths": self.doc_lengths,
            "inverted_index": self.inverted_index,
            "idf": self.idf,
            "avgdl": self.avgdl,
        }
        with file_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        segmenter: Callable[[str], str] | None = None,
    ) -> BM25Retriever:
        """Nạp lại `BM25Retriever` đã lưu từ đĩa mà không cần lập chỉ mục lại."""
        file_path = Path(path)
        with file_path.open("rb") as f:
            payload = pickle.load(f)

        obj = cls.__new__(cls)
        obj.k1 = float(payload["k1"])
        obj.b = float(payload["b"])
        obj.tokenizer_mode = payload["tokenizer_mode"]
        obj.word_segmenter = payload["word_segmenter"]
        obj.vncorenlp_dir = payload.get("vncorenlp_dir")
        obj.include_title = bool(payload.get("include_title", True))
        obj.tokenizer = VietnameseTokenizer(
            mode=obj.tokenizer_mode,
            backend=obj.word_segmenter,
            vncorenlp_dir=obj.vncorenlp_dir,
            segmenter=segmenter,
        )
        obj.doc_ids = list(payload["doc_ids"])
        obj.doc_lengths = list(payload["doc_lengths"])
        obj.inverted_index = dict(payload["inverted_index"])
        obj.idf = dict(payload["idf"])
        obj.avgdl = float(payload["avgdl"])
        obj._build_numpy_cache()
        return obj
