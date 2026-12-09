r"""Bộ truy hồi ngữ nghĩa dày DenseRetriever hỗ trợ BAAI/bge-m3 zero-shot và Bi-encoder DPR + FAISS (T019).

Người sở hữu: Nguyễn Bảo Duy

Chuẩn hóa L2 mọi vector truy vấn :math:`\hat{q} = q / \|q\|_2` và đoạn văn
:math:`\hat{p} = p / \|p\|_2` để chỉ mục tích vô hướng chính xác `faiss.IndexFlatIP`
tính trực tiếp độ tương đồng cosine:

.. math::

   \text{sim}_{\cos}(q, p) = \langle \hat{q}, \hat{p} \rangle \in [-1, 1]

Hỗ trợ 2 chế độ mã hóa:
1. `zero_shot`: Mã hóa bằng mô hình đa ngôn ngữ `BAAI/bge-m3` (`fp16`, `max_len=512`).
2. `dpr`: Nạp hai nhánh (hoặc một nhánh chia sẻ) Bi-encoder DPR huấn luyện từ `vinai/phobert-base-v2`
   (`max_len=256`, tách từ tiếng Việt, mean/cls pooling + chuẩn hóa L2).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.retrieval.base import validate_retrieval_candidates
from src.retrieval.tokenizers import SegmenterBackend, normalize_nfc, segment_vietnamese_words

DenseMode = Literal["zero_shot", "dpr"]
EncodeFn = Callable[[list[str]], np.ndarray]

_ALNUM_RE = re.compile(r"[^\W_]", flags=re.UNICODE)


def l2_normalize_embeddings(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Chuẩn hóa L2 từng hàng của ma trận vector `float32` kích thước `(N, D)`."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    normalized = arr / safe_norms
    # Giữ vector toàn 0 nguyên trạng nếu chuẩn bằng 0
    zero_mask = (norms <= eps).squeeze(axis=1)
    if np.any(zero_mask):
        normalized[zero_mask] = 0.0
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _mean_or_cls_pool(last_hidden_state: Any, attention_mask: Any, pooling: str = "mean") -> Any:
    """Gộp vector đầu ra Transformer theo chế độ `mean` (có mặt nạ padding) hoặc `cls`."""
    if pooling == "cls":
        return last_hidden_state[:, 0]
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def _build_hf_encoder_fn(
    model_path: str | Path,
    *,
    max_len: int = 256,
    batch_size: int = 64,
    fp16: bool = True,
    pooling: str = "mean",
    word_segment: bool = False,
    word_segmenter: SegmenterBackend = "auto",
    device: str | None = None,
) -> EncodeFn:
    """Tạo hàm mã hóa `(list[str]) -> np.ndarray` từ mô hình HuggingFace Transformer (ví dụ DPR PhoBERT)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval()
    model.to(resolved_device)

    use_amp = bool(fp16 and resolved_device.startswith("cuda"))

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            hidden = int(getattr(model.config, "hidden_size", 768))
            return np.zeros((0, hidden), dtype=np.float32)

        prepared = [
            segment_vietnamese_words(t, backend=word_segmenter) if word_segment else normalize_nfc(t)
            for t in texts
        ]
        all_vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                encoded = {k: v.to(resolved_device) for k, v in encoded.items()}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(**encoded)
                    pooled = _mean_or_cls_pool(
                        outputs.last_hidden_state, encoded["attention_mask"], pooling=pooling
                    )
                all_vecs.append(pooled.detach().float().cpu().numpy())
        return l2_normalize_embeddings(np.vstack(all_vecs))

    return _encode


def _build_sentence_transformer_encode_fn(
    model_name: str = "BAAI/bge-m3",
    *,
    max_len: int = 512,
    batch_size: int = 64,
    fp16: bool = True,
    device: str | None = None,
) -> EncodeFn:
    """Tạo hàm mã hóa cho Dense zero-shot `BAAI/bge-m3` qua `SentenceTransformer`."""
    import torch
    from sentence_transformers import SentenceTransformer

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {"torch_dtype": torch.float16} if (fp16 and resolved_device.startswith("cuda")) else {}
    model = SentenceTransformer(model_name, device=resolved_device, model_kwargs=model_kwargs)
    model.max_seq_length = max_len

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            dim = int(model.get_sentence_embedding_dimension() or 1024)
            return np.zeros((0, dim), dtype=np.float32)
        cleaned = [normalize_nfc(t) for t in texts]
        vecs = model.encode(
            cleaned,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return l2_normalize_embeddings(np.asarray(vecs, dtype=np.float32))

    return _encode


_HF_WEIGHT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
_HF_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "bpe.codes",
    "sentencepiece.bpe.model",
    "spiece.model",
    "vocab.json",
)


def _is_valid_hf_model_dir(path: Path) -> bool:
    """Kiểm tra thư mục mô hình HuggingFace có đủ cấu hình, trọng số và tệp tokenizer (T074)."""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = any((path / fname).is_file() for fname in _HF_WEIGHT_FILES)
    has_tokenizer = any((path / fname).is_file() for fname in _HF_TOKENIZER_FILES)
    return has_config and has_weights and has_tokenizer


def resolve_dpr_checkpoint_layout(
    checkpoint_dir: str | Path,
    *,
    default_max_len: int = 256,
    default_pooling: str = "mean",
    default_word_segment: bool = True,
    default_word_segmenter: SegmenterBackend | None = None,
) -> dict[str, Any]:
    """Xác định bố cục checkpoint DPR và khôi phục metadata huấn luyện (T071).

    Quy tắc:
        1. Nếu có `dpr_meta.json`: tuân thủ nghiêm ngặt `shared_encoder` trong metadata:
           - `shared_encoder=True` -> bắt buộc có thư mục `encoder/` hợp lệ.
           - `shared_encoder=False` -> bắt buộc có cả `query_encoder/` và `passage_encoder/` hợp lệ.
           Khôi phục `max_len`, `pooling`, `word_segment`, và `word_segmenter` từ metadata
           (nếu người gọi không truyền đè `default_word_segmenter`).
        2. Nếu không có `dpr_meta.json` (checkpoint cũ): tự nhận diện `query_encoder/` + `passage_encoder/`,
           `encoder/`, hoặc chính `checkpoint_dir`; báo lỗi nếu checkpoint thiếu một nhánh.

    Raises:
        FileNotFoundError: Khi thư mục checkpoint hoặc nhánh encoder kỳ vọng bị thiếu/không đầy đủ.
        ValueError: Khi metadata không hợp lệ.
    """
    ckpt_root = Path(checkpoint_dir)
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục checkpoint DPR: {ckpt_root}")

    meta_path = ckpt_root / "dpr_meta.json"
    q_dir = ckpt_root / "query_encoder"
    p_dir = ckpt_root / "passage_encoder"
    enc_dir = ckpt_root / "encoder"

    max_len = default_max_len
    pooling = default_pooling
    word_segment = default_word_segment
    word_segmenter: SegmenterBackend = default_word_segmenter or "auto"

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"dpr_meta.json phải là đối tượng JSON (dict): {meta_path}")
        max_len = int(meta.get("max_len", max_len))
        pooling = str(meta.get("pooling", pooling))
        word_segment = bool(meta.get("word_segment", word_segment))
        if default_word_segmenter is None and meta.get("word_segmenter"):
            word_segmenter = meta["word_segmenter"]

        if "shared_encoder" in meta:
            shared = bool(meta["shared_encoder"])
            if shared:
                if not _is_valid_hf_model_dir(enc_dir):
                    raise FileNotFoundError(
                        f"Checkpoint DPR có shared_encoder=True nhưng thiếu hoặc không đầy đủ {enc_dir}"
                    )
                return {
                    "shared_encoder": True,
                    "query_dir": enc_dir,
                    "passage_dir": enc_dir,
                    "max_len": max_len,
                    "pooling": pooling,
                    "word_segment": word_segment,
                    "word_segmenter": word_segmenter,
                }
            if not (_is_valid_hf_model_dir(q_dir) and _is_valid_hf_model_dir(p_dir)):
                raise FileNotFoundError(
                    f"Checkpoint DPR có shared_encoder=False nhưng thiếu nhánh encoder hợp lệ tại {ckpt_root} "
                    f"(query_encoder={_is_valid_hf_model_dir(q_dir)}, passage_encoder={_is_valid_hf_model_dir(p_dir)})"
                )
            return {
                "shared_encoder": False,
                "query_dir": q_dir,
                "passage_dir": p_dir,
                "max_len": max_len,
                "pooling": pooling,
                "word_segment": word_segment,
                "word_segmenter": word_segmenter,
            }

    # Hỗ trợ nạp checkpoint cũ không có `dpr_meta.json` (hoặc metadata không ghi `shared_encoder`)
    has_q = _is_valid_hf_model_dir(q_dir)
    has_p = _is_valid_hf_model_dir(p_dir)
    if has_q or has_p:
        if not (has_q and has_p):
            raise FileNotFoundError(
                f"Checkpoint DPR không đầy đủ tại {ckpt_root}: "
                f"query_encoder={has_q}, passage_encoder={has_p}"
            )
        return {
            "shared_encoder": False,
            "query_dir": q_dir,
            "passage_dir": p_dir,
            "max_len": max_len,
            "pooling": pooling,
            "word_segment": word_segment,
            "word_segmenter": word_segmenter,
        }

    if _is_valid_hf_model_dir(enc_dir):
        return {
            "shared_encoder": True,
            "query_dir": enc_dir,
            "passage_dir": enc_dir,
            "max_len": max_len,
            "pooling": pooling,
            "word_segment": word_segment,
            "word_segmenter": word_segmenter,
        }

    if _is_valid_hf_model_dir(ckpt_root):
        return {
            "shared_encoder": True,
            "query_dir": ckpt_root,
            "passage_dir": ckpt_root,
            "max_len": max_len,
            "pooling": pooling,
            "word_segment": word_segment,
            "word_segmenter": word_segmenter,
        }

    raise FileNotFoundError(
        f"Checkpoint DPR tại {ckpt_root} không chứa cấu trúc mô hình hợp lệ "
        "(cần query_encoder/+passage_encoder/, encoder/, hoặc thư mục HF gốc)."
    )


def _compose_chunk_text(chunk: Mapping[str, Any], include_title: bool = True) -> str:
    """Ghép tiêu đề và nội dung đoạn văn để mã hóa Dense."""
    text = normalize_nfc(str(chunk.get("text", "")))
    if not include_title:
        return text
    title = normalize_nfc(str(chunk.get("title", "")))
    return f"{title}\n{text}".strip() if title else text


class DenseRetriever:
    """Bộ truy hồi ngữ nghĩa dày dùng vector chuẩn hóa L2 và `faiss.IndexFlatIP`."""

    def __init__(
        self,
        doc_ids: Sequence[str],
        embeddings: np.ndarray | None = None,
        *,
        query_encode_fn: EncodeFn,
        passage_encode_fn: EncodeFn | None = None,
        faiss_index: Any | None = None,
    ) -> None:
        self.doc_ids: list[str] = list(doc_ids)
        self.query_encode_fn: EncodeFn = query_encode_fn
        self.passage_encode_fn: EncodeFn = passage_encode_fn or query_encode_fn
        self._faiss_index: Any | None = faiss_index
        self._embeddings: np.ndarray | None = None

        if faiss_index is None:
            if embeddings is None:
                raise ValueError("Cần truyền `embeddings` hoặc `faiss_index` khi khởi tạo DenseRetriever")
            norm_emb = l2_normalize_embeddings(embeddings)
            if len(self.doc_ids) != norm_emb.shape[0]:
                raise ValueError(
                    f"Số lượng doc_ids ({len(self.doc_ids)}) không khớp số vector ({norm_emb.shape[0]})"
                )
            self._embeddings = norm_emb
            self._faiss_index = self._build_faiss_index(norm_emb)

    @staticmethod
    def _build_faiss_index(norm_embeddings: np.ndarray) -> Any | None:
        """Khởi tạo `faiss.IndexFlatIP` nếu thư viện `faiss` khả dụng; ngược lại trả `None` (dùng NumPy)."""
        if norm_embeddings.size == 0:
            return None
        try:
            import faiss

            dim = int(norm_embeddings.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(np.ascontiguousarray(norm_embeddings, dtype=np.float32))
            return index
        except ImportError:
            return None

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[Mapping[str, Any]],
        *,
        encode_fn: EncodeFn | None = None,
        query_encode_fn: EncodeFn | None = None,
        passage_encode_fn: EncodeFn | None = None,
        mode: DenseMode = "zero_shot",
        model_name: str = "BAAI/bge-m3",
        checkpoint_dir: str | Path | None = None,
        max_len: int = 512,
        batch_size: int = 64,
        fp16: bool = True,
        pooling: str = "mean",
        word_segment: bool = True,
        word_segmenter: SegmenterBackend | None = None,
        include_title: bool = True,
        device: str | None = None,
    ) -> DenseRetriever:
        """Mã hóa danh sách `CorpusChunk` và dựng chỉ mục `faiss.IndexFlatIP`."""
        q_fn = query_encode_fn or encode_fn
        p_fn = passage_encode_fn or encode_fn

        if q_fn is None or p_fn is None:
            if mode == "zero_shot":
                shared_fn = _build_sentence_transformer_encode_fn(
                    model_name=model_name,
                    max_len=max_len,
                    batch_size=batch_size,
                    fp16=fp16,
                    device=device,
                )
                q_fn = q_fn or shared_fn
                p_fn = p_fn or shared_fn
            elif mode == "dpr":
                ckpt_root = Path(checkpoint_dir or model_name)
                layout = resolve_dpr_checkpoint_layout(
                    ckpt_root,
                    default_max_len=max_len,
                    default_pooling=pooling,
                    default_word_segment=word_segment,
                    default_word_segmenter=word_segmenter,
                )
                if layout["shared_encoder"]:
                    shared_fn = _build_hf_encoder_fn(
                        layout["query_dir"],
                        max_len=layout["max_len"],
                        batch_size=batch_size,
                        fp16=fp16,
                        pooling=layout["pooling"],
                        word_segment=layout["word_segment"],
                        word_segmenter=layout["word_segmenter"],
                        device=device,
                    )
                    q_fn = q_fn or shared_fn
                    p_fn = p_fn or shared_fn
                else:
                    q_fn = q_fn or _build_hf_encoder_fn(
                        layout["query_dir"],
                        max_len=layout["max_len"],
                        batch_size=batch_size,
                        fp16=fp16,
                        pooling=layout["pooling"],
                        word_segment=layout["word_segment"],
                        word_segmenter=layout["word_segmenter"],
                        device=device,
                    )
                    p_fn = p_fn or _build_hf_encoder_fn(
                        layout["passage_dir"],
                        max_len=layout["max_len"],
                        batch_size=batch_size,
                        fp16=fp16,
                        pooling=layout["pooling"],
                        word_segment=layout["word_segment"],
                        word_segmenter=layout["word_segmenter"],
                        device=device,
                    )
            else:
                raise ValueError(f"Dense mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'zero_shot' | 'dpr')")

        doc_ids: list[str] = []
        seen_ids: set[str] = set()
        texts: list[str] = []
        for chunk in chunks:
            cid = str(chunk["id"])
            if cid in seen_ids:
                raise ValueError(f"DenseRetriever nhận được chunk_id trùng lặp: {cid!r}")
            seen_ids.add(cid)
            doc_ids.append(cid)
            texts.append(_compose_chunk_text(chunk, include_title=include_title))

        raw_embeddings = p_fn(texts)
        return cls(
            doc_ids=doc_ids,
            embeddings=raw_embeddings,
            query_encode_fn=q_fn,
            passage_encode_fn=p_fn,
        )

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi tối đa `k` cặp `(chunk_id, cosine_score)` bằng tích vô hướng trên vector chuẩn hóa L2."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

        if not isinstance(query, str) or not query.strip():
            return []
        if not _ALNUM_RE.search(query):
            return []
        if not self.doc_ids:
            return []

        q_vec = l2_normalize_embeddings(self.query_encode_fn([query]))
        if q_vec.size == 0 or float(np.linalg.norm(q_vec[0])) <= 1e-12:
            return []

        top_k = min(k, len(self.doc_ids))
        candidates: list[tuple[str, float]] = []

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, top_k)
            for idx, score in zip(indices[0], scores[0]):
                if idx < 0 or idx >= len(self.doc_ids):
                    continue
                val = float(score)
                if math.isfinite(val):
                    candidates.append((self.doc_ids[int(idx)], val))
        elif self._embeddings is not None:
            sim_scores = (self._embeddings @ q_vec[0]).astype(np.float32)
            order = np.argsort(-sim_scores)[:top_k]
            for idx in order:
                val = float(sim_scores[int(idx)])
                if math.isfinite(val):
                    candidates.append((self.doc_ids[int(idx)], val))

        candidates.sort(key=lambda item: (-item[1], item[0]))
        return validate_retrieval_candidates(query, candidates[:k], k=k)

    def save_index(self, index_path: str | Path, ids_path: str | Path) -> None:
        """Lưu chỉ mục FAISS (`*.faiss`) và danh sách `doc_ids` (`*.json`) ra đĩa."""
        import faiss

        if self._faiss_index is None:
            if self._embeddings is None:
                raise RuntimeError("Không có chỉ mục FAISS hoặc ma trận vector để lưu")
            self._faiss_index = self._build_faiss_index(self._embeddings)
            if self._faiss_index is None:
                raise RuntimeError("Thư viện faiss không khả dụng để lưu chỉ mục .faiss")

        idx_file = Path(index_path)
        ids_file = Path(ids_path)
        idx_file.parent.mkdir(parents=True, exist_ok=True)
        ids_file.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._faiss_index, str(idx_file))
        ids_file.write_text(json.dumps(self.doc_ids, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_index(
        cls,
        index_path: str | Path,
        ids_path: str | Path,
        *,
        query_encode_fn: EncodeFn,
    ) -> DenseRetriever:
        """Nạp lại chỉ mục `faiss.IndexFlatIP` và danh sách `doc_ids` từ đĩa."""
        import faiss

        faiss_index = faiss.read_index(str(index_path))
        doc_ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
        return cls(
            doc_ids=doc_ids,
            embeddings=None,
            query_encode_fn=query_encode_fn,
            faiss_index=faiss_index,
        )
