r"""Bộ xếp hạng lại Cross-Encoder Reranker dùng BAAI/bge-reranker-v2-m3 với fp16 (T022).

Người sở hữu: Nguyễn Bảo Duy

Cấp độ 4 của phân hệ truy hồi: lấy tập ứng viên đầu (mặc định top-50 từ `HybridRRFRetriever`),
ghép từng cặp `(query, title + "\n" + text)` đưa qua Cross-Encoder `BAAI/bge-reranker-v2-m3`
(suy luận theo lô với `fp16` trên GPU để tối ưu tốc độ và vừa ngân sách 15 GB VRAM) rồi trả về
top-`k` tuân thủ Protocol `Retriever`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from src.retrieval.base import Retriever, validate_retrieval_candidates
from src.retrieval.tokenizers import normalize_nfc

RerankScorer = Callable[[str, list[str]], list[float]]


def _build_bge_reranker_scorer(
    model_name: str = "BAAI/bge-reranker-v2-m3",
    *,
    max_len: int = 512,
    batch_size: int = 32,
    fp16: bool = True,
    device: str | None = None,
) -> RerankScorer:
    """Tạo hàm chấm điểm Cross-Encoder `(query, passages) -> list[float]` dùng `fp16`."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to(resolved_device)

    use_amp = bool(fp16 and resolved_device.startswith("cuda"))

    def _score(query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        q_clean = normalize_nfc(query)
        p_clean = [normalize_nfc(p) for p in passages]
        scores: list[float] = []

        with torch.no_grad():
            for start in range(0, len(p_clean), batch_size):
                batch_passages = p_clean[start : start + batch_size]
                pairs_q = [q_clean] * len(batch_passages)
                encoded = tokenizer(
                    pairs_q,
                    batch_passages,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                encoded = {k: v.to(resolved_device) for k, v in encoded.items()}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(**encoded).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_scores = logits.squeeze(-1)
                elif logits.ndim == 2:
                    batch_scores = logits[:, -1]
                else:
                    batch_scores = logits
                scores.extend(float(x) for x in batch_scores.detach().float().cpu().tolist())
        return scores

    return _score


class CrossEncoderReranker:
    """Bộ xếp hạng lại Cross-Encoder tuân thủ Protocol `Retriever`."""

    def __init__(
        self,
        base_retriever: Retriever,
        corpus: Mapping[str, Mapping[str, Any]],
        *,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        candidate_pool_k: int = 50,
        max_len: int = 512,
        batch_size: int = 32,
        fp16: bool = True,
        device: str | None = None,
        scorer: RerankScorer | None = None,
    ) -> None:
        if isinstance(candidate_pool_k, bool) or not isinstance(candidate_pool_k, int) or candidate_pool_k < 1:
            raise ValueError(
                f"candidate_pool_k phải là số nguyên >= 1, nhận được {candidate_pool_k!r}"
            )
        self.base_retriever = base_retriever
        self.corpus = corpus
        self.model_name = model_name
        self.candidate_pool_k = candidate_pool_k
        self.max_len = max_len
        self.batch_size = batch_size
        self.fp16 = fp16
        self.device = device
        self._scorer: RerankScorer | None = scorer

    def _get_scorer(self) -> RerankScorer:
        if self._scorer is None:
            self._scorer = _build_bge_reranker_scorer(
                model_name=self.model_name,
                max_len=self.max_len,
                batch_size=self.batch_size,
                fp16=self.fp16,
                device=self.device,
            )
        return self._scorer

    def _format_passage(self, chunk_id: str) -> str:
        chunk = self.corpus[chunk_id]
        title = normalize_nfc(str(chunk.get("title", "")))
        text = normalize_nfc(str(chunk.get("text", "")))
        return f"{title}\n{text}".strip() if title else text

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Lấy tập ứng viên từ `base_retriever`, chấm lại bằng Cross-Encoder và trả về top-`k`."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Tham số k phải là số nguyên >= 1, nhận được {k!r}")

        if not isinstance(query, str) or not query.strip():
            return []

        # T077: Tách biệt candidate_pool_k (số ứng viên Cross-Encoder chấm lại) khỏi k (số kết quả trả về)
        base_candidates = self.base_retriever.retrieve(query, k=self.candidate_pool_k)
        if not base_candidates:
            return []

        valid_ids = [cid for cid, _ in base_candidates if cid in self.corpus]
        if not valid_ids:
            return []

        passages = [self._format_passage(cid) for cid in valid_ids]
        scorer = self._get_scorer()
        scores = scorer(query, passages)
        if len(scores) != len(valid_ids):
            raise ValueError(
                f"Reranker scorer trả về {len(scores)} điểm, không khớp {len(valid_ids)} ứng viên"
            )

        reranked = [
            (cid, float(score))
            for cid, score in zip(valid_ids, scores)
            if math.isfinite(float(score))
        ]
        reranked.sort(key=lambda item: (-item[1], item[0]))
        return validate_retrieval_candidates(query, reranked[:k], k=k)
