"""Extractive Reader: giao diện `answer(question, contexts) -> GroundedAnswer` cho Extractive RAG baseline (T036).

Người sở hữu: Hà Huy Hưng

Reader không tự nạp mô hình. Nó nhận một hàm dự đoán span

    span_predictor(question, texts) -> [{"text": str, "delta": float}, ...]   (một phần tử cho mỗi đoạn)

trong đó `delta` là Δ = s_null − s_best của `src/qa/postprocess.py` tính trên các cửa sổ trượt của đoạn đó.
Tách như vậy để kiểm thử hợp đồng không cần GPU, và để cùng một reader dùng được cho XLM-R lẫn PhoBERT
(khác nhau ở bước tách từ và tokenizer, nằm trong `span_predictor`).

Quy tắc chọn trên K đoạn ngữ cảnh c_1..c_K (mỗi đoạn được đọc độc lập):

    k* = argmin_k Δ_k               (hòa thì lấy đoạn đứng trước, tức đoạn retriever xếp cao hơn)
    trả lời span của c_{k*}, cited_ids = [id(c_{k*})]   nếu Δ_{k*} ≤ τ_null và span khác rỗng
    từ chối (refusal_text, cited_ids = [])              trong mọi trường hợp còn lại

Δ nhỏ nghĩa là điểm span vượt điểm "không có đáp án" nhiều, nên đoạn có Δ nhỏ nhất là đoạn mô hình tự tin
nhất. τ_null là ngưỡng đã dò trên Val nội bộ (`search_null_threshold`); đúng bằng ngưỡng vẫn trả lời, giống
SQuAD 2.0 chỉ chọn "không có đáp án" khi Δ > τ.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from src.runtime import validate_grounded_answer

SpanPredictor = Callable[[str, Sequence[str]], Sequence[Mapping[str, Any]]]

DEFAULT_REFUSAL_TEXT = "Không tìm thấy thông tin trong tài liệu."
DEFAULT_EMPTY_QUESTION_TEXT = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."


class ExtractiveReader:
    """Chọn span tốt nhất trên các đoạn truy hồi được, hoặc từ chối với `cited_ids = []`."""

    def __init__(
        self,
        span_predictor: SpanPredictor,
        null_threshold: float,
        refusal_text: str = DEFAULT_REFUSAL_TEXT,
        empty_question_text: str = DEFAULT_EMPTY_QUESTION_TEXT,
    ) -> None:
        """
        Args:
            span_predictor: hàm `(question, texts) -> [{"text", "delta"}]`, một phần tử cho mỗi đoạn.
            null_threshold: τ_null đã dò trên Val nội bộ.
            refusal_text: câu từ chối khi không có đoạn nào đủ tin cậy (khớp `prompt.refusal_text` của US3
                để `detect_semantic_abstention` nhận ra khi chấm chung trong `eval_rag.py`).
            empty_question_text: thông báo khi câu hỏi rỗng.
        """
        self.span_predictor = span_predictor
        self.null_threshold = float(null_threshold)
        self.refusal_text = refusal_text
        self.empty_question_text = empty_question_text

    def _refuse(self, text: str, contexts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return validate_grounded_answer({"answer": text, "cited_ids": []}, contexts, is_abstained=True)

    def answer(self, question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Trả `{"answer": str, "cited_ids": list[str]}` theo hợp đồng ở contracts/python-interfaces.md, mục 2.

        Không gọi `span_predictor` khi câu hỏi rỗng hoặc không có đoạn nào.

        Raises:
            ValueError: `span_predictor` trả số phần tử khác số đoạn ngữ cảnh.
        """
        if not isinstance(question, str) or not question.strip():
            return self._refuse(self.empty_question_text, contexts)
        if not contexts:
            return self._refuse(self.refusal_text, contexts)

        spans = list(self.span_predictor(question, [str(ctx["text"]) for ctx in contexts]))
        if len(spans) != len(contexts):
            raise ValueError(f"span_predictor trả {len(spans)} kết quả cho {len(contexts)} đoạn ngữ cảnh")

        best_k = min(range(len(spans)), key=lambda k: float(spans[k]["delta"]))
        best_text = str(spans[best_k]["text"]).strip()
        if float(spans[best_k]["delta"]) > self.null_threshold or not best_text:
            return self._refuse(self.refusal_text, contexts)
        return validate_grounded_answer({"answer": best_text, "cited_ids": [str(contexts[best_k]["id"])]}, contexts)
