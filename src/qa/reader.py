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

Dựng từ checkpoint (T038). `make_span_predictor` ghép ba bước thành `span_predictor`:

    featurize(question, context, example_id) -> các cửa sổ trượt của đoạn (lược đồ feature của T032)
    predict_logits(features)                 -> (start_logits, end_logits), mảng [F, L], một lần cho mọi cửa sổ
    postprocess_qa_predictions(...)          -> span tốt nhất và Δ của từng đoạn

Đoạn thứ i nhận `example_id = str(i)`, nên hai đoạn trùng nội dung vẫn cho hai kết quả. Đoạn không sinh được cửa
sổ nào có Δ = +∞ (luôn từ chối). `ExtractiveReader.from_pretrained` đọc `qa_meta.json` (τ_null, `max_len`, `stride`,
`n_best_size`, `max_answer_len`, tách từ) rồi gọi `build_span_predictor` để nạp tokenizer và mô hình.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.qa.postprocess import postprocess_qa_predictions
from src.runtime import validate_grounded_answer

SpanPredictor = Callable[[str, Sequence[str]], Sequence[Mapping[str, Any]]]
Featurize = Callable[[str, str, str], Sequence[Mapping[str, Any]]]
PredictLogits = Callable[[Sequence[Mapping[str, Any]]], tuple[Any, Any]]

DEFAULT_REFUSAL_TEXT = "Không tìm thấy thông tin trong tài liệu."
DEFAULT_EMPTY_QUESTION_TEXT = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."


def make_span_predictor(
    featurize: Featurize, predict_logits: PredictLogits, *, n_best_size: int, max_answer_len: int
) -> SpanPredictor:
    """Ghép cửa sổ trượt, mô hình và hậu xử lý thành `span_predictor(question, texts) -> [{"text", "delta"}]`.

    Args:
        featurize: `(question, context, example_id) -> list feature`; mỗi feature có ít nhất `example_id` và
            `offset_mapping` (None ở token không thuộc đoạn), đúng lược đồ 6 trường của `sliding_window.py`.
        predict_logits: `features -> (start_logits, end_logits)` dạng [F, L].
        n_best_size, max_answer_len: tham số của `postprocess_qa_predictions` (lấy từ `qa_meta.json`).

    Returns:
        Hàm trả một `{"text", "delta"}` cho mỗi đoạn, đúng thứ tự `texts`; không gọi mô hình nếu không có cửa sổ.
    """

    def predict(question: str, texts: Sequence[str]) -> list[dict[str, Any]]:
        ids = [str(i) for i in range(len(texts))]
        contexts = dict(zip(ids, (str(t) for t in texts)))
        features: list[Mapping[str, Any]] = []
        for example_id, text in contexts.items():
            features.extend(featurize(question, text, example_id))
        if not features:
            return [{"text": "", "delta": math.inf} for _ in ids]
        start, end = predict_logits(features)
        results = postprocess_qa_predictions(
            features, start, end, contexts, n_best_size=n_best_size, max_answer_len=max_answer_len
        )
        return [
            {"text": str(results[i]["text"]), "delta": float(results[i]["delta"])} if i in results
            else {"text": "", "delta": math.inf}
            for i in ids
        ]

    return predict


CONTEXT_CACHE_SIZE = 4096
SEGMENTER_PROBE = "Đại học Quốc gia Hà Nội"


def check_segmenter(segmenter: Callable[[str], str] | None) -> None:
    """Kiểm tra bộ tách từ của PhoBERT nối được từ ghép bằng `_` trên một câu mẫu; `None` (XLM-R) thì bỏ qua.

    `segment_vietnamese_words` trả nguyên văn khi thiếu cả `py_vncorenlp` (cần Java) lẫn `underthesea`; khi đó
    PhoBERT đọc văn bản sai định dạng mà không báo lỗi. Dùng chung lúc huấn luyện (`scripts/train_qa.py`) và lúc
    suy luận (`_windowing_factory`).

    Raises:
        RuntimeError: bộ tách từ không tách từ ghép.
    """
    if segmenter is None:
        return
    if "_" not in segmenter(SEGMENTER_PROBE):
        raise RuntimeError(
            "Bộ tách từ không tách từ ghép (thiếu py_vncorenlp + Java và underthesea): PhoBERT cần văn bản đã tách "
            "từ. Cài `pip install underthesea` hoặc cấu hình VnCoreNLP rồi chạy lại."
        )


def _windowing_factory() -> Callable[[Any, Mapping[str, Any]], Featurize]:
    """Nối với cửa sổ trượt của T032 (`src/qa/sliding_window.py`, Nguyễn Bảo Duy).

    Trả hàm `(tokenizer, meta) -> featurize`, dùng đúng tách từ (`meta["word_segment"]`, `meta["segmenter"]`,
    `meta["vncorenlp_dir"]`), cửa sổ (`meta["max_len"]`, `meta["stride"]`) và `meta["question_max_len"]` (mặc định
    như lúc huấn luyện) của checkpoint, để feature lúc suy luận được dựng giống hệt lúc huấn luyện.

    Lúc suy luận không có nhãn: mẫu được coi như `is_impossible=True` nên mọi cửa sổ có nhãn (0, 0), các trường còn
    lại đúng lược đồ 6 trường. Đoạn văn đã mã hóa (gồm cả tách từ) được nhớ theo nội dung, tối đa
    `CONTEXT_CACHE_SIZE` đoạn, vì nhiều câu hỏi ViQuAD dùng chung một đoạn.
    """
    from src.qa import encoding
    from src.qa import sliding_window as sw

    def make_featurize(tokenizer: Any, meta: Mapping[str, Any]) -> Featurize:
        encoder = encoding.make_encoder(tokenizer)
        layout = encoding.layout_from_tokenizer(tokenizer)
        segmenter = encoding.make_segmenter(bool(meta["word_segment"]), meta.get("segmenter") or "auto",
                                            meta.get("vncorenlp_dir"))
        check_segmenter(segmenter)
        max_len, stride = int(meta["max_len"]), int(meta["stride"])
        question_max_len = int(meta.get("question_max_len") or sw.DEFAULT_QUESTION_MAX_LEN)
        cache: dict[str, sw.EncodedContext] = {}

        def featurize(question: str, context: str, example_id: str) -> list[dict[str, Any]]:
            if context not in cache:
                if len(cache) >= CONTEXT_CACHE_SIZE:
                    cache.clear()
                cache[context] = sw.encode_context(context, encoder, segmenter)
            sample = {"qid": example_id, "question": question, "context": context,
                      "answers": [], "answer_starts": [], "is_impossible": True}
            return sw.build_features(sample, encoder, layout, max_len=max_len, stride=stride, segmenter=segmenter,
                                     question_max_len=question_max_len, encoded_context=cache[context])

        return featurize

    return make_featurize


def build_span_predictor(
    checkpoint_dir: str | Path, meta: Mapping[str, Any], *, batch_size: int = 32, device: str | None = None
) -> SpanPredictor:
    """Nạp tokenizer và mô hình từ `checkpoint_dir`, trả `span_predictor` theo tham số trong `meta`.

    Args:
        checkpoint_dir: thư mục `save_qa_checkpoint` đã ghi (mô hình, tokenizer, `qa_meta.json`).
        meta: nội dung `qa_meta.json`, có thể đã ghi đè `max_len`/`stride` để ablation lúc suy luận.
        batch_size: số cửa sổ mỗi lô khi suy luận.
        device: "cuda" hoặc "cpu"; mặc định dùng GPU nếu có.
    """
    make_featurize = _windowing_factory()  # báo lỗi trước khi tải mô hình nếu chưa có cửa sổ trượt

    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    from src.qa.trainer import _predict_logits

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForQuestionAnswering.from_pretrained(str(checkpoint_dir))
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(run_device)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def predict_logits(features: Sequence[Mapping[str, Any]]) -> tuple[Any, Any]:
        return _predict_logits(model, features, batch_size=batch_size, pad_token_id=pad_token_id,
                               device=run_device, use_amp=run_device.type == "cuda")

    return make_span_predictor(make_featurize(tokenizer, meta), predict_logits,
                               n_best_size=int(meta["n_best_size"]), max_answer_len=int(meta["max_answer_len"]))


def check_window(max_len: int, stride: int) -> tuple[int, int]:
    """Kiểm tra cửa sổ trượt: `max_len > 0` và `0 ≤ stride < max_len`; trả về cặp số nguyên."""
    max_len, stride = int(max_len), int(stride)
    if max_len <= 0 or not 0 <= stride < max_len:
        raise ValueError(f"Cửa sổ trượt không hợp lệ: max_len={max_len}, stride={stride} (cần 0 ≤ stride < max_len)")
    return max_len, stride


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

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        *,
        null_threshold: float | None = None,
        max_len: int | None = None,
        stride: int | None = None,
        refusal_text: str = DEFAULT_REFUSAL_TEXT,
        empty_question_text: str = DEFAULT_EMPTY_QUESTION_TEXT,
        **predictor_kwargs: Any,
    ) -> ExtractiveReader:
        """Dựng reader từ checkpoint của `train_extractive_qa`.

        τ_null và cửa sổ trượt lấy từ `qa_meta.json`; truyền `null_threshold`, `max_len`, `stride` để ghi đè (ablation
        lúc suy luận). Cửa sổ sai báo `ValueError` trước khi nạp mô hình. `predictor_kwargs` (vd. `batch_size`,
        `device`) chuyển cho `build_span_predictor`.

        Raises:
            FileNotFoundError: không có `qa_meta.json`.
            ValueError: meta thiếu khóa bắt buộc hoặc cửa sổ trượt không hợp lệ.
        """
        from src.qa.trainer import load_qa_meta

        meta = dict(load_qa_meta(checkpoint_dir))
        window = check_window(meta["max_len"] if max_len is None else max_len,
                              meta["stride"] if stride is None else stride)
        meta["max_len"], meta["stride"] = window
        tau = float(meta["null_threshold"] if null_threshold is None else null_threshold)
        predictor = build_span_predictor(checkpoint_dir, meta, **predictor_kwargs)
        return cls(predictor, tau, refusal_text=refusal_text, empty_question_text=empty_question_text)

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
