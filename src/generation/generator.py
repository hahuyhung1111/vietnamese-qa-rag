"""Bộ sinh câu trả lời RAG có trích dẫn: Qwen3-4B zero-shot hoặc kèm LoRA adapter (T047).

Người sở hữu: Hà Huy Hưng

    answer(question, contexts)
      ├─ câu hỏi rỗng        → `generation.empty_question_message`, cited_ids = []   (không gọi GPU)
      ├─ contexts rỗng       → `prompt.refusal_text`, cited_ids = []               (không gọi GPU)
      └─ còn lại:
           build_messages → render_prompt(add_generation_prompt=True, enable_thinking=False)
           → model.generate(do_sample=False)            greedy: cùng đầu vào cho cùng đầu ra
           → bỏ các token của prompt, chỉ giải mã phần mới sinh
           → postprocess_answer                          tách [n], lọc, nhận diện từ chối, kiểm hợp đồng

Chế độ chọn bằng `use_lora_adapter`: False là zero-shot (mô hình nền 4-bit), True nạp thêm adapter từ
`lora.adapter_dir`. Hai chế độ dùng chung prompt và hậu xử lý, nên khác biệt khi so sánh chỉ đến từ LoRA.

Có thể truyền sẵn `model` và `tokenizer` (ví dụ notebook đã nạp mô hình, hoặc kiểm thử với mô hình giả).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.generation.citation_parser import postprocess_answer
from src.generation.prompts import PromptConfig, build_messages, render_prompt
from src.runtime import validate_grounded_answer


class RAGGenerator:
    """Sinh câu trả lời tiếng Việt kèm trích dẫn `[n]` từ các đoạn đã truy hồi."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        use_lora_adapter: bool = False,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config
        self.prompt = PromptConfig.from_config(config)
        self.enable_thinking = bool(config.get("enable_thinking", False))
        gen = config["generation"]
        self.max_new_tokens = int(gen["max_new_tokens"])
        self.do_sample = bool(gen["do_sample"])
        self.prefill_full_max_tokens = int(gen["prefill_full_max_tokens"])
        self.prefill_chunk_tokens = int(gen["prefill_chunk_tokens"])
        self.empty_question_message = str(gen["empty_question_message"])
        self.use_lora_adapter = use_lora_adapter

        if model is None or tokenizer is None:
            model, tokenizer = self._load(config, use_lora_adapter)
        self.model = model
        self.tokenizer = tokenizer

    @staticmethod
    def _load(config: Mapping[str, Any], use_lora_adapter: bool) -> tuple[Any, Any]:
        from src.generation.qlora_trainer import load_quantized_model

        model, tokenizer = load_quantized_model(config)
        if use_lora_adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(config["lora"]["adapter_dir"]))
        model.eval()
        return model, tokenizer

    def build_prompt(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> str:
        """Chuỗi prompt đưa vào mô hình (dùng để in kiểm tra hoặc đếm token)."""
        return render_prompt(
            self.tokenizer,
            build_messages(question, contexts, self.prompt),
            enable_thinking=self.enable_thinking,
            add_generation_prompt=True,
        )

    def generate_raw(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> str:
        """Văn bản thô mô hình sinh ra, chưa hậu xử lý (giữ nguyên để lưu vào bản ghi đánh giá)."""
        import torch

        text = self.build_prompt(question, contexts)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if not self.do_sample:
            # generation_config của Qwen có sẵn temperature/top_p/top_k cho chế độ lấy mẫu; tắt để greedy thật
            # và tránh cảnh báo "các tham số này bị bỏ qua".
            generate_kwargs.update(temperature=None, top_p=None, top_k=None)
        if inputs["input_ids"].shape[1] > self.prefill_full_max_tokens:
            # Nạp cả prompt một lần cần ma trận attention L x L mỗi head: k = 10 (khoảng 4.500-7.400 token) hết VRAM
            # trên T4. Nạp từng phần c token vào KV cache chỉ cần c x L; không bỏ token nào của prompt.
            generate_kwargs["prefill_chunk_size"] = self.prefill_chunk_tokens
        with torch.no_grad():
            output = self.model.generate(**inputs, **generate_kwargs)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def answer(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Hợp đồng chung với Extractive Reader: trả về `{"answer": str, "cited_ids": list[str]}`."""
        return self.answer_with_raw(question, contexts)[0]

    def answer_with_raw(
        self, question: str, contexts: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], str]:
        """Như `answer`, kèm văn bản thô của mô hình (chuỗi rỗng khi không gọi mô hình).

        `scripts/eval_rag.py` dùng văn bản thô để đếm số `[n]` vượt số đoạn trước bước lọc.
        """
        contexts = list(contexts)
        if not isinstance(question, str) or not question.strip():
            return validate_grounded_answer(
                {"answer": self.empty_question_message, "cited_ids": []}, contexts, is_abstained=True
            ), ""
        if not contexts:
            return validate_grounded_answer(
                {"answer": self.prompt.refusal_text, "cited_ids": []}, contexts, is_abstained=True
            ), ""
        raw = self.generate_raw(question, contexts)
        return postprocess_answer(raw, contexts, self.prompt.refusal_patterns, self.prompt.refusal_text), raw
