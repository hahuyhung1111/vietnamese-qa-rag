"""Dựng prompt RAG tiếng Việt từ khối `prompt` trong config (T043).

Người sở hữu: Hà Huy Hưng

Prompt không được viết cứng trong code (Constitution, Nguyên tắc I): mọi chuỗi lấy từ
`configs/generation_qlora.yaml`, mục `prompt`. Mô-đun này chỉ ghép các mảnh lại:

    system : prompt.system, trong đó {refusal_text} được thay bằng prompt.refusal_text
    user   : prompt.user_template với
               {contexts} = các đoạn đánh số [1]..[k] theo prompt.context_template
               {question} = câu hỏi
    assistant (chỉ khi huấn luyện QLoRA): câu trả lời mục tiêu

Lưu ý: chỉ các template trong config mới đi qua `str.format`. Nội dung đoạn văn và câu hỏi được chèn
vào như giá trị, nên dấu `{` `}` trong tài liệu không làm hỏng prompt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_REQUIRED_KEYS = ("system", "context_template", "user_template", "refusal_text", "refusal_patterns")


@dataclass(frozen=True)
class PromptConfig:
    """Các mảnh prompt đọc từ config."""

    system: str
    context_template: str
    user_template: str
    refusal_text: str
    refusal_patterns: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PromptConfig:
        """Đọc khối `prompt` từ config đã nạp bằng `src.runtime.load_config`.

        Raises:
            ValueError: nếu thiếu khóa bắt buộc hoặc danh sách cụm từ chối rỗng.
        """
        block = config.get("prompt")
        if not isinstance(block, Mapping):
            raise ValueError("Config thiếu khối 'prompt'")
        missing = [key for key in _REQUIRED_KEYS if key not in block]
        if missing:
            raise ValueError(f"Khối 'prompt' thiếu khóa: {missing}")
        patterns = tuple(str(p) for p in block["refusal_patterns"])
        if not patterns:
            raise ValueError("prompt.refusal_patterns không được rỗng")
        return cls(
            system=str(block["system"]),
            context_template=str(block["context_template"]),
            user_template=str(block["user_template"]),
            refusal_text=str(block["refusal_text"]),
            refusal_patterns=patterns,
        )


def format_contexts(contexts: Sequence[Mapping[str, Any]], context_template: str) -> str:
    """Đánh số các đoạn từ 1 và ghép thành một khối văn bản, mỗi đoạn một dòng.

    Số thứ tự ở đây chính là số `[n]` mà mô hình dùng để trích dẫn; `citation_parser` ánh xạ ngược
    `[n]` về `contexts[n - 1]["id"]`.
    """
    lines = [
        context_template.format(idx=i, title=ctx.get("title", ""), text=ctx.get("text", ""))
        for i, ctx in enumerate(contexts, start=1)
    ]
    return "\n".join(lines)


def build_messages(
    question: str,
    contexts: Sequence[Mapping[str, Any]],
    prompt: PromptConfig,
    target_response: str | None = None,
) -> list[dict[str, str]]:
    """Tạo danh sách tin nhắn dạng chat (system, user[, assistant]).

    Args:
        question: câu hỏi tiếng Việt.
        contexts: các đoạn `CorpusChunk` đã truy hồi, theo đúng thứ tự sẽ đánh số.
        prompt: cấu hình prompt.
        target_response: câu trả lời mục tiêu; chỉ truyền khi tạo mẫu huấn luyện QLoRA.
    """
    system = prompt.system.format(refusal_text=prompt.refusal_text)
    user = prompt.user_template.format(
        contexts=format_contexts(contexts, prompt.context_template),
        question=question,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if target_response is not None:
        messages.append({"role": "assistant", "content": target_response})
    return messages


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Áp chat template của tokenizer và trả về chuỗi văn bản (chưa tokenize).

    Trả về chuỗi thay vì token id vì ở transformers 5, `apply_chat_template(tokenize=True)` trả về
    dict thay vì list (đã gặp khi làm notebook Kaggle). Đếm token thì gọi `tokenizer(text)` sau.
    `enable_thinking=False` tắt chế độ suy luận của Qwen3; template của mô hình khác bỏ qua tham số này.
    """
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
