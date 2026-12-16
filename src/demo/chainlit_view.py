"""Định dạng nội dung cho giao diện Chainlit (`src/demo/chainlit_app.py`), không import Chainlit.

Người sở hữu: Hà Huy Hưng

Nhận kết quả của `DemoBackend.ask` và trả về chuỗi Markdown cho tin nhắn, tóm tắt hai bước (truy hồi, sinh câu
trả lời) và nội dung các thẻ nguồn. Mỗi thẻ nguồn tên là `[n]`: Chainlit biến chỗ nào
trong tin nhắn trùng tên thẻ thành link, bấm vào thì thẻ mở ở khung bên (`display="side"`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.demo.app import LATENCY_TARGET_SEC


def source_name(rank: int) -> str:
    """Tên thẻ nguồn trùng số trích dẫn trong câu trả lời, ví dụ rank 1 -> `[1]`."""
    return f"[{int(rank)}]"


def source_elements(result: Mapping[str, Any]) -> list[dict[str, str]]:
    """Một thẻ cho mỗi đoạn truy hồi: tiêu đề, id, miền, nguồn, điểm truy hồi và nguyên văn đoạn."""
    elements = []
    for c in result.get("contexts") or []:
        cited = " · **Được trích dẫn**" if c.get("cited") else ""
        content = (f"### {c.get('title', '')}\n\n"
                   f"`{c.get('id', '')}` · miền: {c.get('domain', '')} · nguồn: {c.get('source', '')} · "
                   f"điểm: {float(c.get('score', 0.0)):.4f}{cited}\n\n"
                   f"{c.get('text', '')}")
        elements.append({"name": source_name(c.get("rank", 0)), "content": content, "display": "side"})
    return elements


def retrieval_step_text(result: Mapping[str, Any]) -> str:
    """Tóm tắt bước truy hồi: số đoạn, bộ truy hồi, miền và top_k."""
    st = result.get("settings", {})
    return (f"Truy hồi {len(result.get('contexts') or [])} đoạn bằng `{st.get('retriever_mode', '')}` "
            f"(miền `{st.get('domain_filter', '')}`, top_k = {st.get('top_k', '')}).")


def answer_step_text(result: Mapping[str, Any]) -> str:
    """Tóm tắt bước sinh câu trả lời: chế độ trả lời, số đoạn được trích, thời gian phản hồi."""
    st = result.get("settings", {})
    return (f"Chế độ `{st.get('reader_mode', '')}` · {len(result.get('cited_ids') or [])} đoạn được trích · "
            f"thời gian phản hồi {float(result.get('latency_sec', 0.0)):.2f} giây.")


def answer_markdown(result: Mapping[str, Any]) -> str:
    """Tin nhắn trả lời: câu trả lời (giữ nguyên các [n] để bấm mở nguồn), dòng liệt kê nguồn, thời gian phản hồi."""
    status = result.get("status")
    if status in ("empty", "smalltalk"):
        return str(result.get("answer", ""))
    if status == "error":
        return f"**Lỗi:** {result.get('error', '')}"
    lines = []
    if status == "refusal":
        lines.append("**Hệ thống từ chối trả lời** (tài liệu truy hồi không đủ căn cứ).")
    lines.append(str(result.get("answer", "")))
    contexts = result.get("contexts") or []
    if contexts:
        lines.append("Nguồn: " + " · ".join(f"{source_name(c.get('rank', 0))} {c.get('title', '')}" for c in contexts))
    latency = float(result.get("latency_sec", 0.0))
    target = (f"vượt mục tiêu {LATENCY_TARGET_SEC:.0f} giây" if latency > LATENCY_TARGET_SEC
              else f"mục tiêu < {LATENCY_TARGET_SEC:.0f} giây")
    lines.append(f"*Thời gian phản hồi: {latency:.2f} giây ({target})*")
    return "\n\n".join(lines)


def welcome_markdown(mock_components: Sequence[str]) -> str:
    """Tin nhắn chào khi mở chat; báo các thành phần đang dùng bản giả lập nếu có."""
    text = ("**Chatbot hỏi đáp tiếng Việt có trích dẫn nguồn.** Trả lời dựa trên tài liệu truy hồi, ghi số nguồn "
            "[n] sau thông tin lấy từ tài liệu (bấm vào [n] để xem đoạn gốc); từ chối khi tài liệu không đủ căn cứ. "
            "Đổi miền, bộ truy hồi, chế độ trả lời và top_k ở nút cài đặt cạnh ô nhập.")
    if mock_components:
        text += (f"\n\n> **Chế độ giả lập:** {', '.join(mock_components)} đang dùng bản giả lập trong "
                 "`tests/mocks.py`.")
    return text


EXAMPLE_ACTION = "ask_example"


def example_questions(config: Mapping[str, Any], default: Sequence[str]) -> list[str]:
    """Câu hỏi mẫu hiện thành nút bấm: `example_questions` trong config (bỏ khoảng trắng và câu rỗng), không có thì
    dùng `default`."""
    raw = config.get("example_questions") or default
    return [q.strip() for q in raw if isinstance(q, str) and q.strip()]


def follow_up_questions(questions: Sequence[str], asked: str, limit: int = 3) -> list[str]:
    """Gợi ý dưới mỗi câu trả lời: tối đa `limit` câu mẫu đứng sau câu vừa hỏi (hết danh sách thì quay về đầu).
    Câu tự gõ không có trong danh sách thì gợi ý từ đầu; không gợi ý lại câu vừa hỏi."""
    asked = asked.strip()
    start = questions.index(asked) + 1 if asked in questions else 0
    ordered = list(questions[start:]) + list(questions[:start])
    return [q for q in ordered if q != asked][:limit]


def example_actions(questions: Sequence[str]) -> list[dict[str, Any]]:
    """Mỗi câu hỏi mẫu là một nút bấm; bấm nút thì gửi đúng câu đó (`payload["question"]`)."""
    return [{"name": EXAMPLE_ACTION, "payload": {"question": q}, "label": q} for q in questions]
