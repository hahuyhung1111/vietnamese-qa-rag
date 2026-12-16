"""Giao diện Chainlit của Chatbot Demo (T060), dựa trên phần xử lý `DemoBackend` (`src/demo/app.py`).

Người sở hữu: Hà Huy Hưng

Khởi chạy bằng `python scripts/run_demo.py` (script đặt CHAINLIT_APP_ROOT về `src/demo/chainlit_ui/` để Chainlit
đọc cấu hình và bản dịch tiếng Việt trong repo, truyền DEMO_CONFIG và DEMO_OVERRIDES).

Mỗi câu hỏi:
1. Bước "Truy hồi tài liệu" (`DemoBackend.begin`): chỉ báo chạy trong lúc truy hồi, xong ghi số đoạn và bộ truy hồi.
2. Bước "Sinh câu trả lời" (`DemoBackend.finish`): chỉ báo chạy trong lúc mô hình sinh, xong ghi số đoạn được
   trích và thời gian phản hồi.
3. Tin nhắn trả lời; mỗi đoạn nguồn là một thẻ tên `[n]`, bấm `[n]` trong câu trả lời để mở đoạn ở khung bên.

Miền, bộ truy hồi, chế độ trả lời và top_k chỉnh ở bảng tùy chọn cạnh ô nhập (`cl.ChatSettings`).
Câu giao tiếp (chào, cảm ơn, hỏi chatbot là ai; mẫu trong `small_talk` của `configs/demo.yaml`) được đáp ngay,
không hiện bước truy hồi.
Câu hỏi mẫu (`example_questions` trong `configs/demo.yaml`) hiện thành nút dưới tin nhắn chào; bấm là hỏi. Sau mỗi
câu trả lời hiện thêm `follow_up_count` câu mẫu kế tiếp làm gợi ý (bỏ câu giao tiếp như "Xin chào").
`DEMO_AUTO_ASK=1`: tự hỏi câu mẫu đầu tiên khi mở trang (dùng khi chụp màn hình); `DEMO_AUTO_ASK=<câu>`: hỏi câu đó.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import Select, Slider  # noqa: E402

from src.demo import chainlit_view as view  # noqa: E402
from src.demo.app import (  # noqa: E402
    DOMAINS,
    EXAMPLE_QUESTIONS,
    READER_MODES,
    RETRIEVER_MODES,
    create_backend_from_config,
)
from src.runtime import load_config, set_seed  # noqa: E402

CONFIG = load_config(os.environ.get("DEMO_CONFIG", str(ROOT / "configs" / "demo.yaml")),
                     [o for o in os.environ.get("DEMO_OVERRIDES", "").split("\n") if o.strip()])
set_seed(int(CONFIG["experiment"]["seed"]))
BACKEND = create_backend_from_config(CONFIG)
EXAMPLES = view.example_questions(CONFIG, EXAMPLE_QUESTIONS)
FOLLOW_UP_POOL = [q for q in EXAMPLES if BACKEND.small_talk_reply(q) is None]  # gợi ý chỉ gồm câu hỏi thật
FOLLOW_UP_COUNT = int(CONFIG.get("follow_up_count", 3))


def _follow_up_actions(question: str) -> list:
    return [cl.Action(**a) for a in view.example_actions(
        view.follow_up_questions(FOLLOW_UP_POOL, question, FOLLOW_UP_COUNT))]


def _settings_widgets() -> list:
    d = BACKEND.defaults
    return [
        Select(id="domain_filter", label="Miền tài liệu", values=list(DOMAINS),
               initial_index=list(DOMAINS).index(d["domain_filter"])),
        Select(id="retriever_mode", label="Bộ truy hồi", values=list(RETRIEVER_MODES),
               initial_index=list(RETRIEVER_MODES).index(d["retriever_mode"])),
        Select(id="reader_mode", label="Chế độ trả lời", values=list(READER_MODES),
               initial_index=list(READER_MODES).index(d["reader_mode"])),
        Slider(id="top_k", label="Số đoạn truy hồi (top_k)", initial=d["top_k"], min=1, max=BACKEND.top_k_max, step=1),
    ]


async def _answer(question: str) -> None:
    s = cl.user_session.get("settings") or dict(BACKEND.defaults)
    if BACKEND.small_talk_reply(question) is not None:  # câu chào/cảm ơn: đáp ngay, không hiện bước truy hồi
        result = BACKEND.ask(question, s["domain_filter"], s["retriever_mode"], s["reader_mode"], s["top_k"])
        await cl.Message(content=view.answer_markdown(result), actions=_follow_up_actions(question)).send()
        return
    async with cl.Step(name="Truy hồi tài liệu", type="retrieval", show_input=False) as step:
        turn = await cl.make_async(BACKEND.begin)(question, s["domain_filter"], s["retriever_mode"],
                                                  s["reader_mode"], s["top_k"])
        step.output = view.retrieval_step_text(turn.result)
    if not turn.done:
        async with cl.Step(name="Sinh câu trả lời", type="llm", show_input=False) as step:
            await cl.make_async(BACKEND.finish)(turn)
            step.output = view.answer_step_text(turn.result)
    result = turn.result
    elements = [cl.Text(name=e["name"], content=e["content"], display=e["display"])
                for e in view.source_elements(result)]
    await cl.Message(content=view.answer_markdown(result), elements=elements,
                     actions=_follow_up_actions(question)).send()


@cl.on_chat_start
async def on_chat_start() -> None:
    """Mở phiên chat: gửi bảng cài đặt, lưu cài đặt mặc định và tin nhắn chào; `DEMO_AUTO_ASK` để tự hỏi thử."""
    settings = await cl.ChatSettings(_settings_widgets()).send()
    cl.user_session.set("settings", {**BACKEND.defaults, **settings})
    actions = [cl.Action(**a) for a in view.example_actions(EXAMPLES)]
    await cl.Message(content=view.welcome_markdown(BACKEND.mock_components), actions=actions).send()
    auto = os.environ.get("DEMO_AUTO_ASK", "")
    if auto:
        question = EXAMPLE_QUESTIONS[0] if auto == "1" else auto
        await cl.Message(content=question, type="user_message").send()
        await _answer(question)


@cl.action_callback(view.EXAMPLE_ACTION)
async def on_example(action: cl.Action) -> None:
    """Bấm nút câu hỏi mẫu: hiện câu hỏi như người dùng gõ rồi trả lời. Nút vẫn giữ để bấm lại."""
    question = str(action.payload["question"])
    await cl.Message(content=question, type="user_message").send()
    await _answer(question)


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    """Lưu cài đặt mới (miền, bộ truy hồi, chế độ trả lời, top_k) vào phiên chat."""
    cl.user_session.set("settings", {**BACKEND.defaults, **settings})


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Trả lời một câu hỏi của người dùng."""
    await _answer(message.content)
