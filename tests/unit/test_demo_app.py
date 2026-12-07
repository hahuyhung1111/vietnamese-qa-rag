"""Kiểm thử phần xử lý của Chatbot Demo (T049), không cần GPU.

Người sở hữu: Hà Huy Hưng

Bộ truy hồi và bộ trả lời được thay bằng bản giả lập trong `tests/mocks.py` hoặc hàm giả; đồng hồ đo thời gian
được thay bằng dãy số cố định để kiểm tra `latency_sec`.
"""

from __future__ import annotations

import pytest

from src.demo import app
from src.runtime import load_config
from tests.mocks import MockExtractiveReader, MockGenerativeReader, MockRetriever, load_mock_corpus

QUESTION = "Sông Hồng bắt nguồn từ tỉnh nào?"
CONFIG = "configs/demo.yaml"


class Recorder:
    """Factory giả: ghi lại các lần được gọi."""

    def __init__(self, make):
        self.make, self.calls = make, []

    def __call__(self, *args):
        self.calls.append(args)
        return self.make(*args)


def _retriever_factory():
    return Recorder(lambda mode, chunks: MockRetriever({c["id"]: c for c in chunks}))


def _reader_factory():
    return Recorder(lambda mode: MockGenerativeReader() if mode == "generative" else MockExtractiveReader())


def _clock(*values):
    it = iter(values)
    return lambda: next(it)


def _backend(**kw):
    kw.setdefault("retriever_factory", _retriever_factory())
    kw.setdefault("reader_factory", _reader_factory())
    return app.DemoBackend(load_mock_corpus(), **kw)


# ---------------------------------------------------------------- câu hỏi rỗng
def test_empty_question_returns_message_without_loading_components():
    backend = _backend()
    result = backend.ask("   ")
    assert result["answer"] == "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."
    assert result["contexts"] == [] and result["cited_ids"] == [] and result["error"] is None
    assert backend.retriever_factory.calls == [] and backend.reader_factory.calls == []
    assert result["latency_sec"] >= 0


# ---------------------------------------------------------------- luồng chính
def test_answer_with_sources_and_latency():
    backend = _backend(clock=_clock(10.0, 12.5))
    result = backend.ask(QUESTION, "all", "bm25", "generative", 5)
    ctx_ids = [c["id"] for c in result["contexts"]]
    assert result["error"] is None
    assert 1 <= len(ctx_ids) <= 5 and len(set(ctx_ids)) == len(ctx_ids)
    assert [c["rank"] for c in result["contexts"]] == list(range(1, len(ctx_ids) + 1))
    scores = [c["score"] for c in result["contexts"]]
    assert scores == sorted(scores, reverse=True)
    assert result["cited_ids"] and set(result["cited_ids"]) <= set(ctx_ids)
    assert all(c["cited"] == (c["id"] in result["cited_ids"]) for c in result["contexts"])
    assert result["latency_sec"] == pytest.approx(2.5)
    assert result["settings"] == {"domain_filter": "all", "retriever_mode": "bm25", "reader_mode": "generative", "top_k": 5}


def test_contexts_keep_full_chunk_fields():
    result = _backend().ask(QUESTION, "all", "bm25", "generative", 3)
    corpus = load_mock_corpus()
    for c in result["contexts"]:
        for field in ("id", "title", "text", "domain", "source"):
            assert c[field] == corpus[c["id"]][field]


def test_extractive_mode_uses_extractive_reader():
    backend = _backend()
    backend.ask(QUESTION, "all", "bm25", "extractive", 3)
    assert backend.reader_factory.calls == [("extractive",)]


# ---------------------------------------------------------------- hai bước: truy hồi rồi trả lời (T060)
class CountingReader(MockGenerativeReader):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def answer(self, question, contexts):
        self.calls += 1
        return super().answer(question, contexts)


def test_begin_retrieves_contexts_before_reader_answers():
    # Giao diện hiện bước "Truy hồi" xong rồi mới chạy bước "Sinh câu trả lời".
    reader = CountingReader()
    backend = _backend(reader_factory=Recorder(lambda mode: reader))
    turn = backend.begin(QUESTION, "all", "bm25", "generative", 3)
    assert not turn.done
    assert turn.result["contexts"] and turn.result["answer"] == "" and reader.calls == 0
    result = backend.finish(turn)
    assert reader.calls == 1 and result["cited_ids"] and result["status"] == "answer"


def test_begin_then_finish_equals_ask():
    expected = _backend(clock=_clock(1.0, 3.5)).ask(QUESTION, "all", "bm25", "generative", 3)
    backend = _backend(clock=_clock(1.0, 3.5))
    assert backend.finish(backend.begin(QUESTION, "all", "bm25", "generative", 3)) == expected
    assert expected["latency_sec"] == pytest.approx(2.5)


def test_begin_empty_question_or_load_error_is_final():
    backend = _backend()
    turn = backend.begin("   ")
    assert turn.done and backend.finish(turn)["status"] == "empty"
    backend = _backend(retriever_factory=_failing)
    turn = backend.begin(QUESTION, "all", "bm25", "generative", 3)
    assert turn.done and backend.finish(turn)["status"] == "error"


# ---------------------------------------------------------------- câu giao tiếp (chào, cảm ơn, hỏi chatbot là ai)
SMALL_TALK = [
    {"patterns": ["hi", "hello", "chào", "xin chào"], "reply": "Chào bạn! Hãy đặt một câu hỏi."},
    {"patterns": ["cảm ơn", "thanks"], "reply": "Không có gì!"},
    {"patterns": ["bạn là ai", "bạn làm được gì"], "reply": "Mình là chatbot hỏi đáp dựa trên tài liệu."},
]
PARTICLES = ["bạn", "nhé", "nha", "ạ", "nhiều", "bot"]


def _talk_backend(**kw):
    return _backend(small_talk=SMALL_TALK, small_talk_particles=PARTICLES, **kw)


@pytest.mark.parametrize(("message", "reply"), [
    ("hi", "Chào bạn! Hãy đặt một câu hỏi."),
    ("  Hi!!  ", "Chào bạn! Hãy đặt một câu hỏi."),
    ("Xin chào bạn nhé", "Chào bạn! Hãy đặt một câu hỏi."),
    ("Cảm ơn nhiều ạ", "Không có gì!"),
    ("Bạn là ai?", "Mình là chatbot hỏi đáp dựa trên tài liệu."),
])
def test_small_talk_replies_without_retrieval(message, reply):
    backend = _talk_backend()
    result = backend.ask(message, "all", "bm25", "generative", 3)
    assert result["status"] == "smalltalk" and result["answer"] == reply
    assert result["contexts"] == [] and result["cited_ids"] == [] and result["error"] is None
    assert backend.retriever_factory.calls == [] and backend.reader_factory.calls == []
    assert backend.small_talk_reply(message) == reply


@pytest.mark.parametrize("message", [
    "Xin chào, Sông Hồng bắt nguồn từ đâu?",      # có câu hỏi kiến thức: vẫn đi luồng RAG
    "Chào mừng năm mới là ngày nào?",
    "Cảm ơn tiếng Anh là gì?",
    QUESTION,
])
def test_questions_containing_greeting_words_still_use_rag(message):
    backend = _talk_backend()
    assert backend.small_talk_reply(message) is None
    assert backend.ask(message, "all", "bm25", "generative", 3)["status"] != "smalltalk"


def test_small_talk_off_without_config():
    assert _backend().small_talk_reply("hi") is None


def test_chat_reply_for_small_talk_is_just_the_reply():
    result = _talk_backend().ask("hi")
    assert app.format_chat_reply(result) == "Chào bạn! Hãy đặt một câu hỏi."


def test_backend_from_config_reads_small_talk(tmp_path):
    cfg = load_config(CONFIG, [f"corpus_path={tmp_path / 'khong_co.jsonl'}", "use_mock_fallback=true"])
    backend = app.create_backend_from_config(cfg)
    assert backend.small_talk_reply("xin chào") and backend.small_talk_reply("cảm ơn bạn")
    assert backend.small_talk_reply("Sông Hồng bắt nguồn từ đâu?") is None


# ---------------------------------------------------------------- lọc miền, top_k
def test_domain_filter_builds_retriever_on_that_domain_only():
    backend = _backend()
    result = backend.ask("Người lao động làm thêm giờ tối đa bao nhiêu?", "law", "bm25", "generative", 10)
    (mode, chunks), = backend.retriever_factory.calls
    assert mode == "bm25" and {c["domain"] for c in chunks} == {"law"}
    assert all(c["domain"] == "law" for c in result["contexts"])


@pytest.mark.parametrize(("given", "expected"), [(0, 1), (-3, 1), (99, 10), (3.0, 3), ("4", 4)])
def test_top_k_is_clamped(given, expected):
    result = _backend().ask(QUESTION, "all", "bm25", "generative", given)
    assert result["settings"]["top_k"] == expected and len(result["contexts"]) <= expected


def test_domain_without_chunks_gives_refusal():
    corpus = {k: v for k, v in load_mock_corpus().items() if v["domain"] != "edu"}
    backend = app.DemoBackend(corpus, retriever_factory=_retriever_factory(), reader_factory=_reader_factory())
    result = backend.ask("Điều kiện tốt nghiệp là gì?", "edu", "bm25", "generative", 5)
    assert result["contexts"] == [] and result["cited_ids"] == [] and result["error"] is None
    assert result["answer"]


@pytest.mark.parametrize(
    "kwargs",
    [{"domain_filter": "news"}, {"retriever_mode": "tfidf"}, {"reader_mode": "chatgpt"}],
)
def test_invalid_choice_raises(kwargs):
    with pytest.raises(ValueError):
        _backend().ask(QUESTION, **kwargs)


# ---------------------------------------------------------------- nạp một lần, dùng lại
def test_components_are_cached_per_mode_and_domain():
    backend = _backend()
    backend.ask(QUESTION, "all", "bm25", "generative", 3)
    backend.ask("Vịnh Hạ Long ở đâu?", "all", "bm25", "generative", 3)
    assert len(backend.retriever_factory.calls) == 1 and len(backend.reader_factory.calls) == 1
    backend.ask(QUESTION, "wiki", "bm25", "generative", 3)
    assert len(backend.retriever_factory.calls) == 2


def test_latency_excludes_one_time_loading():
    # Đồng hồ chỉ được gọi hai lần quanh truy hồi + trả lời, không tính lúc nạp mô hình.
    backend = _backend(clock=_clock(100.0, 101.0))
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["latency_sec"] == pytest.approx(1.0)


# ---------------------------------------------------------------- lỗi và giả lập dự phòng
def _failing(*_):
    raise ImportError("chưa có src.retrieval.bm25")


def test_failed_component_uses_mock_when_fallback_enabled():
    backend = _backend(retriever_factory=_failing, reader_factory=_failing, use_mock_fallback=True)
    result = backend.ask(QUESTION, "all", "bm25", "generative", 3)
    assert result["error"] is None and result["cited_ids"]
    assert any("giả lập" in n and "bm25" in n for n in result["notices"])
    assert any("giả lập" in n and "generative" in n for n in result["notices"])


def test_failed_component_reports_error_when_fallback_disabled():
    result = _backend(retriever_factory=_failing).ask(QUESTION, "all", "bm25", "generative", 3)
    assert result["error"] and "chưa có src.retrieval.bm25" in result["error"]
    assert result["cited_ids"] == [] and result["contexts"] == []


def test_failed_load_is_retried_next_time():
    calls = []

    def flaky(mode, chunks):
        calls.append(mode)
        if len(calls) == 1:
            raise RuntimeError("lỗi tạm")
        return MockRetriever({c["id"]: c for c in chunks})

    backend = _backend(retriever_factory=flaky)
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["error"]
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["error"] is None


def test_reader_exception_becomes_error_message():
    class Broken:
        def answer(self, question, contexts):
            raise RuntimeError("CUDA out of memory")

    result = _backend(reader_factory=lambda mode: Broken()).ask(QUESTION, "all", "bm25", "generative", 3)
    assert "CUDA out of memory" in result["error"] and result["cited_ids"] == []
    assert result["contexts"]          # vẫn hiện các đoạn đã truy hồi


def test_reader_citing_unknown_chunk_is_rejected():
    class Liar:
        def answer(self, question, contexts):
            return {"answer": "Bịa [9].", "cited_ids": ["khong_ton_tai"]}

    result = _backend(reader_factory=lambda mode: Liar()).ask(QUESTION, "all", "bm25", "generative", 3)
    assert result["error"] and result["cited_ids"] == []


# ---------------------------------------------------------------- hiển thị
def _result(**kw):
    base = {
        "question": "Q?", "answer": "Hà Nội [1].", "cited_ids": ["c1"], "latency_sec": 2.5, "notices": [],
        "error": None, "status": "answer",
        "settings": {"domain_filter": "all", "retriever_mode": "bm25", "reader_mode": "generative", "top_k": 2},
        "contexts": [
            {"id": "c1", "title": "Thủ đô", "text": "Hà Nội là thủ đô.", "domain": "wiki", "source": "viquad",
             "rank": 1, "score": 3.14159, "cited": True},
            {"id": "c2", "title": "Sông <Hồng>", "text": "<script>alert(1)</script> & nước", "domain": "law",
             "source": "zalo", "rank": 2, "score": 1.0, "cited": False},
        ],
    }
    base.update(kw)
    return base


def test_sources_html_shows_all_fields_and_marks_cited():
    html = app.format_sources_html(_result())
    for text in ("[1]", "[2]", "c1", "c2", "wiki", "law", "viquad", "zalo", "3.1416", "Hà Nội là thủ đô.", "Thủ đô"):
        assert text in html
    assert html.count("Được trích dẫn") == 1
    assert html.index("Được trích dẫn") < html.index("c2")


def test_sources_html_uses_theme_variables_and_left_border_for_cited():
    # Không nền trắng hay chữ màu cứng: dùng biến CSS của Gradio để đọc được ở cả giao diện sáng và tối.
    html = app.format_sources_html(_result())
    assert "var(--background-fill-secondary)" in html and "var(--body-text-color)" in html
    assert "#ffffff" not in html.lower() and "background:white" not in html
    assert html.count("border-left:4px solid") == 1          # chỉ thẻ được trích


def test_sources_html_escapes_text():
    html = app.format_sources_html(_result())
    assert "<script>" not in html and "&lt;script&gt;" in html and "Sông &lt;Hồng&gt;" in html


def test_sources_html_empty():
    assert "Không có đoạn" in app.format_sources_html(_result(contexts=[]))


def test_chat_reply_shows_answer_and_latency_only():
    reply = app.format_chat_reply(_result(notices=["bộ truy hồi 'bm25': dùng bản giả lập"]))
    assert "Hà Nội [1]." in reply and "2.50 giây" in reply
    assert "giả lập" not in reply and "vượt" not in reply
    assert "vượt" in app.format_chat_reply(_result(latency_sec=16.2))


def test_chat_reply_marks_refusal_and_error():
    reply = app.format_chat_reply(_result(cited_ids=[], status="refusal",
                                          answer="Không tìm thấy thông tin trong tài liệu."))
    assert "từ chối" in reply.lower() and "giây" in reply
    reply = app.format_chat_reply(_result(error="Lỗi X <b>", status="error"))
    assert "Lỗi X" in reply and "<b>" not in reply


def test_chat_reply_escapes_html_in_answer():
    assert "<img" not in app.format_chat_reply(_result(answer="<img src=x onerror=alert(1)> [1]"))


def test_tech_info_has_settings_latency_and_notices():
    info = app.format_tech_info(_result(notices=["bộ truy hồi 'bm25': dùng bản giả lập"], error="Lỗi <X>"))
    for text in ("bm25", "generative", "top_k", "2", "2.50", "'bm25': dùng bản giả lập", "Lỗi &lt;X&gt;"):
        assert text in info
    assert "&#x27;" not in info


# ---------------------------------------------------------------- dựng từ config
def test_backend_from_config_falls_back_to_mock_corpus(tmp_path):
    cfg = load_config(CONFIG, [f"corpus_path={tmp_path / 'khong_co.jsonl'}", "use_mock_fallback=true"])
    backend = app.create_backend_from_config(cfg)
    assert set(backend.corpus) == set(load_mock_corpus())
    assert any("kho giả lập" in n for n in backend.startup_notices)
    result = backend.ask(QUESTION, "all", "hybrid", "generative", 3)
    assert result["error"] is None and result["cited_ids"]      # chưa có retriever/LLM thật -> giả lập


def test_backend_from_config_without_fallback_needs_corpus(tmp_path):
    cfg = load_config(CONFIG, [f"corpus_path={tmp_path / 'khong_co.jsonl'}", "use_mock_fallback=false"])
    with pytest.raises(FileNotFoundError):
        app.create_backend_from_config(cfg)


def test_backend_from_config_reads_corpus_file(tmp_path):
    src = load_mock_corpus()
    path = tmp_path / "corpus.jsonl"
    from src.runtime import save_jsonl

    save_jsonl(path, [c for c in src.values() if c["domain"] == "wiki"])
    backend = app.create_backend_from_config(load_config(CONFIG, [f"corpus_path={path}"]))
    assert {c["domain"] for c in backend.corpus.values()} == {"wiki"} and backend.startup_notices == []


def test_default_retriever_factory_rejects_modes_not_wired_yet():
    with pytest.raises(NotImplementedError):
        app.default_retriever_factory("dense", list(load_mock_corpus().values()))


# ---------------------------------------------------------------- giao diện dạng chat
def test_chat_turn_appends_question_and_reply():
    backend = _backend(clock=_clock(1.0, 3.0))
    history, sources, info, banner, box = app.chat_turn(backend, QUESTION, [], "all", "bm25", "generative", 3)
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == QUESTION
    assert "Sông Hồng" in history[1]["content"] and "2.00 giây" in history[1]["content"]
    assert "Được trích dẫn" in sources and "bm25" in info and box == "" and banner == ""


def test_chat_turn_keeps_previous_messages():
    backend = _backend()
    old = [{"role": "user", "content": "Câu cũ"}, {"role": "assistant", "content": "Trả lời cũ"}]
    history, *_ = app.chat_turn(backend, QUESTION, old, "all", "bm25", "generative", 3)
    assert history[:2] == old and len(history) == 4
    assert old == [{"role": "user", "content": "Câu cũ"}, {"role": "assistant", "content": "Trả lời cũ"}]


def test_chat_turn_empty_message_shows_reminder_bubble():
    backend = _backend()
    history, sources, info, banner, box = app.chat_turn(backend, "  ", [], "all", "bm25", "generative", 3)
    assert history == [{"role": "assistant", "content": "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."}]
    assert backend.retriever_factory.calls == []


def test_chat_turn_puts_mock_notices_in_tech_info_not_in_reply():
    backend = _backend(retriever_factory=_failing, use_mock_fallback=True)
    history, _, info, banner, _ = app.chat_turn(backend, QUESTION, [], "all", "bm25", "generative", 3)
    assert "giả lập" not in history[1]["content"] and "giả lập" in info
    assert "giả lập" in banner and "bộ truy hồi 'bm25'" in banner


def test_build_ui_is_a_chat_with_sidebar_and_tech_accordion():
    gr = pytest.importorskip("gradio")
    ui = app.build_ui(_backend(), load_config(CONFIG, ["use_mock_fallback=true"]))
    blocks = list(ui.blocks.values())
    assert isinstance(ui, gr.Blocks)
    assert any(isinstance(b, gr.Chatbot) for b in blocks)
    assert any(isinstance(b, gr.Sidebar) for b in blocks)
    assert any(isinstance(b, gr.Accordion) and b.label == "Thông tin kỹ thuật" for b in blocks)


def test_theme_is_soft_emerald_slate():
    gr = pytest.importorskip("gradio")
    theme = app.make_theme()
    assert isinstance(theme, gr.themes.Soft)
    kwargs = app.launch_kwargs(load_config(CONFIG))
    assert kwargs["server_port"] == 7860 and kwargs["share"] is False


# ---------------------------------------------------------------- dòng báo chế độ giả lập
def test_result_lists_mock_components():
    assert _backend().ask(QUESTION, "all", "bm25", "generative", 3)["mock_components"] == []
    backend = _backend(retriever_factory=_failing, reader_factory=_failing, use_mock_fallback=True)
    result = backend.ask(QUESTION, "all", "bm25", "generative", 3)
    assert result["mock_components"] == ["bộ truy hồi 'bm25'", "bộ trả lời 'generative'"]


def test_mock_corpus_is_listed(tmp_path):
    cfg = load_config(CONFIG, [f"corpus_path={tmp_path / 'khong_co.jsonl'}", "use_mock_fallback=true"])
    backend = app.create_backend_from_config(cfg, retriever_factory=_retriever_factory(),
                                             reader_factory=_reader_factory())
    assert backend.mock_components == ["kho tài liệu"]
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["mock_components"] == ["kho tài liệu"]
    assert "kho tài liệu" in app.initial_mock_banner(backend)


def test_mock_banner_text():
    assert app.format_mock_banner([]) == ""
    banner = app.format_mock_banner(["kho tài liệu", "bộ trả lời 'generative'"])
    assert "Chế độ giả lập" in banner and "kho tài liệu" in banner
    assert "không phải của mô hình thật" in banner
    # chỉ kho/retriever giả lập: câu trả lời vẫn của mô hình thật, không ghi câu trên
    assert "không phải của mô hình thật" not in app.format_mock_banner(["bộ truy hồi 'bm25'"])


def test_initial_banner_empty_without_mock():
    assert app.initial_mock_banner(_backend()) == ""


def test_build_ui_has_mock_banner_element():
    gr = pytest.importorskip("gradio")
    ui = app.build_ui(_backend(), load_config(CONFIG, ["use_mock_fallback=true"]))
    assert any(getattr(b, "elem_id", None) == "mock-banner" for b in ui.blocks.values())


# ---------------------------------------------------------------- bố cục, tiêu đề, màu sắc (T059)
def test_header_html_has_title_subtitle_and_feature_badges():
    header = app.format_header_html()
    assert 'id="app-header"' not in header        # elem_id do gr.HTML gắn, hàm chỉ trả nội dung
    assert "Chatbot hỏi đáp tiếng Việt" in header
    for badge in ("Trích dẫn nguồn [n]", "Từ chối khi thiếu căn cứ", "Wiki · Luật · Giáo dục"):
        assert badge in header
    assert header.count('class="badge"') == len(app.HEADER_BADGES)


def test_sources_html_starts_with_summary_counts():
    html = app.format_sources_html(_result())
    assert "2 đoạn truy hồi · 1 được trích dẫn" in html
    assert html.index("2 đoạn truy hồi") < html.index("[1]")


def test_sources_placeholder_before_first_question():
    assert "Chưa có câu hỏi" in app.SOURCES_PLACEHOLDER
    assert "#ffffff" not in app.SOURCES_PLACEHOLDER.lower()


def test_ui_css_centers_page_and_styles_header_without_hardcoded_white_cards():
    css = app.UI_CSS
    for selector in ("max-width", "#app-header", "#sources-card", "#app-footer", ".badge"):
        assert selector in css
    assert "#ffffff" not in css.lower() and "background: white" not in css


def test_build_ui_has_header_sources_card_footer_and_responsive_columns():
    gr = pytest.importorskip("gradio")
    ui = app.build_ui(_backend(), load_config(CONFIG, ["use_mock_fallback=true"]))
    blocks = list(ui.blocks.values())
    ids = {getattr(b, "elem_id", None) for b in blocks}
    assert {"app-header", "sources-card", "app-footer", "sources-panel", "chat-input"} <= ids
    columns = [b for b in blocks if isinstance(b, gr.Column)]
    # độ rộng tối thiểu để màn hình hẹp tự xếp khung nguồn xuống dưới khung chat
    assert len(columns) >= 2 and all((c.min_width or 0) >= 320 for c in columns)
