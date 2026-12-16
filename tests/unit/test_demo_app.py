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


def test_concurrent_questions_load_reader_once():
    # Người dùng bấm Stop rồi hỏi lại khi Qwen còn đang nạp: Chainlit chạy hai lượt trên hai luồng. Lượt sau phải chờ
    # lượt đầu nạp xong rồi dùng lại; hai lần nạp song song làm hỏng mô hình ("Cannot copy out of meta tensor").
    import threading
    import time

    def slow_reader(mode):
        time.sleep(0.2)
        return MockGenerativeReader()

    backend = _backend(reader_factory=Recorder(slow_reader))
    barrier = threading.Barrier(2)
    results = []

    def ask():
        barrier.wait()
        results.append(backend.ask(QUESTION, "all", "bm25", "generative", 3))

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(backend.reader_factory.calls) == 1
    assert len(results) == 2 and all(r["error"] is None for r in results)


def test_failed_load_is_retried_on_next_question():
    # Lần nạp lỗi không được giữ lại (và không giữ khóa): câu hỏi sau thử nạp lại.
    attempts = []

    def flaky_reader(mode):
        attempts.append(mode)
        if len(attempts) == 1:
            raise RuntimeError("CUDA out of memory")
        return MockGenerativeReader()

    backend = _backend(reader_factory=flaky_reader)
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["error"]
    assert backend.ask(QUESTION, "all", "bm25", "generative", 3)["error"] is None
    assert len(attempts) == 2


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


# ---------------------------------------------------------------- reader trích xuất thật (T038)
def _fake_from_pretrained(monkeypatch):
    from pathlib import Path

    from src.qa.reader import ExtractiveReader

    calls = []

    def fake(cls, checkpoint_dir, **kwargs):
        calls.append((Path(checkpoint_dir), kwargs))
        return "reader"

    monkeypatch.setattr(ExtractiveReader, "from_pretrained", classmethod(fake))
    return calls


def test_real_extractive_reader_loads_checkpoint_from_demo_config(monkeypatch, tmp_path):
    calls = _fake_from_pretrained(monkeypatch)
    cfg = load_config(CONFIG, [f"extractive_checkpoint_dir={tmp_path / 'qa'}"])
    assert app.make_reader_factory(cfg)("extractive") == "reader"
    refusal = load_config(cfg["generation_config"])["prompt"]["refusal_text"]
    assert calls == [(tmp_path / "qa", {"refusal_text": refusal})]


def test_real_extractive_reader_defaults_to_generation_config_checkpoint(monkeypatch):
    calls = _fake_from_pretrained(monkeypatch)
    cfg = load_config(CONFIG)
    assert cfg["extractive_checkpoint_dir"] is None
    app.make_reader_factory(cfg)("extractive")
    gen = load_config(cfg["generation_config"])
    assert calls[0][0] == app.ROOT / gen["extractive"]["checkpoint_dir"]


def test_zero_shot_mode_disables_adapter_on_shared_generator():
    import contextlib
    import threading

    events = []

    class _FakePeftModel:
        @contextlib.contextmanager
        def disable_adapter(self):
            events.append("disable_enter")
            try:
                yield
            finally:
                events.append("disable_exit")

    class _FakeGen:
        model = _FakePeftModel()

        def answer(self, question, contexts):
            events.append("answer")
            return {"answer": "ok [1].", "cited_ids": [contexts[0]["id"]]}

    lock = threading.Lock()
    gen = _FakeGen()
    ctx = [{"id": "c1", "text": "t", "title": "T"}]

    qlora_reader = app._AdapterModeReader(gen, use_adapter=True, lock=lock)
    qlora_reader.answer("Hỏi?", ctx)
    assert events == ["answer"]

    events.clear()
    zs_reader = app._AdapterModeReader(gen, use_adapter=False, lock=lock)
    zs_reader.answer("Hỏi?", ctx)
    assert events == ["disable_enter", "answer", "disable_exit"]


def test_demo_backend_accepts_zero_shot_reader_mode():
    backend = _backend(reader_factory=Recorder(lambda mode: MockGenerativeReader()))
    result = backend.ask(QUESTION, "all", "bm25", "zero_shot", 3)
    assert result["error"] is None and result["settings"]["reader_mode"] == "zero_shot"
    assert backend.reader_factory.calls == [("zero_shot",)]
