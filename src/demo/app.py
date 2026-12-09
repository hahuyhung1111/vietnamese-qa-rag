"""Chatbot Demo hỏi đáp tiếng Việt có trích dẫn, giao diện web Gradio (T049).

Người sở hữu: Hà Huy Hưng

Luồng một câu hỏi (`DemoBackend.ask`):

1. Kiểm tra lựa chọn (miền, bộ truy hồi, chế độ trả lời), kẹp `top_k` về [1, `top_k_max`].
2. Câu hỏi rỗng: trả ngay thông điệp nhắc nhập câu hỏi, không nạp mô hình.
3. Lấy bộ truy hồi cho cặp (chế độ, miền) và bộ trả lời cho chế độ; mỗi thứ chỉ nạp một lần rồi dùng lại.
   Lọc miền bằng cách dựng bộ truy hồi trên riêng các đoạn của miền đó, nên top_k luôn là top_k của miền.
4. Bấm giờ (`latency_sec`) chỉ quanh bước truy hồi và trả lời, không tính lần nạp mô hình đầu tiên.
5. Kiểm tra kết quả theo hợp đồng: `validate_retrieval_candidates` và `validate_grounded_answer`
   (mọi `cited_ids` phải nằm trong các đoạn đưa vào).

Bản giả lập dự phòng: khi `use_mock_fallback` bật, thành phần nào không nạp được (chưa có retriever của US1,
chưa có reader của US2, máy không có GPU cho Qwen) được thay bằng bản trong `tests/mocks.py`, và giao diện ghi rõ
thành phần nào đang là giả lập. Khi tắt, lỗi nạp được hiện trong khung câu trả lời, ứng dụng không dừng.

Phần hiển thị (`format_chat_reply`, `format_tech_info`, `format_sources_html`, `chat_turn`) là hàm thuần, escape mọi
chuỗi từ kho và mô hình trước khi chèn vào HTML. `build_ui` chỉ nối các hàm trên vào giao diện chat: khung tiêu đề
ở trên, thanh bên chứa tùy chọn, giữa là hội thoại, phải là khung tài liệu nguồn (màn hình hẹp thì xuống dưới),
chân trang ở cuối; cảnh báo giả lập nằm trong mục "Thông tin kỹ thuật".
"""

from __future__ import annotations

import html
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.demo.retrievers import RETRIEVER_MODES
from src.retrieval.base import validate_retrieval_candidates
from src.runtime import load_config, load_jsonl, validate_corpus_chunk, validate_grounded_answer

ROOT = Path(__file__).resolve().parents[2]

DOMAINS = ("all", "wiki", "law", "edu")
READER_MODES = ("generative", "extractive")
LATENCY_TARGET_SEC = 15.0
DEFAULT_EMPTY_QUESTION_MESSAGE = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ."
EXAMPLE_QUESTIONS = (
    "Sông Hồng bắt nguồn từ đâu?",
    "Người lao động được làm thêm tối đa bao nhiêu giờ?",
    "Sinh viên cần điều kiện gì để được công nhận tốt nghiệp?",
)

RetrieverFactory = Callable[[str, list[dict[str, Any]]], Any]
ReaderFactory = Callable[[str], Any]


class ComponentError(RuntimeError):
    """Không nạp được bộ truy hồi hoặc bộ trả lời (và không dùng giả lập)."""


# ---------------------------------------------------------------- nạp thành phần thật
def make_retriever_factory(config: Mapping[str, Any]) -> RetrieverFactory:
    """Bộ truy hồi thật của US1 (`src/demo/retrievers.py`) theo `retrieval_config` của demo.

    Phần kho của một miền dùng chỉ mục riêng (hậu tố `_wiki`, `_law`, `_edu`) để không ghi đè chỉ mục cả kho mà
    `scripts/eval_rag.py` cũng dùng; một bộ nhớ đệm chung giữ mô hình bge-m3/reranker và BM25/Dense đã dựng, nên đổi
    chế độ hay đổi miền không nạp lại mô hình.
    """
    cache: dict[Any, Any] = {}
    retrieval_cfg: dict[str, Any] = {}

    def factory(mode: str, chunks: list[dict[str, Any]]) -> Any:
        from src.demo.retrievers import build_retriever

        if not retrieval_cfg:
            retrieval_cfg.update(load_config(_resolve(config.get("retrieval_config", "configs/retrieval.yaml"))))
        domains = sorted({str(c.get("domain", "")) for c in chunks})
        suffix = f"_{domains[0]}" if len(domains) == 1 else ""
        return build_retriever(mode, {c["id"]: c for c in chunks}, retrieval_cfg, index_suffix=suffix, cache=cache)

    return factory


default_retriever_factory = make_retriever_factory({})


def make_reader_factory(config: Mapping[str, Any]) -> ReaderFactory:
    """Bộ trả lời thật: `RAGGenerator` (Qwen3-4B 4-bit, có/không adapter) hoặc `ExtractiveReader` của US2."""

    def factory(mode: str) -> Any:
        if mode == "generative":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Qwen3-4B 4-bit cần GPU CUDA")
            from src.generation.generator import RAGGenerator

            gen_cfg = load_config(_resolve(config["generation_config"]))
            if config.get("adapter_dir"):
                gen_cfg["lora"]["adapter_dir"] = str(config["adapter_dir"])
            return RAGGenerator(gen_cfg, use_lora_adapter=bool(config.get("use_lora_adapter", False)))
        from src.qa.reader import ExtractiveReader

        return ExtractiveReader()

    return factory


def _mock_retriever(chunks: list[dict[str, Any]]) -> Any:
    from tests.mocks import MockRetriever

    return MockRetriever({c["id"]: c for c in chunks})


def _mock_reader(mode: str) -> Any:
    from tests.mocks import MockExtractiveReader, MockGenerativeReader

    return MockGenerativeReader() if mode == "generative" else MockExtractiveReader()


# ---------------------------------------------------------------- xử lý câu hỏi
def _normalize_talk(text: str) -> str:
    """Chuẩn hóa để so câu giao tiếp: NFC, chữ thường, bỏ dấu câu và ký hiệu, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join("".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text).split())


@dataclass
class Turn:
    """Một lượt hỏi đang xử lý dở giữa `DemoBackend.begin` (truy hồi) và `DemoBackend.finish` (trả lời)."""

    result: dict[str, Any]
    reader: Any = None
    start: float = 0.0
    done: bool = False


class DemoBackend:
    """Phần xử lý của demo, không phụ thuộc Gradio."""

    def __init__(
        self,
        corpus: Mapping[str, Mapping[str, Any]],
        *,
        retriever_factory: RetrieverFactory = default_retriever_factory,
        reader_factory: ReaderFactory | None = None,
        use_mock_fallback: bool = False,
        default_domain: str = "all",
        default_retriever_mode: str = "hybrid",
        default_reader_mode: str = "generative",
        default_top_k: int = 5,
        top_k_max: int = 10,
        empty_question_message: str = DEFAULT_EMPTY_QUESTION_MESSAGE,
        startup_notices: Sequence[str] = (),
        mock_components: Sequence[str] = (),
        small_talk: Sequence[Mapping[str, Any]] = (),
        small_talk_particles: Sequence[str] = (),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.corpus = {cid: dict(c) for cid, c in corpus.items()}
        self.retriever_factory = retriever_factory
        self.reader_factory = reader_factory if reader_factory is not None else make_reader_factory({})
        self.use_mock_fallback = use_mock_fallback
        self.defaults = {"domain_filter": default_domain, "retriever_mode": default_retriever_mode,
                         "reader_mode": default_reader_mode, "top_k": default_top_k}
        self.top_k_max = int(top_k_max)
        self.empty_question_message = empty_question_message
        self.startup_notices = list(startup_notices)
        self.mock_components = list(mock_components)  # thành phần giả lập từ lúc khởi động (kho tài liệu)
        self.clock = clock
        self._components: dict[tuple, tuple[Any, str | None, str | None]] = {}
        self._particles = {_normalize_talk(p) for p in small_talk_particles}
        self._small_talk = {self._strip_particles(_normalize_talk(pattern)): str(group["reply"])
                            for group in small_talk for pattern in group["patterns"]}

    def _strip_particles(self, text: str) -> str:
        tokens = text.split()
        while tokens and tokens[-1] in self._particles:
            tokens.pop()
        return " ".join(tokens)

    def small_talk_reply(self, message: Any) -> str | None:
        """Lời đáp cho tin nhắn chỉ là câu giao tiếp (chào, cảm ơn, hỏi chatbot là ai), không qua truy hồi.

        Chỉ khớp khi CẢ tin nhắn (bỏ dấu câu, chữ hoa và các tiểu từ cuối câu như "bạn", "nhé", "ạ") trùng một mẫu
        trong `small_talk` của config; câu có nội dung khác ("Xin chào, Sông Hồng bắt nguồn từ đâu?") vẫn đi luồng RAG.
        """
        if not isinstance(message, str) or not self._small_talk:
            return None
        return self._small_talk.get(self._strip_particles(_normalize_talk(message)))

    def _chunks(self, domain: str) -> list[dict[str, Any]]:
        return [c for c in self.corpus.values() if domain == "all" or c.get("domain") == domain]

    def _component(self, key: tuple, label: str, build: Callable[[], Any], mock: Callable[[], Any],
                   notices: list[str], mocks: list[str]) -> Any:
        if key not in self._components:
            try:
                self._components[key] = (build(), None, None)
            except Exception as err:  # thiếu mô-đun, thiếu GPU, lỗi tải mô hình...
                reason = f"{type(err).__name__}: {err}"
                if not self.use_mock_fallback:
                    raise ComponentError(f"Không nạp được {label}: {reason}") from err
                self._components[key] = (mock(), f"{label}: dùng bản giả lập trong tests/mocks.py ({reason})", label)
        component, notice, mock_label = self._components[key]
        if notice:
            notices.append(notice)
        if mock_label:
            mocks.append(mock_label)
        return component

    def _settings(self, domain_filter, retriever_mode, reader_mode, top_k) -> dict[str, Any]:
        s = {
            "domain_filter": domain_filter if domain_filter is not None else self.defaults["domain_filter"],
            "retriever_mode": retriever_mode if retriever_mode is not None else self.defaults["retriever_mode"],
            "reader_mode": reader_mode if reader_mode is not None else self.defaults["reader_mode"],
        }
        for name, allowed in (("domain_filter", DOMAINS), ("retriever_mode", RETRIEVER_MODES),
                              ("reader_mode", READER_MODES)):
            if s[name] not in allowed:
                raise ValueError(f"{name} phải thuộc {allowed}, nhận {s[name]!r}")
        k = int(float(top_k if top_k is not None else self.defaults["top_k"]))
        s["top_k"] = min(max(k, 1), self.top_k_max)
        return s

    def ask(
        self,
        question: str,
        domain_filter: str | None = None,
        retriever_mode: str | None = None,
        reader_mode: str | None = None,
        top_k: int | float | str | None = None,
    ) -> dict[str, Any]:
        """Trả lời một câu hỏi. Kết quả gồm câu trả lời, các đoạn nguồn (kèm hạng, điểm, cờ được trích),
        `latency_sec`, các thông báo (giả lập) và lỗi nếu có."""
        return self.finish(self.begin(question, domain_filter, retriever_mode, reader_mode, top_k))

    def begin(
        self,
        question: str,
        domain_filter: str | None = None,
        retriever_mode: str | None = None,
        reader_mode: str | None = None,
        top_k: int | float | str | None = None,
    ) -> Turn:
        """Bước 1: kiểm tra lựa chọn, nạp thành phần, truy hồi. `Turn.done` = kết quả đã cuối (câu rỗng, lỗi)."""
        settings = self._settings(domain_filter, retriever_mode, reader_mode, top_k)
        notices = list(self.startup_notices)
        mocks = list(self.mock_components)
        result: dict[str, Any] = {
            "question": question, "answer": "", "cited_ids": [], "contexts": [], "latency_sec": 0.0,
            "notices": notices, "mock_components": mocks, "error": None, "status": "answer", "settings": settings,
        }
        if not isinstance(question, str) or not question.strip():
            result.update(answer=self.empty_question_message, status="empty")
            return Turn(result, done=True)
        reply = self.small_talk_reply(question)
        if reply is not None:
            result.update(answer=reply, status="smalltalk")
            return Turn(result, done=True)

        domain, k = settings["domain_filter"], settings["top_k"]
        r_mode, a_mode = settings["retriever_mode"], settings["reader_mode"]
        chunks = self._chunks(domain)
        try:
            retriever = None
            if chunks:
                retriever = self._component(("retriever", r_mode, domain), f"bộ truy hồi '{r_mode}'",
                                            lambda: self.retriever_factory(r_mode, chunks),
                                            lambda: _mock_retriever(chunks), notices, mocks)
            reader = self._component(("reader", a_mode), f"bộ trả lời '{a_mode}'",
                                     lambda: self.reader_factory(a_mode), lambda: _mock_reader(a_mode), notices,
                                     mocks)
        except ComponentError as err:
            result.update(error=str(err), status="error")
            return Turn(result, done=True)

        turn = Turn(result, reader=reader, start=self.clock())
        try:
            candidates = []
            if retriever is not None:
                candidates = validate_retrieval_candidates(question, retriever.retrieve(question, k), k=k)
            result["contexts"] = [{**dict(self.corpus[cid]), "rank": i, "score": float(score), "cited": False}
                                  for i, (cid, score) in enumerate(candidates, start=1)]
        except Exception as err:
            self._fail(result, err)
            result["latency_sec"] = self.clock() - turn.start
            turn.done = True
        return turn

    def finish(self, turn: Turn) -> dict[str, Any]:
        """Bước 2: sinh câu trả lời từ các đoạn đã truy hồi, đánh dấu đoạn được trích, đo `latency_sec`."""
        result = turn.result
        if turn.done:
            return result
        contexts = [{f: v for f, v in c.items() if f not in ("rank", "score", "cited")} for c in result["contexts"]]
        try:
            out = validate_grounded_answer(turn.reader.answer(result["question"], contexts), contexts)
            cited = set(out["cited_ids"])
            for c in result["contexts"]:
                c["cited"] = c["id"] in cited
            result.update(answer=out["answer"], cited_ids=out["cited_ids"],
                          status="answer" if out["cited_ids"] else "refusal")
        except Exception as err:
            self._fail(result, err)
        result["latency_sec"] = self.clock() - turn.start
        turn.done = True
        return result

    @staticmethod
    def _fail(result: dict[str, Any], err: Exception) -> None:
        """Lỗi lúc chạy (hết VRAM, kết quả sai hợp đồng...) hiện trên giao diện thay vì làm dừng ứng dụng."""
        result.update(error=f"Lỗi khi trả lời: {type(err).__name__}: {err}", status="error", answer="", cited_ids=[])
        for c in result["contexts"]:
            c["cited"] = False


# ---------------------------------------------------------------- hiển thị
def _esc(value: Any) -> str:
    """Escape <, >, & để chuỗi từ kho/mô hình không thành thẻ HTML (dấu nháy giữ nguyên vì chỉ chèn vào nội dung)."""
    return html.escape(str(value), quote=False)


def _status(result: Mapping[str, Any]) -> str:
    if result.get("error"):
        return "error"
    return result.get("status") or ("answer" if result.get("cited_ids") else "refusal")


def format_chat_reply(result: Mapping[str, Any]) -> str:
    """Nội dung bong bóng trả lời: câu trả lời (hoặc từ chối / lỗi ngắn gọn) và thời gian phản hồi.

    Cảnh báo giả lập và chi tiết kỹ thuật nằm ở `format_tech_info`, không chen vào câu trả lời.
    """
    status = _status(result)
    if status in ("empty", "smalltalk"):
        return _esc(result.get("answer", ""))
    if status == "error":
        lines = [f"**Lỗi:** {_esc(result['error'])}"]
    else:
        lines = ["**Hệ thống từ chối trả lời** (tài liệu truy hồi không đủ căn cứ)."] if status == "refusal" else []
        lines.append(_esc(result.get("answer", "")))
    latency = float(result.get("latency_sec", 0.0))
    target = (f"vượt mục tiêu {LATENCY_TARGET_SEC:.0f} giây" if latency > LATENCY_TARGET_SEC
              else f"mục tiêu < {LATENCY_TARGET_SEC:.0f} giây")
    lines.append(f"<sub>Thời gian phản hồi: {latency:.2f} giây ({target})</sub>")
    return "\n\n".join(lines)


def format_tech_info(result: Mapping[str, Any]) -> str:
    """Thông tin kỹ thuật của lượt hỏi gần nhất: cấu hình đã dùng, thời gian, thành phần giả lập, lỗi chi tiết."""
    st = result.get("settings", {})
    lines = [
        f"- Miền: `{_esc(st.get('domain_filter', ''))}` · bộ truy hồi: `{_esc(st.get('retriever_mode', ''))}` · "
        f"chế độ trả lời: `{_esc(st.get('reader_mode', ''))}` · top_k = {_esc(st.get('top_k', ''))}",
        f"- Số đoạn truy hồi: {len(result.get('contexts') or [])} · được trích: "
        f"{len(result.get('cited_ids') or [])} · latency_sec = {float(result.get('latency_sec', 0.0)):.2f}",
    ]
    lines += [f"- {_esc(n)}" for n in result.get("notices", [])]
    if result.get("error"):
        lines.append(f"- Lỗi: {_esc(result['error'])}")
    return "\n".join(lines)


def format_mock_banner(mock_components: Sequence[str]) -> str:
    """Dòng báo dễ thấy ở đầu khung chat khi có thành phần giả lập; rỗng nếu mọi thành phần là thật."""
    if not mock_components:
        return ""
    text = (f"**Chế độ giả lập:** {_esc(', '.join(mock_components))} đang dùng bản giả lập trong `tests/mocks.py`.")
    if any(m.startswith("bộ trả lời") for m in mock_components):
        text += " Câu trả lời không phải của mô hình thật."
    return text + " Chi tiết ở mục *Thông tin kỹ thuật*."


def initial_mock_banner(backend: DemoBackend) -> str:
    """Dòng báo lúc mở trang, trước câu hỏi đầu tiên (mới biết kho tài liệu có phải giả lập không)."""
    return format_mock_banner(backend.mock_components)


# Màu lấy từ biến CSS của theme Gradio nên đọc được ở cả giao diện sáng và tối; thẻ được trích có viền trái xanh lá.
_CARD = ("background:var(--background-fill-secondary);color:var(--body-text-color);"
         "border:1px solid var(--border-color-primary);{accent}border-radius:8px;padding:10px 12px;margin:8px 0")
_CITED_ACCENT = "border-left:4px solid #10b981;"
_BADGE = ('<span style="background:#10b981;color:var(--button-primary-text-color, #0b2e22);border-radius:4px;'
          'padding:1px 6px;margin-left:6px;font-size:0.8em">Được trích dẫn</span>')


HEADER_TITLE = "Chatbot hỏi đáp tiếng Việt"
HEADER_SUBTITLE = ("Trả lời dựa trên tài liệu truy hồi, ghi số nguồn [n] ngay sau thông tin lấy từ tài liệu; "
                   "từ chối khi tài liệu không đủ căn cứ. Mỗi câu hỏi được trả lời độc lập.")
HEADER_BADGES = ("Truy hồi tài liệu", "Trích dẫn nguồn [n]", "Từ chối khi thiếu căn cứ", "Wiki · Luật · Giáo dục")
SOURCES_PLACEHOLDER = (
    '<p style="color:var(--body-text-color-subdued);line-height:1.6">Chưa có câu hỏi nào. Các đoạn tài liệu dùng '
    "để trả lời câu hỏi gần nhất sẽ hiện ở đây; đoạn được trích dẫn có viền trái xanh lá.</p>"
)
FOOTER_MD = ("Hệ thống hỏi đáp tiếng Việt kết hợp truy hồi tài liệu (RAG). Câu trả lời chỉ dựa trên các đoạn "
             "được truy hồi: hãy đối chiếu với tài liệu nguồn trước khi sử dụng.")


def format_header_html() -> str:
    """Khung tiêu đề: tên ứng dụng, mô tả ngắn và các nhãn tính năng (màu nền đặt trong `UI_CSS`)."""
    badges = "".join(f'<span class="badge">{_esc(b)}</span>' for b in HEADER_BADGES)
    return (f'<div class="hdr-title">{_esc(HEADER_TITLE)}</div>'
            f'<div class="hdr-sub">{_esc(HEADER_SUBTITLE)}</div>'
            f'<div class="badges">{badges}</div>')


def format_sources_html(result: Mapping[str, Any]) -> str:
    """Thẻ nguồn: [i], tiêu đề, id, miền, nguồn, điểm truy hồi và nguyên văn đoạn; nhấn mạnh đoạn được trích."""
    contexts = result.get("contexts") or []
    if not contexts:
        return '<p style="color:var(--body-text-color-subdued)">Không có đoạn tài liệu nào được truy hồi.</p>'
    n_cited = sum(1 for c in contexts if c.get("cited"))
    cards = [f'<div style="color:var(--body-text-color-subdued);font-size:0.9em;margin-bottom:4px">'
             f"{len(contexts)} đoạn truy hồi · {n_cited} được trích dẫn</div>"]
    for c in contexts:
        cited = bool(c.get("cited"))
        meta = " · ".join(_esc(x) for x in (
            f"id: {c.get('id', '')}", f"miền: {c.get('domain', '')}", f"nguồn: {c.get('source', '')}",
            f"điểm: {float(c.get('score', 0.0)):.4f}"))
        cards.append(
            f'<div style="{_CARD.format(accent=_CITED_ACCENT if cited else "")}">'
            f'<div><b>[{int(c.get("rank", 0))}] {_esc(c.get("title", ""))}</b>{_BADGE if cited else ""}</div>'
            f'<div style="font-size:0.85em;color:var(--body-text-color-subdued);margin:2px 0 6px">{meta}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.5">{_esc(c.get("text", ""))}</div>'
            f"</div>"
        )
    return "\n".join(cards)


# ---------------------------------------------------------------- dựng từ config
def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    corpus: dict[str, dict[str, Any]] = {}
    for record in load_jsonl(path):
        chunk = validate_corpus_chunk(record)
        if chunk["id"] in corpus:
            raise ValueError(f"Kho tài liệu có chunk_id trùng: {chunk['id']!r}")
        corpus[chunk["id"]] = chunk
    return corpus


def create_backend_from_config(
    config: Mapping[str, Any],
    retriever_factory: RetrieverFactory | None = None,
    reader_factory: ReaderFactory | None = None,
) -> DemoBackend:
    """Dựng `DemoBackend` từ `configs/demo.yaml`.

    Raises:
        FileNotFoundError: thiếu `corpus_path` và `use_mock_fallback` tắt.
    """
    use_mock = bool(config.get("use_mock_fallback", False))
    corpus_path = _resolve(config["corpus_path"])
    notices, mocks = [], []
    if corpus_path.is_file():
        corpus = load_corpus(corpus_path)
    elif use_mock:
        from tests.mocks import load_mock_corpus

        corpus = load_mock_corpus()
        mocks.append("kho tài liệu")
        notices.append(f"Không thấy kho {config['corpus_path']}: dùng kho giả lập tests/fixtures/mock_corpus.jsonl "
                       f"({len(corpus)} đoạn)")
    else:
        raise FileNotFoundError(f"Không thấy kho tài liệu {corpus_path} (bật use_mock_fallback để chạy thử)")

    return DemoBackend(
        corpus,
        retriever_factory=retriever_factory or make_retriever_factory(config),
        reader_factory=reader_factory or make_reader_factory(config),
        use_mock_fallback=use_mock,
        default_domain=config.get("domain_filter", "all"),
        default_retriever_mode=config.get("retriever_mode", "hybrid"),
        default_reader_mode=config.get("reader_mode", "generative"),
        default_top_k=int(config.get("top_k", 5)),
        top_k_max=int(config.get("top_k_max", 10)),
        empty_question_message=config.get("empty_question_message", DEFAULT_EMPTY_QUESTION_MESSAGE),
        startup_notices=notices,
        mock_components=mocks,
        small_talk=config.get("small_talk") or (),
        small_talk_particles=config.get("small_talk_particles") or (),
    )


# ---------------------------------------------------------------- giao diện
def chat_turn(
    backend: DemoBackend,
    message: str,
    history: Sequence[Mapping[str, Any]] | None,
    domain_filter: str,
    retriever_mode: str,
    reader_mode: str,
    top_k: int | float,
) -> tuple[list[dict[str, Any]], str, str, str, str]:
    """Một lượt chat: trả về (lịch sử mới, HTML nguồn, thông tin kỹ thuật, dòng báo giả lập, ô nhập sau khi gửi).

    Mỗi câu hỏi được truy hồi và trả lời độc lập; lịch sử chỉ để hiển thị, không đưa vào prompt.
    """
    history = [dict(m) for m in (history or [])]
    if not isinstance(message, str) or not message.strip():
        history.append({"role": "assistant", "content": _esc(backend.empty_question_message)})
        return history, SOURCES_PLACEHOLDER, "", initial_mock_banner(backend), ""
    result = backend.ask(message, domain_filter, retriever_mode, reader_mode, top_k)
    history += [{"role": "user", "content": message}, {"role": "assistant", "content": format_chat_reply(result)}]
    return (history, format_sources_html(result), format_tech_info(result),
            format_mock_banner(result["mock_components"]), "")


def make_theme() -> Any:
    import gradio as gr

    return gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")


# Khung tiêu đề có nền xanh lá chuyển màu cố định (chữ sáng, đọc được ở cả hai giao diện); các khung khác lấy màu
# theo biến CSS của theme Gradio để chế độ tối vẫn đọc được.
UI_CSS = """
.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }
#app-header { background: linear-gradient(135deg, #047857 0%, #0d9488 55%, #0e7490 100%);
              border-radius: 14px; padding: 20px 26px; box-shadow: 0 6px 20px rgba(4, 120, 87, 0.25); }
#app-header .hdr-title { color: #ecfdf5; font-size: 1.6rem; font-weight: 700; letter-spacing: 0.2px; }
#app-header .hdr-sub { color: rgba(236, 253, 245, 0.92); margin-top: 6px; font-size: 0.98rem; line-height: 1.55; }
#app-header .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
#app-header .badge { background: rgba(255, 255, 255, 0.16); color: #ecfdf5; border: 1px solid rgba(255, 255, 255, 0.3);
                     border-radius: 999px; padding: 3px 12px; font-size: 0.85rem; }
#sources-card { background: var(--background-fill-primary); border: 1px solid var(--border-color-primary);
                border-radius: 12px; padding: 12px 14px; }
#sources-panel { max-height: 68vh; overflow-y: auto; }
#chat-input textarea { font-size: 1rem; }
#mock-banner:not(:empty) { border-left: 4px solid #f59e0b; background: var(--background-fill-secondary);
                           padding: 6px 12px; border-radius: 6px; }
#app-footer { text-align: center; color: var(--body-text-color-subdued); font-size: 0.85rem; margin-top: 4px; }
"""


def _style_in_blocks(gr: Any) -> bool:
    """Gradio 5 nhận theme/css ở gr.Blocks, Gradio 6 chuyển sang launch()."""
    import inspect

    return "theme" in inspect.signature(gr.Blocks.__init__).parameters


def launch_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Tham số cho `ui.launch(...)`: cổng, share, và theme/CSS nếu bản Gradio nhận chúng ở launch()."""
    import gradio as gr

    kwargs: dict[str, Any] = {"server_name": "127.0.0.1", "server_port": int(config.get("server_port", 7860)),
                              "share": bool(config.get("share", False))}
    if not _style_in_blocks(gr):
        kwargs.update(theme=make_theme(), css=UI_CSS)
    return kwargs


def _chatbot(gr: Any, **kwargs: Any) -> Any:
    """`gr.Chatbot` dạng danh sách tin nhắn {"role", "content"}: Gradio 5 cần type="messages", Gradio 6 bỏ tham số này."""
    import inspect

    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        kwargs["type"] = "messages"
    return gr.Chatbot(**kwargs)


def build_ui(backend: DemoBackend, config: Mapping[str, Any]) -> Any:
    """Chatbot RAG: tùy chọn ở thanh bên, hội thoại + ô nhập ở giữa, thẻ nguồn bên phải,
    thông tin kỹ thuật (giả lập, cấu hình, lỗi) trong mục thu gọn."""
    import gradio as gr

    defaults = backend.defaults
    style = {"theme": make_theme(), "css": UI_CSS} if _style_in_blocks(gr) else {}
    with gr.Blocks(title="Chatbot hỏi đáp tiếng Việt có trích dẫn", **style) as ui:
        with gr.Sidebar(label="Tùy chọn", open=True):
            gr.Markdown("### Tùy chọn")
            domain = gr.Radio(list(DOMAINS), value=defaults["domain_filter"], label="Miền tài liệu")
            retriever = gr.Dropdown(list(RETRIEVER_MODES), value=defaults["retriever_mode"], label="Bộ truy hồi")
            reader = gr.Radio(list(READER_MODES), value=defaults["reader_mode"], label="Chế độ trả lời")
            top_k = gr.Slider(1, backend.top_k_max, value=defaults["top_k"], step=1, label="Số đoạn truy hồi (top_k)")
            clear = gr.Button("Xóa hội thoại", variant="secondary")

        gr.HTML(format_header_html(), elem_id="app-header")
        with gr.Row(equal_height=False):
            # min_width: màn hình hẹp thì khung nguồn tự xuống dưới khung chat thay vì bị ép quá hẹp
            with gr.Column(scale=3, min_width=480):
                banner = gr.Markdown(initial_mock_banner(backend), elem_id="mock-banner")
                chatbot = _chatbot(gr, label="Hội thoại", show_label=False, height=500,
                                   placeholder="Hãy đặt một câu hỏi tiếng Việt, ví dụ ở các câu hỏi mẫu bên dưới.")
                with gr.Row():
                    message = gr.Textbox(show_label=False, placeholder="Nhập câu hỏi rồi nhấn Enter để gửi",
                                         lines=1, scale=8, elem_id="chat-input", autofocus=True)
                    send = gr.Button("Gửi", variant="primary", scale=1, min_width=80)
                gr.Examples(examples=[[q] for q in EXAMPLE_QUESTIONS], inputs=[message], label="Câu hỏi mẫu")
                with gr.Accordion("Thông tin kỹ thuật", open=False):
                    tech = gr.Markdown(_esc("\n".join(f"- {n}" for n in backend.startup_notices))
                                       if backend.startup_notices else "Chưa có lượt hỏi nào.")
            with gr.Column(scale=2, min_width=340, elem_id="sources-card"):
                gr.Markdown("### Tài liệu nguồn")
                sources = gr.HTML(SOURCES_PLACEHOLDER, elem_id="sources-panel")
        gr.Markdown(FOOTER_MD, elem_id="app-footer")

        def on_send(msg, hist, d, r, m, k):
            return chat_turn(backend, msg, hist, d, r, m, k)

        inputs = [message, chatbot, domain, retriever, reader, top_k]
        outputs = [chatbot, sources, tech, banner, message]
        send.click(on_send, inputs=inputs, outputs=outputs)
        message.submit(on_send, inputs=inputs, outputs=outputs)
        clear.click(lambda: ([], SOURCES_PLACEHOLDER, "Chưa có lượt hỏi nào."), outputs=[chatbot, sources, tech])
    return ui
