"""Phần xử lý của Chatbot Demo hỏi đáp tiếng Việt có trích dẫn (T049), giao diện Chainlit ở `chainlit_app.py`.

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

Mô-đun này không phụ thuộc thư viện giao diện; phần hiển thị nằm ở `chainlit_view.py` (hàm thuần, kiểm thử được)
và `chainlit_app.py` (nối vào Chainlit).
"""

from __future__ import annotations

import threading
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
READER_MODES = ("generative", "zero_shot", "extractive")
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


class _AdapterModeReader:
    """Dùng chung một `RAGGenerator` trên GPU cho `generative` (bật LoRA) và `zero_shot` (tắt LoRA)."""

    def __init__(self, generator: Any, *, use_adapter: bool, lock: threading.Lock) -> None:
        self.generator = generator
        self.use_adapter = use_adapter
        self.lock = lock

    def answer(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        with self.lock:
            if not self.use_adapter and hasattr(self.generator.model, "disable_adapter"):
                with self.generator.model.disable_adapter():
                    return self.generator.answer(question, contexts)
            return self.generator.answer(question, contexts)


def make_reader_factory(config: Mapping[str, Any]) -> ReaderFactory:
    """Bộ trả lời thật: `RAGGenerator` (Qwen3-4B 4-bit, bật/tắt LoRA dùng chung VRAM) hoặc `ExtractiveReader`."""
    shared_gen: dict[str, Any] = {}
    gen_lock = threading.Lock()

    def _get_generator() -> Any:
        with gen_lock:
            if "gen" not in shared_gen:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("Qwen3-4B 4-bit cần GPU CUDA")
                from src.generation.generator import RAGGenerator

                gen_cfg = load_config(_resolve(config["generation_config"]))
                if config.get("adapter_dir"):
                    gen_cfg["lora"]["adapter_dir"] = str(config["adapter_dir"])
                shared_gen["gen"] = RAGGenerator(gen_cfg, use_lora_adapter=bool(config.get("use_lora_adapter", False)))
            return shared_gen["gen"]

    def factory(mode: str) -> Any:
        if mode in ("generative", "zero_shot"):
            return _AdapterModeReader(_get_generator(), use_adapter=(mode == "generative"), lock=gen_lock)
        from src.qa.reader import ExtractiveReader

        gen_cfg = load_config(_resolve(config["generation_config"]))
        checkpoint = config.get("extractive_checkpoint_dir") or gen_cfg["extractive"]["checkpoint_dir"]
        return ExtractiveReader.from_pretrained(_resolve(checkpoint), refusal_text=gen_cfg["prompt"]["refusal_text"])

    return factory


def _mock_retriever(chunks: list[dict[str, Any]]) -> Any:
    from tests.mocks import MockRetriever

    return MockRetriever({c["id"]: c for c in chunks})


def _mock_reader(mode: str) -> Any:
    from tests.mocks import MockExtractiveReader, MockGenerativeReader

    return MockGenerativeReader() if mode in ("generative", "zero_shot") else MockExtractiveReader()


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
    """Phần xử lý của demo, không phụ thuộc giao diện."""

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
        # Một khóa cho mỗi thành phần: Chainlit chạy mỗi lượt hỏi trên một luồng riêng, và lượt bị Stop vẫn nạp tiếp
        # ngầm. Không có khóa, lượt sau nạp thêm một bản song song; hai lần nạp transformers cùng lúc để lại trọng số
        # rỗng ("Cannot copy out of meta tensor"). Thành phần khác khóa vẫn nạp song song được.
        self._component_locks: dict[tuple, threading.Lock] = {}
        self._locks_guard = threading.Lock()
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
        with self._locks_guard:
            lock = self._component_locks.setdefault(key, threading.Lock())
        with lock:  # luồng đến sau chờ luồng đang nạp xong rồi dùng lại kết quả
            if key not in self._components:
                try:
                    self._components[key] = (build(), None, None)
                except Exception as err:  # thiếu mô-đun, thiếu GPU, lỗi tải mô hình...
                    reason = f"{type(err).__name__}: {err}"
                    if not self.use_mock_fallback:
                        raise ComponentError(f"Không nạp được {label}: {reason}") from err
                    self._components[key] = (mock(), f"{label}: dùng bản giả lập trong tests/mocks.py ({reason})",
                                             label)
            component, notice, mock_label = self._components[key]
        if notice:
            notices.append(notice)
        if mock_label:
            mocks.append(mock_label)
        return component

    def _settings(self, domain_filter: str | None, retriever_mode: str | None, reader_mode: str | None,
                  top_k: int | float | None) -> dict[str, Any]:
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


# ---------------------------------------------------------------- dựng từ config
def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    """Đọc `corpus.jsonl` thành dict `chunk_id -> đoạn`, kiểm tra hợp đồng `CorpusChunk` từng dòng."""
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
