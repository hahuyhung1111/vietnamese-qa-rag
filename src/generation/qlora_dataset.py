"""Tạo dữ liệu huấn luyện QLoRA có ngữ cảnh truy hồi và mẫu từ chối (T045).

Người sở hữu: Hà Huy Hưng

Mỗi câu hỏi trong tập train sạch sinh ra tối đa một `ContextualTrainingRecord` thuộc một trong ba loại:

    answer     : đoạn vàng + đoạn nhiễu, câu trả lời mục tiêu = "<đáp án> [i]." với i là vị trí đoạn vàng
    drop_gold  : câu có đáp án nhưng rút đoạn vàng ra, chỉ còn đoạn nhiễu → câu từ chối chuẩn
    no_answer  : câu `is_impossible` của ViQuAD, đoạn bẫy (nếu có) + đoạn nhiễu → câu từ chối chuẩn

Tỉ lệ mặc định (đọc từ config): 70% answer, 10% drop_gold, 20% no_answer.

Các quy tắc chính:
1. Số đoạn k chọn đều trong [k_min, k_max] cho từng mẫu, rồi xáo vị trí các đoạn. Nếu đoạn vàng luôn
   ở [1], mô hình học lối tắt "luôn trích [1]" thay vì đọc nội dung.
2. Đoạn nhiễu không được chứa chuỗi đáp án (so khớp sau chuẩn hóa NFC, chữ thường). Nếu chứa thì nhãn
   sai: mẫu "answer" có hai đoạn đúng nhưng chỉ trích một, mẫu "drop_gold" bị dạy từ chối dù có đáp án.
   Mẫu từ chối còn loại mọi đoạn cùng bài viết với câu hỏi (trừ đoạn bẫy), vì đoạn khác của cùng bài
   có thể trả lời được câu hỏi bằng cách diễn đạt khác.
3. Giới hạn `max_seq_len` token tính trên toàn bộ chuỗi sau chat template (system + user + assistant).
   Vượt thì bỏ đoạn nhiễu xếp hạng thấp nhất, lặp lại tới khi vừa. Không bao giờ bỏ đoạn vàng hay cắt
   câu trả lời mục tiêu; nếu bỏ hết đoạn nhiễu vẫn không vừa thì bỏ cả mẫu và đếm vào thống kê.
4. Mỗi mẫu dùng một bộ sinh số ngẫu nhiên riêng tạo từ (seed, qid), nên kết quả của một câu hỏi không
   phụ thuộc thứ tự hay số lượng các câu khác.
5. Mỗi bản ghi được kiểm tra chéo bằng chính `postprocess_answer` dùng lúc suy luận: phân tích câu trả lời
   mục tiêu phải ra đúng `target_cited_ids`, mẫu lệch bị bỏ. Nhờ vậy dữ liệu train và bộ hậu xử lý không
   thể lệch quy ước.

Nguồn đoạn nhiễu là một tham số (`DistractorProvider`): `RetrieverDistractors` bọc bất kỳ retriever nào
theo `src/retrieval/base.py` (BM25 của US1), `RandomDistractors` lấy đoạn ngẫu nhiên khi chưa có retriever.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from src.generation.citation_parser import normalize_for_matching, postprocess_answer
from src.generation.prompts import PromptConfig, build_messages, render_prompt

KIND_ANSWER = "answer"
KIND_DROP_GOLD = "drop_gold"
KIND_NO_ANSWER = "no_answer"

TokenCounter = Callable[[list[dict[str, str]]], int]


# ---------------------------------------------------------------------------- cấu hình
@dataclass(frozen=True)
class QLoRADataConfig:
    """Tham số tạo dữ liệu, đọc từ khối `qlora_data` và `training.max_seq_len` của config."""

    refusal_natural_ratio: float
    refusal_drop_gold_ratio: float
    k_min: int
    k_max: int
    distractor_pool_k: int
    max_seq_len: int
    answer_template: str
    max_samples: int | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any], split: str = "train") -> QLoRADataConfig:
        """Đọc tham số từ config; `split` chọn giới hạn số mẫu `max_train_samples` hoặc `max_val_samples`."""
        data = config["qlora_data"]
        max_samples = data.get(f"max_{split}_samples")
        cfg = cls(
            refusal_natural_ratio=float(data["refusal_natural_ratio"]),
            refusal_drop_gold_ratio=float(data["refusal_drop_gold_ratio"]),
            k_min=int(data["k_min"]),
            k_max=int(data["k_max"]),
            distractor_pool_k=int(data.get("distractor_pool_k", 20)),
            max_seq_len=int(config["training"]["max_seq_len"]),
            answer_template=str(data["answer_template"]),
            max_samples=None if max_samples is None else int(max_samples),
        )
        if not 1 <= cfg.k_min <= cfg.k_max:
            raise ValueError(f"Cần 1 <= k_min <= k_max, nhận được {cfg.k_min}, {cfg.k_max}")
        if cfg.refusal_natural_ratio < 0 or cfg.refusal_drop_gold_ratio < 0:
            raise ValueError("Tỉ lệ mẫu từ chối không được âm")
        if cfg.refusal_natural_ratio + cfg.refusal_drop_gold_ratio >= 1:
            raise ValueError("Tổng tỉ lệ mẫu từ chối phải nhỏ hơn 1")
        return cfg


# ---------------------------------------------------------------------------- nguồn đoạn nhiễu
class DistractorProvider(Protocol):
    """Trả về danh sách `chunk_id` ứng viên làm đoạn nhiễu, xếp từ liên quan nhất."""

    def candidates(self, question: str, n: int) -> list[str]: ...


class RetrieverDistractors:
    """Lấy đoạn nhiễu "khó" từ một retriever (BM25 của US1): liên quan về từ khóa nhưng không chứa đáp án."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    def candidates(self, question: str, n: int) -> list[str]:
        return [chunk_id for chunk_id, _score in self.retriever.retrieve(question, k=n)]


class RandomDistractors:
    """Lấy đoạn nhiễu ngẫu nhiên trong kho, dùng khi chưa có retriever hoặc để làm ablation."""

    def __init__(self, chunk_ids: Iterable[str], seed: int) -> None:
        self.chunk_ids = sorted(chunk_ids)
        self.seed = seed

    def candidates(self, question: str, n: int) -> list[str]:
        rng = random.Random(f"{self.seed}|{question}")
        return rng.sample(self.chunk_ids, min(n, len(self.chunk_ids)))


def distractor_pool(samples: Iterable[Mapping[str, Any]], corpus: Mapping[str, Mapping[str, Any]],
                    domain: str = "wiki") -> list[str]:
    """Mã các đoạn được phép làm đoạn nhiễu cho một tập: chỉ đoạn thuộc các bài của chính tập đó.

    Lấy nhiễu từ cả kho thì đoạn của bài val (và bài test nếu kho có) lọt vào dữ liệu train.
    Bài của tập lấy từ `title` của câu hỏi, cộng bài của các đoạn trong `positive_ids`
    (EvaluationSample của US1 có thể không có `title`).
    """
    titles: set[str] = set()
    for s in samples:
        if s.get("title"):
            titles.add(s["title"])
        titles.update(corpus[pid]["title"] for pid in s.get("positive_ids", []) if pid in corpus)
    return sorted(cid for cid, c in corpus.items() if c.get("domain") == domain and c.get("title") in titles)


# ---------------------------------------------------------------------------- đếm token
def make_token_counter(tokenizer: Any, *, enable_thinking: bool = False) -> TokenCounter:
    """Đếm số token của cả cuộc hội thoại sau chat template, đúng như chuỗi sẽ đưa vào huấn luyện."""

    def count(messages: list[dict[str, str]]) -> int:
        text = render_prompt(tokenizer, messages, enable_thinking=enable_thinking, add_generation_prompt=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count


# ---------------------------------------------------------------------------- chia số lượng
def plan_counts(
    n_answerable: int,
    n_impossible: int,
    cfg: QLoRADataConfig,
) -> dict[str, int]:
    """Tính số mẫu mỗi loại sao cho đúng tỉ lệ và không vượt nguồn câu hỏi sẵn có.

    Mẫu answer và drop_gold cùng lấy từ câu có đáp án; mẫu no_answer lấy từ câu `is_impossible`.
    Tổng N là giá trị lớn nhất thỏa:
        (tỉ lệ answer + tỉ lệ drop_gold) * N <= số câu có đáp án
        tỉ lệ no_answer * N                  <= số câu không có đáp án
        N                                    <= max_samples (nếu có)
    """
    r_nat = cfg.refusal_natural_ratio
    r_from_answerable = 1.0 - r_nat  # answer + drop_gold
    limits = [n_answerable / r_from_answerable]
    if r_nat > 0:
        limits.append(n_impossible / r_nat)
    if cfg.max_samples is not None:
        limits.append(cfg.max_samples)
    total = math.floor(min(limits))

    n_no_answer = min(round(r_nat * total), n_impossible)
    n_drop_gold = round(cfg.refusal_drop_gold_ratio * total)
    n_answer = min(total - n_no_answer - n_drop_gold, n_answerable - n_drop_gold)
    return {KIND_ANSWER: n_answer, KIND_DROP_GOLD: n_drop_gold, KIND_NO_ANSWER: n_no_answer}


# ---------------------------------------------------------------------------- dựng một mẫu
def contains_any_answer(text: str, answers: Sequence[str]) -> bool:
    """True nếu đoạn văn chứa ít nhất một đáp án (so khớp sau chuẩn hóa NFC, chữ thường, khoảng trắng)."""
    normalized = normalize_for_matching(text)
    return any(a.strip() and normalize_for_matching(a) in normalized for a in answers)


def select_distractors(
    candidate_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
    *,
    exclude_ids: set[str],
    banned_titles: set[str],
    answers: Sequence[str],
    n: int,
) -> list[dict[str, Any]]:
    """Lọc ứng viên theo thứ tự xếp hạng, giữ tối đa `n` đoạn hợp lệ làm đoạn nhiễu."""
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk_id in candidate_ids:
        if len(chosen) >= n:
            break
        if chunk_id in exclude_ids or chunk_id in seen or chunk_id not in corpus:
            continue
        chunk = corpus[chunk_id]
        if chunk.get("title") in banned_titles or contains_any_answer(chunk["text"], answers):
            continue
        seen.add(chunk_id)
        chosen.append(dict(chunk))
    return chosen


def _find_gold(sample: Mapping[str, Any], corpus: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """Đoạn vàng = đoạn đầu tiên trong `positive_ids` thực sự chứa đáp án."""
    for pid in sample.get("positive_ids", []):
        chunk = corpus.get(pid)
        if chunk is not None and contains_any_answer(chunk["text"], sample["answers"]):
            return dict(chunk)
    return None


def build_record(
    sample: Mapping[str, Any],
    kind: str,
    corpus: Mapping[str, Mapping[str, Any]],
    provider: DistractorProvider,
    prompt: PromptConfig,
    cfg: QLoRADataConfig,
    count_tokens: TokenCounter,
    seed: int,
) -> tuple[dict[str, Any] | None, str]:
    """Dựng một `ContextualTrainingRecord`. Trả về (bản ghi hoặc None, lý do/trạng thái để thống kê)."""
    rng = random.Random(f"{seed}|{sample['qid']}")
    k = rng.randint(cfg.k_min, cfg.k_max)
    answers = list(sample.get("answers", []))
    positive_ids = set(sample.get("positive_ids", []))

    gold: dict[str, Any] | None = None
    fixed: list[dict[str, Any]] = []  # đoạn bắt buộc giữ: đoạn vàng hoặc đoạn bẫy
    banned_titles: set[str] = set()

    if kind == KIND_ANSWER:
        gold = _find_gold(sample, corpus)
        if gold is None:
            return None, "skip_gold_not_found"
        fixed = [gold]
    elif kind == KIND_DROP_GOLD:
        gold_chunk = _find_gold(sample, corpus)
        if gold_chunk is None:
            return None, "skip_gold_not_found"
        banned_titles = {gold_chunk["title"]}
    elif kind == KIND_NO_ANSWER:
        traps = [dict(corpus[pid]) for pid in sample.get("positive_ids", []) if pid in corpus][:1]
        fixed = traps
        banned_titles = {c["title"] for c in traps}
    else:
        raise ValueError(f"Loại mẫu không hợp lệ: {kind!r}")

    n_distractors = max(k - len(fixed), 0)
    candidates = provider.candidates(sample["question"], cfg.distractor_pool_k)
    distractors = select_distractors(
        candidates,
        corpus,
        exclude_ids=positive_ids,
        banned_titles=banned_titles,
        answers=answers,
        n=n_distractors,
    )
    if not fixed and not distractors:
        return None, "skip_no_context"

    # Xáo vị trí. `distractors` vẫn giữ thứ tự xếp hạng để biết đoạn nào bỏ trước khi quá dài.
    contexts = fixed + distractors
    rng.shuffle(contexts)

    while True:
        record = _assemble(sample, kind, contexts, gold, prompt, cfg)
        messages = build_messages(record["question"], contexts, prompt, target_response=record["target_response"])
        if count_tokens(messages) <= cfg.max_seq_len:
            break
        # Mẫu từ chối không có đoạn cố định: bỏ tới đoạn cuối cùng thì mẫu không còn ngữ cảnh, cũng bỏ mẫu.
        if not distractors or (not fixed and len(distractors) == 1):
            return None, "skip_too_long"
        dropped = distractors.pop()  # đoạn nhiễu xếp hạng thấp nhất
        contexts = [c for c in contexts if c["id"] != dropped["id"]]

    if not is_consistent(record, prompt):
        return None, "skip_inconsistent"
    status = "ok" if len(distractors) == n_distractors else "ok_fewer_distractors"
    return record, status


def _assemble(
    sample: Mapping[str, Any],
    kind: str,
    contexts: list[dict[str, Any]],
    gold: dict[str, Any] | None,
    prompt: PromptConfig,
    cfg: QLoRADataConfig,
) -> dict[str, Any]:
    if kind == KIND_ANSWER:
        assert gold is not None
        idx = next(i for i, c in enumerate(contexts, start=1) if c["id"] == gold["id"])
        target = cfg.answer_template.format(answer=sample["answers"][0].strip(), idx=idx)
        cited = [gold["id"]]
    else:
        target, cited = prompt.refusal_text, []
    return {
        "sample_id": f"{sample['qid']}:{kind}",
        "qid": sample["qid"],
        "question": sample["question"],
        "contexts": list(contexts),
        "target_response": target,
        "target_cited_ids": cited,
        "is_refusal": kind != KIND_ANSWER,
    }


def is_consistent(record: Mapping[str, Any], prompt: PromptConfig) -> bool:
    """Câu trả lời mục tiêu phải được chính bộ hậu xử lý lúc suy luận hiểu đúng như nhãn.

    Ví dụ sai: đáp án ViQuAD tự chứa "[3]" thì parser đọc thêm một trích dẫn không có trong nhãn.
    """
    parsed = postprocess_answer(
        record["target_response"], record["contexts"], prompt.refusal_patterns, prompt.refusal_text
    )
    if parsed["cited_ids"] != record["target_cited_ids"]:
        return False
    # Mẫu từ chối phải được nhận ra là từ chối; mẫu có đáp án thì không.
    return (not parsed["cited_ids"]) == bool(record["is_refusal"])


# ---------------------------------------------------------------------------- cả tập
def build_qlora_records(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    provider: DistractorProvider,
    prompt: PromptConfig,
    cfg: QLoRADataConfig,
    count_tokens: TokenCounter,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dựng toàn bộ tập dữ liệu QLoRA từ các `EvaluationSample` của tập train sạch.

    Args:
        samples: bản ghi có `qid`, `question`, `answers`, `positive_ids`, `is_impossible`.
        corpus: ánh xạ `chunk_id -> CorpusChunk`.
        provider: nguồn đoạn nhiễu.
        prompt: cấu hình prompt (dùng chung với lúc suy luận).
        cfg: tham số tạo dữ liệu.
        count_tokens: hàm đếm token của cả cuộc hội thoại (xem `make_token_counter`).
        seed: hạt giống, lấy từ `experiment.seed`.

    Returns:
        (danh sách bản ghi đã xáo thứ tự, thống kê để ghi vào báo cáo).
    """
    ordered = sorted(samples, key=lambda s: s["qid"])
    answerable = [s for s in ordered if not s["is_impossible"]]
    impossible = [s for s in ordered if s["is_impossible"]]
    rng = random.Random(seed)
    rng.shuffle(answerable)
    rng.shuffle(impossible)

    targets = plan_counts(len(answerable), len(impossible), cfg)
    status_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    # drop_gold và answer dùng chung một dòng câu hỏi có đáp án, mỗi câu dùng tối đa một lần.
    answerable_stream = iter(answerable)
    for kind, stream in (
        (KIND_DROP_GOLD, answerable_stream),
        (KIND_ANSWER, answerable_stream),
        (KIND_NO_ANSWER, iter(impossible)),
    ):
        records.extend(_fill(kind, targets[kind], stream, corpus, provider, prompt, cfg, count_tokens, seed, status_counts))

    rng.shuffle(records)
    return records, _summarize(records, targets, status_counts, cfg, seed)


def _fill(
    kind: str,
    target: int,
    stream: Iterator[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    provider: DistractorProvider,
    prompt: PromptConfig,
    cfg: QLoRADataConfig,
    count_tokens: TokenCounter,
    seed: int,
    status_counts: Counter[str],
) -> list[dict[str, Any]]:
    """Lấy câu hỏi từ `stream` cho tới khi đủ `target` mẫu loại `kind`; mẫu bị bỏ thì lấy câu kế tiếp."""
    out: list[dict[str, Any]] = []
    while len(out) < target:  # kiểm tra trước khi lấy câu kế tiếp để không làm mất câu của loại sau
        sample = next(stream, None)
        if sample is None:
            break
        record, status = build_record(sample, kind, corpus, provider, prompt, cfg, count_tokens, seed)
        status_counts[f"{kind}:{status}"] += 1
        if record is not None:
            out.append(record)
    if len(out) < target:
        status_counts[f"{kind}:shortfall"] += target - len(out)
    return out


def _summarize(
    records: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
    status_counts: Counter[str],
    cfg: QLoRADataConfig,
    seed: int,
) -> dict[str, Any]:
    kinds = Counter(r["sample_id"].rsplit(":", 1)[1] for r in records)
    k_hist = Counter(len(r["contexts"]) for r in records)
    # Vị trí đoạn vàng gộp chung lệch về [1] là bình thường vì mẫu k = 1 luôn có vàng ở [1]; với mỗi k cố định
    # thì vị trí phải gần đều, xem `gold_position_by_k`.
    gold_by_k: dict[int, Counter[int]] = {}
    for r in records:
        if r["target_cited_ids"]:
            pos = next(i for i, c in enumerate(r["contexts"], start=1) if c["id"] == r["target_cited_ids"][0])
            gold_by_k.setdefault(len(r["contexts"]), Counter())[pos] += 1
    gold_pos = sum(gold_by_k.values(), Counter())
    total = len(records)
    return {
        "seed": seed,
        "total": total,
        "targets": dict(targets),
        "by_kind": dict(kinds),
        "refusal_ratio": (sum(1 for r in records if r["is_refusal"]) / total) if total else 0.0,
        "num_contexts_histogram": dict(sorted(k_hist.items())),
        "gold_position_histogram": dict(sorted(gold_pos.items())),
        "gold_position_by_k": {k: dict(sorted(c.items())) for k, c in sorted(gold_by_k.items())},
        "status": dict(sorted(status_counts.items())),
        "config": {
            "k_min": cfg.k_min,
            "k_max": cfg.k_max,
            "max_seq_len": cfg.max_seq_len,
            "refusal_natural_ratio": cfg.refusal_natural_ratio,
            "refusal_drop_gold_ratio": cfg.refusal_drop_gold_ratio,
        },
    }


# ---------------------------------------------------------------------------- dữ liệu ViQuAD thô
def viquad_rows_to_samples(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: str = "taidng/UIT-ViQuAD2.0",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Chuyển các dòng ViQuAD thô (`data/raw/viquad/*.jsonl`) thành (samples, corpus).

    Dùng khi kho `corpus.jsonl` của US1 chưa có. Mỗi đoạn `context` khác nhau thành một `CorpusChunk`
    với id `wiki_viquad<số bài>_<số đoạn>`; câu `is_impossible` giữ đoạn gốc làm đoạn bẫy trong
    `positive_ids`. Khi có kho thật thì thay bằng `EvaluationSample` và `corpus.jsonl` của US1.
    """
    title_index: dict[str, int] = {}
    chunk_by_key: dict[tuple[str, str], str] = {}
    paragraphs_per_title: Counter[str] = Counter()
    corpus: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []

    for row in rows:
        title, context = row["title"], row["context"]
        key = (title, context)
        if key not in chunk_by_key:
            doc = title_index.setdefault(title, len(title_index))
            chunk_id = f"wiki_viquad{doc:04d}_{paragraphs_per_title[title]}"
            paragraphs_per_title[title] += 1
            chunk_by_key[key] = chunk_id
            corpus[chunk_id] = {"id": chunk_id, "title": title, "text": context, "domain": "wiki", "source": source}
        answers = list(row["answers"]["text"]) if not row["is_impossible"] else []
        samples.append({
            "qid": str(row["id"]),
            "question": row["question"],
            "answers": answers,
            "positive_ids": [chunk_by_key[key]],
            "is_impossible": bool(row["is_impossible"]),
            "domain": "wiki",
            "title": title,
        })
    return samples, corpus


def make_temporary_val_titles(titles: Iterable[str], ratio: float, seed: int) -> set[str]:
    """Chọn tạm `ratio` số bài làm val khi chưa có `data/splits/wiki_val_titles.txt` (T017 của US1).

    Sắp xếp trước khi xáo để cùng seed luôn ra cùng danh sách. Chỉ dùng tạm: danh sách chính thức phải
    lấy từ T017 để tập val của QLoRA trùng với tập val của US2.
    """
    ordered = sorted(set(titles))
    random.Random(seed).shuffle(ordered)
    return set(ordered[: max(1, int(len(ordered) * ratio))])


def split_by_titles(
    samples: Sequence[Mapping[str, Any]],
    val_titles: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách (train, val) theo bài viết, đọc danh sách bài val cố định (`data/splits/wiki_val_titles.txt`)."""
    train = [dict(s) for s in samples if s["title"] not in val_titles]
    val = [dict(s) for s in samples if s["title"] in val_titles]
    assert not {s["title"] for s in train} & {s["title"] for s in val}, "Rò rỉ bài viết giữa train và val"
    return train, val
