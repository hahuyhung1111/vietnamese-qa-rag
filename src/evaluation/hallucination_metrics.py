"""Đánh giá RAG sinh câu trả lời và kiểm định ảo giác (T048).

Người sở hữu: Hà Huy Hưng

Đầu vào là danh sách bản ghi, mỗi bản ghi là một câu hỏi đã được một hệ thống trả lời:

    {"qid", "system": "zero_shot" | "qlora" | "extractive", "domain": "wiki" | "law" | "edu",
     "is_impossible", "question", "contexts": [CorpusChunk...], "answers": [...], "positive_ids": [...],
     "predicted_answer", "cited_ids": [...], "raw_output" (tùy chọn)}

Dòng kết quả của notebook 02 (`{mode}_val_k{k}.jsonl`) đổi sang dạng này bằng
`records_from_generation_rows`.

Các chỉ số (tính riêng từng hệ thống, cho toàn tập và từng miền):

- Câu có đáp án:
  - `answer_containment` (chỉ số chính): bỏ `[n]`, chuẩn hóa, đáp án chuẩn xuất hiện nguyên cụm
    (khớp trọn từ) trong câu trả lời. Câu từ chối tính 0.
  - `em_has_answer`, `f1_has_answer`: EM/F1 kiểu SQuAD sau khi bỏ `[n]`. Câu từ chối tính 0.
  - `false_abstention_rate`: tỉ lệ từ chối nhầm.
  - `citation_precision`: tỉ lệ đoạn được trích có trong `positive_ids`, chỉ tính trên câu có trích dẫn.
  - `citation_recall`: tỉ lệ `positive_ids` được trích, tính trên mọi câu có đáp án (từ chối tính 0).
  - Tách từ chối theo truy hồi (câu có `positive_ids`): `false_abstention_gold_hit` là tỉ lệ từ chối khi ngữ cảnh
    có ít nhất một đoạn được gán nhãn (từ chối nhầm của bộ trả lời), `abstention_gold_miss` là tỉ lệ từ chối khi
    ngữ cảnh không có đoạn nào được gán nhãn (bộ truy hồi bỏ sót, từ chối là hợp lý); `n_gold_hit`, `n_gold_miss`
    là mẫu số.
- Câu không có đáp án: `false_answer_rate` (trả lời bừa).
  - Câu có đáp án nhưng không có chuỗi đáp án chuẩn (Zalo Legal chỉ gán nhãn đoạn liên quan) không tính vào
    `answer_containment`, `em*`, `f1*` (không xác định, không phải 0), vẫn tính vào từ chối nhầm và trích dẫn.
    `n_has_answer_text` là số câu có chuỗi đáp án, tức mẫu số của ba chỉ số này.
- Toàn tập:
  - `em`, `f1` kiểu SQuAD 2.0 (trên câu không đáp án và câu có chuỗi đáp án): câu không có đáp án được 1 nếu
    từ chối, 0 nếu trả lời.
  - `invalid_citation_rate`: tỉ lệ câu có số `[n]` thô vượt số đoạn đưa vào (trước bước lọc).
  - `faithfulness`: chỉ có khi truyền bộ chấm; trung bình trên các câu trả lời (không tính câu từ chối).

Nhận diện từ chối: câu trả lời chứa cụm từ chối (sau chuẩn hóa NFC, chữ thường) và không còn trích dẫn
hợp lệ. Đây cũng là quy tắc của `citation_parser.postprocess_answer`.

Độ trung thực (`compute_nli_faithfulness`):

1. Tách câu trả lời thành câu, bỏ `[n]`. Bỏ câu rỗng và câu chỉ nói về nguồn
   ("Thông tin này xuất phát từ tài liệu [1].").
2. Câu nằm nguyên văn (khớp trọn từ sau chuẩn hóa) trong một đoạn được trích: điểm 1.0, không gọi mô hình.
3. Câu còn lại: điểm = max trên các đoạn được trích của P(entailment | tiền đề = "tiêu đề. đoạn",
   giả thuyết = câu). Bộ chấm mặc định là `NLIScorer` (mDeBERTa-v3 XNLI đa ngôn ngữ). Mọi hàm
   `scorer(premise, hypothesis) -> float` đều dùng được, nên có thể thay bằng LLM-as-judge.
4. Điểm câu trả lời = trung bình các câu. Không trích đoạn nào hoặc không còn câu nội dung: 0.0.
   Câu từ chối không đưa ra khẳng định nào nên có điểm 1.0 (đúng/sai của việc từ chối đã được đo riêng
   bằng `false_answer_rate` và `false_abstention_rate`).

Mẫu chấm tay (`HallucinationAuditSample`, data-model.md mục 2.6): 50 câu hỏi có cả hai hệ thống
`zero_shot` và `qlora`, chọn có seed theo tầng (25 wiki có đáp án, 15 wiki không đáp án, 10 law), nhân 2
hệ thống thành 100 mẫu. 15 câu (30 mẫu, đủ cặp) được đánh dấu hai người chấm. Thứ tự mẫu và các câu chấm
kép chỉ phụ thuộc tập `qid` đã chọn, nên nạp lại `data/splits/audit_qids.txt` sẽ cho đúng tệp chấm cũ.

EM/F1 dùng hàm của `src/evaluation/qa_metrics.py` (US2) nếu đã có, nếu chưa thì dùng bản nội bộ bên dưới
(`QA_METRICS_SOURCE` cho biết đang dùng bản nào).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Any

from src.generation.citation_parser import extract_citation_numbers, is_refusal, normalize_for_matching, strip_citations
from src.runtime import save_jsonl, validate_grounded_answer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "generation_qlora.yaml"

SYSTEMS = ("zero_shot", "qlora", "extractive")
AUDIT_SYSTEMS = ("zero_shot", "qlora")
DOMAINS = ("wiki", "law", "edu")
DEFAULT_STRATA = {"wiki_has_answer": 25, "wiki_no_answer": 15, "law": 10}
AUDIT_FIELDS = (
    "audit_id", "system", "double_annotated", "qid", "domain", "is_impossible", "question", "contexts",
    "predicted_answer", "raw_citations", "valid_cited_ids", "auto_is_abstained", "auto_faithfulness_score",
    "human_grounding_label", "human_notes",
)
# Dùng khi không đọc được config; giữ khớp với prompt.refusal_patterns trong configs/generation_qlora.yaml.
FALLBACK_REFUSAL_PATTERNS = (
    "không tìm thấy thông tin", "không có thông tin", "tài liệu không đề cập", "không đủ thông tin", "không có căn cứ",
)
EMPTY_QUESTION_PATTERN = "vui lòng nhập câu hỏi"

Scorer = Callable[[str, str], float]


# ---------------------------------------------------------------- chuẩn hóa, EM, F1
def _normalize_fallback(text: str) -> str:
    """NFC, chữ thường, thay dấu câu bằng khoảng trắng, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def _exact_match_fallback(prediction: str, ground_truths: list[str]) -> float:
    pred = _normalize_fallback(prediction)
    return float(any(g.strip() and pred == _normalize_fallback(g) for g in ground_truths))


def _f1_fallback(prediction: str, ground_truths: list[str]) -> float:
    pred = _normalize_fallback(prediction).split()
    best = 0.0
    for gold in ground_truths:
        ref = _normalize_fallback(gold).split()
        common = sum((Counter(pred) & Counter(ref)).values())
        if common:
            p, r = common / len(pred), common / len(ref)
            best = max(best, 2 * p * r / (p + r))
    return best


try:  # US2 sở hữu qa_metrics.py; khi chưa merge thì US3 vẫn chạy và kiểm thử độc lập.
    from src.evaluation.qa_metrics import compute_exact_match as _qa_exact_match
    from src.evaluation.qa_metrics import compute_f1 as _qa_f1
    from src.evaluation.qa_metrics import normalize_vietnamese_answer as _qa_normalize

    QA_METRICS_SOURCE = "src.evaluation.qa_metrics"
except ImportError:
    _qa_exact_match, _qa_f1, _qa_normalize = _exact_match_fallback, _f1_fallback, _normalize_fallback
    QA_METRICS_SOURCE = "fallback"


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    """EM sau khi bỏ ký hiệu `[n]`."""
    return float(_qa_exact_match(strip_citations(prediction), list(ground_truths)))


def compute_f1(prediction: str, ground_truths: list[str]) -> float:
    """F1 theo từ (lấy max trên các đáp án chuẩn) sau khi bỏ ký hiệu `[n]`."""
    return float(_qa_f1(strip_citations(prediction), list(ground_truths)))


def _tokens(text: str) -> list[str]:
    return _qa_normalize(text).split()


def _contains_tokens(haystack: list[str], needle: list[str]) -> bool:
    """True nếu `needle` là một dãy con liên tiếp của `haystack` (khớp trọn từ)."""
    n = len(needle)
    return n > 0 and any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def compute_answer_containment(prediction: str, ground_truths: list[str]) -> float:
    """1.0 nếu một đáp án chuẩn xuất hiện nguyên cụm, khớp trọn từ, trong câu trả lời đã bỏ `[n]`."""
    pred = _tokens(strip_citations(prediction))
    return float(any(_contains_tokens(pred, _tokens(g)) for g in ground_truths))


# ---------------------------------------------------------------- từ chối, trích dẫn
@lru_cache(maxsize=1)
def default_refusal_patterns() -> tuple[str, ...]:
    """Cụm từ chối trong config cộng thông điệp câu hỏi rỗng."""
    patterns: tuple[str, ...] = FALLBACK_REFUSAL_PATTERNS
    try:
        from src.runtime import load_config

        patterns = tuple(load_config(DEFAULT_CONFIG)["prompt"]["refusal_patterns"])
    except (FileNotFoundError, KeyError, TypeError):
        pass
    return (*patterns, EMPTY_QUESTION_PATTERN)


def detect_semantic_abstention(
    text: str,
    cited_ids: list[str] | None = None,
    patterns: Iterable[str] | None = None,
) -> bool:
    """True nếu câu trả lời chứa cụm từ chối và không có trích dẫn.

    `cited_ids=None` nghĩa là chưa hậu xử lý: khi đó xét ký hiệu `[n]` ngay trong văn bản.
    """
    has_citation = bool(cited_ids) if cited_ids is not None else bool(extract_citation_numbers(text))
    return not has_citation and is_refusal(text, patterns if patterns is not None else default_refusal_patterns())


def compute_citation_precision_recall(predicted_cited_ids: list[str], positive_ids: set[str]) -> tuple[float, float]:
    """(precision, recall) của tập đoạn được trích so với `positive_ids`.

    Không trích gì: precision 0.0 (khi có đoạn đúng) và recall 0.0. Không có đoạn đúng: recall 1.0,
    precision 1.0 nếu cũng không trích gì, 0.0 nếu có trích.
    """
    predicted, positives = set(predicted_cited_ids), set(positive_ids)
    if not positives:
        return (0.0 if predicted else 1.0), 1.0
    if not predicted:
        return 0.0, 0.0
    hits = len(predicted & positives)
    return hits / len(predicted), hits / len(positives)


# ---------------------------------------------------------------- độ trung thực
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_META_PREFIXES = ("thông tin này", "thông tin trên", "các thông tin", "nguồn")


def _is_meta_sentence(sentence: str) -> bool:
    """Câu chỉ nói nguồn gốc, ví dụ "Thông tin này xuất phát từ tài liệu [1]."."""
    norm = normalize_for_matching(sentence)
    return norm.startswith(_META_PREFIXES) and "tài liệu" in norm


def _content_sentences(answer_text: str) -> list[str]:
    sentences = []
    for part in _SENTENCE_SPLIT_RE.split(answer_text):
        if _is_meta_sentence(part):
            continue
        sentence = strip_citations(part)
        if _tokens(sentence):
            sentences.append(sentence)
    return sentences


def _premise(ctx: Mapping[str, Any]) -> str:
    title, text = str(ctx.get("title") or "").strip(), str(ctx.get("text") or "").strip()
    return f"{title}. {text}" if title else text


def compute_nli_faithfulness(answer_text: str, cited_contexts: list[dict], nli_scorer: Scorer) -> float:
    """Điểm trung thực trong [0, 1] của câu trả lời so với các đoạn được trích (xem docstring mô-đun)."""
    if not cited_contexts:
        return 0.0
    sentences = _content_sentences(answer_text)
    if not sentences:
        return 0.0
    context_tokens = [_tokens(_premise(c)) for c in cited_contexts]
    scores = []
    for sentence in sentences:
        sent_tokens = _tokens(sentence)
        if any(_contains_tokens(ct, sent_tokens) for ct in context_tokens):
            scores.append(1.0)
        else:
            best = max(float(nli_scorer(_premise(c), sentence)) for c in cited_contexts)
            scores.append(min(1.0, max(0.0, best)))
    return mean(scores)


class NLIScorer:
    """P(entailment) từ một mô hình NLI của Hugging Face, mặc định mDeBERTa-v3 XNLI đa ngôn ngữ.

    Nạp mô hình ở lần gọi đầu tiên. Tiền đề dài bị cắt (chỉ cắt tiền đề, giữ nguyên giả thuyết).
    """

    def __init__(
        self,
        model_name: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        self.model_name, self.device, self.max_length = model_name, device, max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._entail_idx: int | None = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device).eval()
        label2id = {str(k).lower(): int(v) for k, v in self._model.config.label2id.items()}
        matches = [v for k, v in label2id.items() if k.startswith("entail")]
        if len(matches) != 1:
            raise ValueError(f"Không xác định được nhãn entailment của {self.model_name}: {label2id}")
        self._entail_idx = matches[0]

    def __call__(self, premise: str, hypothesis: str) -> float:
        import torch

        if self._model is None:
            self._load()
        inputs = self._tokenizer(premise, hypothesis, truncation="only_first", max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self._model(**inputs).logits[0].float(), dim=-1)
        return float(probs[self._entail_idx])


# ---------------------------------------------------------------- chuẩn bị bản ghi
def records_from_generation_rows(
    rows: Iterable[Mapping[str, Any]],
    system: str,
    corpus: Mapping[str, Mapping[str, Any]],
    domain: str | None = None,
) -> list[dict[str, Any]]:
    """Đổi dòng kết quả notebook 02 (`context_ids`, `answer`, `gold_id`) sang bản ghi đánh giá.

    Raises:
        KeyError: nếu một `context_ids` không có trong `corpus`.
    """
    records = []
    for row in rows:
        contexts = [dict(corpus[cid]) for cid in row["context_ids"]]
        gold = row.get("gold_id")
        rec_domain = domain or row.get("domain") or (corpus.get(gold, {}).get("domain") if gold else None) or "wiki"
        records.append({
            "qid": row["qid"], "system": system, "domain": rec_domain, "is_impossible": bool(row["is_impossible"]),
            "question": row["question"], "contexts": contexts, "answers": list(row.get("answers", [])),
            "positive_ids": list(row.get("positive_ids") or ([gold] if gold else [])),
            "predicted_answer": row["answer"], "cited_ids": list(row["cited_ids"]),
            "raw_output": row.get("raw_output", row["answer"]),
        })
    return records


def _validate_record(rec: Mapping[str, Any]) -> None:
    qid = rec.get("qid")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError(f"qid phải là chuỗi không rỗng: {qid!r}")
    if rec.get("system") not in SYSTEMS:
        raise ValueError(f"{qid}: system phải thuộc {SYSTEMS}, nhận {rec.get('system')!r}")
    if rec.get("domain") not in DOMAINS:
        raise ValueError(f"{qid}: domain phải thuộc {DOMAINS}, nhận {rec.get('domain')!r}")
    if not isinstance(rec.get("is_impossible"), bool):
        raise ValueError(f"{qid}: is_impossible phải là bool")
    if not isinstance(rec.get("predicted_answer"), str):
        raise ValueError(f"{qid}: predicted_answer phải là str")
    contexts = rec.get("contexts")
    if not isinstance(contexts, list) or not all(isinstance(c, Mapping) and "id" in c for c in contexts):
        raise ValueError(f"{qid}: contexts phải là list các đoạn có 'id'")
    try:
        validate_grounded_answer({"answer": rec["predicted_answer"], "cited_ids": list(rec.get("cited_ids", []))},
                                 contexts)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{qid} ({rec['system']}): {err}") from err


def _score_record(rec: Mapping[str, Any], scorer: Scorer | None, patterns: Iterable[str] | None) -> dict[str, Any]:
    """Các đại lượng từng câu dùng chung cho bảng tổng hợp và tệp chấm tay."""
    answer, cited = rec["predicted_answer"], list(rec.get("cited_ids", []))
    contexts = rec["contexts"]
    abstained = detect_semantic_abstention(answer, cited, patterns)
    raw_citations = extract_citation_numbers(rec.get("raw_output") or answer)
    has_answer = not rec["is_impossible"]
    golds = list(rec.get("answers", []))
    positives = set(rec.get("positive_ids", []))

    out: dict[str, Any] = {
        "abstained": abstained,
        "raw_citations": raw_citations,
        "invalid_citation": any(not 1 <= n <= len(contexts) for n in raw_citations),
        "faithfulness": None,
    }
    if has_answer:
        if golds:  # Zalo Legal chỉ có nhãn đoạn liên quan, không có chuỗi đáp án: bỏ qua EM/F1/containment
            out["containment"] = 0.0 if abstained else compute_answer_containment(answer, golds)
            out["em"] = 0.0 if abstained else compute_exact_match(answer, golds)
            out["f1"] = 0.0 if abstained else compute_f1(answer, golds)
        if positives:
            out["precision"], out["recall"] = compute_citation_precision_recall(cited, positives)
            out["has_citation"] = bool(cited)
            out["gold_hit"] = bool(positives & {str(c["id"]) for c in contexts})
    else:
        out["em"] = out["f1"] = float(abstained)
    if scorer is not None:
        if abstained:
            out["faithfulness"] = 1.0
        else:
            by_id = {str(c["id"]): c for c in contexts}
            out["faithfulness"] = compute_nli_faithfulness(answer, [by_id[cid] for cid in cited], scorer)
    return out


def _summarize(pairs: list[tuple[Mapping[str, Any], dict[str, Any]]]) -> dict[str, float]:
    has = [s for r, s in pairs if not r["is_impossible"]]
    has_text = [s for s in has if "em" in s]  # câu có đáp án kèm chuỗi đáp án chuẩn
    no = [s for r, s in pairs if r["is_impossible"]]
    m: dict[str, float] = {"n": len(pairs), "n_has_answer": len(has), "n_has_answer_text": len(has_text),
                           "n_no_answer": len(no)}
    if has_text:
        m["answer_containment"] = mean(s["containment"] for s in has_text)
        m["em_has_answer"] = mean(s["em"] for s in has_text)
        m["f1_has_answer"] = mean(s["f1"] for s in has_text)
    if has:
        m["false_abstention_rate"] = mean(float(s["abstained"]) for s in has)
        cited = [s for s in has if "recall" in s]
        if cited:
            m["citation_recall"] = mean(s["recall"] for s in cited)
        with_citation = [s for s in cited if s["has_citation"]]
        if with_citation:
            m["citation_precision"] = mean(s["precision"] for s in with_citation)
        hit = [s for s in cited if s["gold_hit"]]
        miss = [s for s in cited if not s["gold_hit"]]
        if cited:
            m["n_gold_hit"], m["n_gold_miss"] = len(hit), len(miss)
        if hit:
            m["false_abstention_gold_hit"] = mean(float(s["abstained"]) for s in hit)
        if miss:
            m["abstention_gold_miss"] = mean(float(s["abstained"]) for s in miss)
    if no:
        m["false_answer_rate"] = mean(float(not s["abstained"]) for s in no)
    all_scores = [s for _, s in pairs]
    scored = [s for s in all_scores if "em" in s]
    if scored:
        m["em"] = mean(s["em"] for s in scored)
        m["f1"] = mean(s["f1"] for s in scored)
    m["invalid_citation_rate"] = mean(float(s["invalid_citation"]) for s in all_scores)
    faith = [s["faithfulness"] for s in all_scores if not s["abstained"] and s["faithfulness"] is not None]
    if faith:
        m["faithfulness"] = mean(faith)
    return m


# ---------------------------------------------------------------- chọn mẫu chấm tay
def _stratum(rec: Mapping[str, Any]) -> str | None:
    if rec["domain"] == "wiki":
        return "wiki_no_answer" if rec["is_impossible"] else "wiki_has_answer"
    return "law" if rec["domain"] == "law" else None


def _select_audit(
    pairs: list[tuple[Mapping[str, Any], dict[str, Any]]],
    audit_sample_size: int,
    double_annotated_size: int,
    seed: int,
    strata: Mapping[str, int],
    fixed_qids: Sequence[str] | None,
) -> list[dict[str, Any]]:
    n_questions = sum(strata.values())
    if audit_sample_size != len(AUDIT_SYSTEMS) * n_questions:
        raise ValueError(f"audit_sample_size phải bằng 2 x {n_questions} câu theo strata, nhận {audit_sample_size}")
    if double_annotated_size % 2 or not 0 <= double_annotated_size <= audit_sample_size:
        raise ValueError(f"double_annotated_size phải chẵn và trong [0, {audit_sample_size}]")

    by_key = {(r["qid"], r["system"]): (r, s) for r, s in pairs}
    paired = sorted({q for q, _ in by_key if all((q, sys) in by_key for sys in AUDIT_SYSTEMS)})

    if fixed_qids is not None:
        chosen = sorted(set(fixed_qids))
        missing = [q for q in chosen if q not in paired]
        if missing or len(chosen) != n_questions:
            raise ValueError(f"fixed_qids cần {n_questions} qid có đủ hai hệ thống; thiếu {len(missing)}: {missing[:3]}")
    else:
        rng = random.Random(seed)
        chosen = []
        for name, need in strata.items():
            pool = [q for q in paired if _stratum(by_key[(q, AUDIT_SYSTEMS[0])][0]) == name]
            if len(pool) < need:
                raise ValueError(f"Tầng {name} chỉ có {len(pool)} câu đủ hai hệ thống, cần {need}")
            chosen += rng.sample(pool, need)
        chosen.sort()

    # Thứ tự và câu chấm kép chỉ phụ thuộc tập qid: nạp lại audit_qids.txt cho đúng tệp cũ.
    order_rng = random.Random(int(hashlib.sha256("\n".join(chosen).encode("utf-8")).hexdigest()[:16], 16))
    double = set(order_rng.sample(chosen, double_annotated_size // 2))
    items = [(q, sys) for q in chosen for sys in AUDIT_SYSTEMS]
    order_rng.shuffle(items)

    samples = []
    for i, (qid, system) in enumerate(items, start=1):
        rec, score = by_key[(qid, system)]
        samples.append({
            "audit_id": f"audit_{i:03d}",
            "system": system,
            "double_annotated": qid in double,
            "qid": qid,
            "domain": rec["domain"],
            "is_impossible": rec["is_impossible"],
            "question": rec["question"],
            "contexts": [dict(c) for c in rec["contexts"]],
            "predicted_answer": rec["predicted_answer"],
            "raw_citations": score["raw_citations"],
            "valid_cited_ids": list(rec.get("cited_ids", [])),
            "auto_is_abstained": score["abstained"],
            "auto_faithfulness_score": score["faithfulness"],
            "human_grounding_label": None,
            "human_notes": "",
        })
    return samples


# ---------------------------------------------------------------- hàm chính
def evaluate_rag_and_hallucination(
    records: list[dict],
    nli_scorer: Scorer | None = None,
    audit_sample_size: int = 100,
    double_annotated_size: int = 30,
    seed: int = 42,
    strata: Mapping[str, int] | None = None,
    fixed_qids: Sequence[str] | None = None,
    patterns: Iterable[str] | None = None,
) -> tuple[dict[str, float], list[dict]]:
    """Tính chỉ số từng hệ thống và chọn mẫu chấm tay.

    Args:
        records: bản ghi đánh giá (xem docstring mô-đun), mỗi cặp (qid, system) xuất hiện một lần.
        nli_scorer: `scorer(premise, hypothesis) -> float`; None thì bỏ qua độ trung thực.
        audit_sample_size: số mẫu chấm tay (= 2 x tổng `strata`); 0 để không chọn.
        double_annotated_size: số mẫu hai người chấm (chẵn, gồm trọn cặp hai hệ thống).
        seed: hạt giống chọn câu theo tầng (không dùng khi có `fixed_qids`).
        strata: số câu mỗi tầng, mặc định 25 wiki có đáp án / 15 wiki không đáp án / 10 law.
        fixed_qids: tập qid đã chốt (đọc từ `data/splits/audit_qids.txt`).
        patterns: cụm từ chối; mặc định lấy từ config.

    Returns:
        (summary, audit). `summary` có khóa phẳng `"{system}/{overall|wiki|law|edu}/{chỉ số}"` để log W&B.
    """
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for rec in records:
        _validate_record(rec)
        key = (rec["qid"], rec["system"])
        if key in seen:
            raise ValueError(f"Trùng bản ghi qid={key[0]!r}, system={key[1]!r}")
        seen.add(key)
        pairs.append((rec, _score_record(rec, nli_scorer, patterns)))

    summary: dict[str, float] = {}
    for system in sorted({r["system"] for r, _ in pairs}):
        sys_pairs = [p for p in pairs if p[0]["system"] == system]
        scopes = {"overall": sys_pairs}
        scopes.update({d: [p for p in sys_pairs if p[0]["domain"] == d] for d in DOMAINS})
        for scope, scope_pairs in scopes.items():
            if scope_pairs:
                for name, value in _summarize(scope_pairs).items():
                    summary[f"{system}/{scope}/{name}"] = value

    audit: list[dict] = []
    if audit_sample_size:
        audit = _select_audit(pairs, audit_sample_size, double_annotated_size, seed,
                              dict(strata) if strata is not None else DEFAULT_STRATA, fixed_qids)
    return summary, audit


# ---------------------------------------------------------------- ghi / đọc tệp
def audit_qids(samples: Iterable[Mapping[str, Any]]) -> list[str]:
    """Danh sách qid (sắp xếp, không trùng) của tập chấm tay."""
    return sorted({s["qid"] for s in samples})


def write_audit_qids(path: str | Path, qids: Iterable[str]) -> None:
    """Ghi tập qid chấm tay (sắp xếp, bỏ trùng) để các lần chạy sau đọc lại đúng 100 mẫu đó."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("".join(f"{q}\n" for q in sorted(set(qids))), encoding="utf-8")


def read_audit_qids(path: str | Path) -> list[str] | None:
    """Đọc tập qid đã chốt; None nếu tệp chưa tồn tại."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    return sorted({line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()})


def _csv_contexts(contexts: Sequence[Mapping[str, Any]], max_chars: int = 400) -> str:
    lines = []
    for i, c in enumerate(contexts, start=1):
        text = str(c.get("text", ""))
        text = text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"
        lines.append(f"[{i}] {c.get('title', '')}: {text}")
    return "\n".join(lines)


def _csv_value(field: str, value: Any) -> Any:
    if value is None:
        return ""
    if field == "contexts":
        return _csv_contexts(value)
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float):
        return round(value, 4)
    return value


def write_audit_files(samples: Sequence[Mapping[str, Any]], jsonl_path: str | Path, csv_path: str | Path) -> None:
    """Ghi tập chấm tay ra JSONL (đầy đủ) và CSV UTF-8 có BOM (mở được bằng Excel, đoạn văn rút gọn)."""
    save_jsonl(jsonl_path, samples)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(AUDIT_FIELDS))
        writer.writeheader()
        for s in samples:
            writer.writerow({field: _csv_value(field, s.get(field)) for field in AUDIT_FIELDS})
