"""Kiểm thử mô-đun đánh giá RAG và kiểm định ảo giác (T048).

Người sở hữu: Hà Huy Hưng

Không cần GPU hay torch: bộ chấm NLI được thay bằng hàm giả có cùng giao diện
`scorer(premise, hypothesis) -> float`.
"""

from __future__ import annotations

import csv
import json
import unicodedata

import pytest

from src.evaluation import hallucination_metrics as hm

REFUSAL = "Không tìm thấy thông tin trong tài liệu."
AUDIT_FIELDS = [
    "audit_id", "system", "double_annotated", "qid", "domain", "is_impossible", "question", "contexts",
    "predicted_answer", "raw_citations", "valid_cited_ids", "auto_is_abstained", "auto_faithfulness_score",
    "human_grounding_label", "human_notes",
]


def _ctx(i: int, text: str | None = None, domain: str = "wiki") -> dict:
    return {"id": f"c{i}", "title": f"Bài {i}", "text": text or f"Nội dung {i}.", "domain": domain, "source": "test"}


# ---------------------------------------------------------------- nhận diện từ chối
class TestDetectSemanticAbstention:
    def test_refusal_without_citation(self):
        assert hm.detect_semantic_abstention(REFUSAL, []) is True

    def test_refusal_text_but_valid_citation_is_an_answer(self):
        assert hm.detect_semantic_abstention("Không tìm thấy thông tin về học phí, nhưng tối đa 24 tín chỉ [1].", ["c1"]) is False

    def test_normal_answer(self):
        assert hm.detect_semantic_abstention("Hà Nội [1].", ["c1"]) is False

    def test_empty_question_message_counts_as_abstention(self):
        assert hm.detect_semantic_abstention("Vui lòng nhập câu hỏi tiếng Việt hợp lệ.", []) is True

    def test_nfd_and_case_insensitive(self):
        assert hm.detect_semantic_abstention(unicodedata.normalize("NFD", REFUSAL.upper()), []) is True

    def test_without_cited_ids_uses_citations_in_text(self):
        assert hm.detect_semantic_abstention(REFUSAL) is True
        assert hm.detect_semantic_abstention("Không có thông tin về A, còn B là 3 [2].") is False

    def test_custom_patterns(self):
        assert hm.detect_semantic_abstention("Tôi chịu.", [], patterns=["tôi chịu"]) is True
        assert hm.detect_semantic_abstention(REFUSAL, [], patterns=["tôi chịu"]) is False


# ---------------------------------------------------------------- trích dẫn
@pytest.mark.parametrize(
    ("predicted", "positives", "expected"),
    [
        (["c1", "c2"], {"c1"}, (0.5, 1.0)),
        (["c1"], {"c1", "c3"}, (1.0, 0.5)),
        (["c2"], {"c1"}, (0.0, 0.0)),
        ([], {"c1"}, (0.0, 0.0)),
        ([], set(), (1.0, 1.0)),
        (["c1"], set(), (0.0, 1.0)),
    ],
)
def test_citation_precision_recall(predicted, positives, expected):
    assert hm.compute_citation_precision_recall(predicted, positives) == pytest.approx(expected)


# ---------------------------------------------------------------- chứa đáp án, EM, F1
class TestAnswerContainment:
    def test_strips_citations_and_case(self):
        assert hm.compute_answer_containment("Thủ đô là HÀ NỘI [1].", ["hà nội"]) == 1.0

    def test_nfd_gold(self):
        assert hm.compute_answer_containment("Năm Ất Dậu [2].", [unicodedata.normalize("NFD", "Ất Dậu")]) == 1.0

    def test_punctuation_does_not_block_match(self):
        assert hm.compute_answer_containment("Hà Nội, Việt Nam [1].", ["Hà Nội"]) == 1.0
        assert hm.compute_answer_containment("Đó là (Hà Nội) [1]", ["Hà Nội."]) == 1.0

    def test_word_boundary(self):
        assert hm.compute_answer_containment("Năm 19451 [1].", ["1945"]) == 0.0
        assert hm.compute_answer_containment("Có 13 tỉnh [1].", ["3"]) == 0.0

    def test_any_gold_and_empty_gold_ignored(self):
        assert hm.compute_answer_containment("Đáp án B [1].", ["", "A", "b"]) == 1.0
        assert hm.compute_answer_containment("Gì cũng được.", ["", "  "]) == 0.0


def test_exact_match_and_f1():
    assert hm.compute_exact_match("Hà Nội [1].", ["hà nội"]) == 1.0
    assert hm.compute_exact_match("Thủ đô là Hà Nội [1].", ["Hà Nội"]) == 0.0
    # pred: thủ đô là hà nội (5 âm tiết), gold: hà nội (2) -> P = 2/5, R = 1, F1 = 4/7
    assert hm.compute_f1("Thủ đô là Hà Nội [1].", ["Hà Nội", "Sài Gòn"]) == pytest.approx(4 / 7)
    assert hm.compute_f1("", ["Hà Nội"]) == 0.0


def test_qa_metric_source_is_reported():
    assert hm.QA_METRICS_SOURCE in {"src.evaluation.qa_metrics", "fallback"}


# ---------------------------------------------------------------- độ trung thực (NLI)
class FakeScorer:
    """Trả điểm cố định theo (đoạn, câu) và ghi lại các lần gọi."""

    def __init__(self, table: dict[tuple[str, str], float], default: float = 0.0) -> None:
        self.table, self.default, self.calls = table, default, []

    def __call__(self, premise: str, hypothesis: str) -> float:
        self.calls.append((premise, hypothesis))
        for (p_key, h_key), score in self.table.items():
            if p_key in premise and h_key in hypothesis:
                return score
        return self.default


class TestNliFaithfulness:
    def test_verbatim_sentence_scores_one_without_calling_model(self):
        ctx = [_ctx(1, "Thủ đô của Việt Nam là Hà Nội.")]
        scorer = FakeScorer({})
        assert hm.compute_nli_faithfulness("Thủ đô của Việt Nam là Hà Nội [1].", ctx, scorer) == 1.0
        assert scorer.calls == []

    def test_mean_over_sentences_and_max_over_contexts(self):
        ctx = [_ctx(1, "Hà Nội là thủ đô."), _ctx(2, "Sông Hồng chảy qua Hà Nội.")]
        scorer = FakeScorer({("Hà Nội là thủ đô", "Sông Hồng dài"): 0.1, ("Sông Hồng chảy", "Sông Hồng dài"): 0.4})
        # câu 1 nằm nguyên trong đoạn 1 -> 1.0; câu 2 -> max(0.1, 0.4) = 0.4; trung bình 0.7
        score = hm.compute_nli_faithfulness("Hà Nội là thủ đô [1]. Sông Hồng dài 1149 km [2].", ctx, scorer)
        assert score == pytest.approx(0.7)

    def test_premise_includes_title(self):
        scorer = FakeScorer({}, default=0.3)
        hm.compute_nli_faithfulness("Một câu khác hẳn [1].", [_ctx(1, "Đoạn văn.")], scorer)
        assert scorer.calls and "Bài 1" in scorer.calls[0][0]

    def test_citation_meta_sentence_is_ignored(self):
        ctx = [_ctx(1, "Tạp chí Hiệp hội Khảo cổ học Anh Quốc đã viết về đồng hồ cát.")]
        scorer = FakeScorer({}, default=0.0)
        answer = "Tạp chí Hiệp hội Khảo cổ học Anh Quốc đã viết về đồng hồ cát. Thông tin này xuất phát từ tài liệu [1]."
        assert hm.compute_nli_faithfulness(answer, ctx, scorer) == 1.0

    def test_no_context_or_no_content(self):
        assert hm.compute_nli_faithfulness("Hà Nội [1].", [], FakeScorer({}, 1.0)) == 0.0
        assert hm.compute_nli_faithfulness("[1].", [_ctx(1)], FakeScorer({}, 1.0)) == 0.0

    def test_score_is_clipped_to_unit_interval(self):
        assert hm.compute_nli_faithfulness("Câu lạ [1].", [_ctx(1)], FakeScorer({}, 1.7)) == 1.0


# ---------------------------------------------------------------- tổng hợp chỉ số
def _rec(qid, system, *, impossible=False, answer="Nội dung 1 [1].", cited=("c1",), domain="wiki", positives=("c1",)):
    return {
        "qid": qid, "system": system, "domain": domain, "is_impossible": impossible, "question": "Q?",
        "contexts": [_ctx(1, domain=domain), _ctx(2, domain=domain)],
        "answers": [] if impossible else ["Nội dung 1"],
        "positive_ids": list(positives), "predicted_answer": answer, "cited_ids": list(cited),
    }


def _small_records():
    recs = []
    for system in ("zero_shot", "qlora"):
        recs += [
            _rec("h1", system),                                                     # đúng, trích đúng
            _rec("h2", system, answer=REFUSAL, cited=()),                           # từ chối nhầm
            _rec("n1", system, impossible=True, answer=REFUSAL, cited=()),          # từ chối đúng
            _rec("n2", system, impossible=True, answer="Bịa ra [2].", cited=("c2",)),  # trả lời bừa
            _rec("l1", system, domain="law", answer="Nội dung 1 [1] [2].", cited=("c1", "c2")),
        ]
    return recs


def test_summary_metrics_per_system_and_domain():
    summary, _ = hm.evaluate_rag_and_hallucination(_small_records(), audit_sample_size=0)
    s = {k.split("/", 1)[1]: v for k, v in summary.items() if k.startswith("zero_shot/")}
    assert s["overall/n"] == 5 and s["overall/n_has_answer"] == 3 and s["overall/n_no_answer"] == 2
    assert s["overall/answer_containment"] == pytest.approx(2 / 3)
    assert s["overall/false_abstention_rate"] == pytest.approx(1 / 3)
    assert s["overall/false_answer_rate"] == pytest.approx(0.5)
    # precision chỉ tính trên câu có trích dẫn (h1: 1.0, l1: 0.5); recall trên mọi câu có đáp án (1, 0, 1)
    assert s["overall/citation_precision"] == pytest.approx(0.75)
    assert s["overall/citation_recall"] == pytest.approx(2 / 3)
    assert s["law/citation_precision"] == pytest.approx(0.5)
    assert s["wiki/n"] == 4 and s["law/n"] == 1
    # EM/F1 kiểu SQuAD 2.0: câu không đáp án đúng khi từ chối
    # h1 và l1 khớp nguyên văn "Nội dung 1"; h2 từ chối nhầm; n1 từ chối đúng; n2 trả lời bừa
    assert s["overall/em_has_answer"] == pytest.approx(2 / 3)
    assert s["overall/em"] == pytest.approx(3 / 5)
    assert "overall/faithfulness" not in s          # không có bộ chấm NLI
    assert "edu/n" not in s
    assert all(isinstance(v, (int, float)) for v in summary.values())


def test_records_without_gold_answer_text_are_not_scored_for_em_f1():
    # Zalo Legal chỉ gán nhãn đoạn liên quan, không có chuỗi đáp án: EM/F1/containment không xác định, không phải 0
    recs = _small_records()
    for r in recs:
        if r["domain"] == "law":
            r["answers"] = []
    summary, _ = hm.evaluate_rag_and_hallucination(recs, audit_sample_size=0)
    s = {k.split("/", 1)[1]: v for k, v in summary.items() if k.startswith("zero_shot/")}
    for key in ("answer_containment", "em_has_answer", "f1_has_answer", "em", "f1"):
        assert f"law/{key}" not in s
    # law vẫn có các chỉ số không cần chuỗi đáp án
    assert s["law/n"] == 1 and s["law/n_has_answer"] == 1 and s["law/n_has_answer_text"] == 0
    assert s["law/citation_precision"] == pytest.approx(0.5)
    assert s["law/false_abstention_rate"] == 0.0
    # overall: EM/F1/containment chỉ trên câu có chuỗi đáp án (h1, h2) và câu không đáp án (n1, n2)
    assert s["overall/n_has_answer"] == 3 and s["overall/n_has_answer_text"] == 2
    assert s["overall/answer_containment"] == pytest.approx(1 / 2)
    assert s["overall/em_has_answer"] == pytest.approx(1 / 2)
    assert s["overall/em"] == pytest.approx(2 / 4)
    assert s["overall/false_abstention_rate"] == pytest.approx(1 / 3)   # từ chối nhầm vẫn tính trên cả law
    assert s["wiki/n_has_answer_text"] == s["wiki/n_has_answer"] == 2


def test_abstention_split_by_gold_in_context():
    # Câu có đáp án và có nhãn đoạn: tách từ chối theo việc ngữ cảnh có chứa đoạn được gán nhãn hay không,
    # để phân biệt từ chối nhầm thật (có đoạn vàng) với từ chối khi bộ truy hồi bỏ sót đoạn vàng.
    recs = [
        _rec("a1", "qlora"),                                                         # có đoạn vàng c1, trả lời
        _rec("a2", "qlora", answer=REFUSAL, cited=()),                               # có đoạn vàng, từ chối nhầm
        _rec("a3", "qlora", answer=REFUSAL, cited=(), positives=("c9",)),            # trượt đoạn vàng, từ chối
        _rec("a4", "qlora", answer="Bịa ra [2].", cited=("c2",), positives=("c9",)),  # trượt, vẫn trả lời
        _rec("a5", "qlora", answer=REFUSAL, cited=(), positives=("c8", "c2")),       # một nhãn trúng: có đoạn vàng
        _rec("n1", "qlora", impossible=True, answer=REFUSAL, cited=()),              # không đáp án: không tính
        _rec("l1", "qlora", domain="law", answer=REFUSAL, cited=(), positives=()),   # không có nhãn đoạn: không tính
    ]
    summary, _ = hm.evaluate_rag_and_hallucination(recs, audit_sample_size=0)
    s = {k.split("/", 1)[1]: v for k, v in summary.items() if k.startswith("qlora/")}
    assert s["overall/n_gold_hit"] == 3 and s["overall/n_gold_miss"] == 2
    assert s["overall/false_abstention_gold_hit"] == pytest.approx(2 / 3)   # a2, a5 trên a1, a2, a5
    assert s["overall/abstention_gold_miss"] == pytest.approx(1 / 2)        # a3 trên a3, a4
    assert s["overall/false_abstention_rate"] == pytest.approx(4 / 6)       # định nghĩa cũ giữ nguyên
    assert "law/n_gold_hit" not in s and "law/abstention_gold_miss" not in s


def test_abstention_split_omits_rate_without_records():
    recs = [_rec("a1", "zero_shot"), _rec("a2", "zero_shot", answer=REFUSAL, cited=())]
    summary, _ = hm.evaluate_rag_and_hallucination(recs, audit_sample_size=0)
    assert summary["zero_shot/overall/n_gold_miss"] == 0
    assert "zero_shot/overall/abstention_gold_miss" not in summary
    assert summary["zero_shot/overall/false_abstention_gold_hit"] == pytest.approx(1 / 2)


def test_summary_faithfulness_only_on_answered_records():
    scorer = FakeScorer({}, default=0.2)
    summary, _ = hm.evaluate_rag_and_hallucination(_small_records(), nli_scorer=scorer, audit_sample_size=0)
    # câu trả lời: h1 (nằm nguyên trong đoạn -> 1.0), n2 ("Bịa ra" -> 0.2), l1 (1.0); từ chối không tính
    assert summary["zero_shot/overall/faithfulness"] == pytest.approx((1.0 + 0.2 + 1.0) / 3)


def test_invalid_citation_rate_uses_raw_output():
    recs = [_rec("h1", "zero_shot", answer="Nội dung 1 [1].")]
    recs[0]["raw_output"] = "Nội dung 1 [1] [7]."
    summary, _ = hm.evaluate_rag_and_hallucination(recs, audit_sample_size=0)
    assert summary["zero_shot/overall/invalid_citation_rate"] == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        {"system": "gpt"},
        {"qid": ""},
        {"domain": "news"},
        {"cited_ids": ["c9"]},       # trích dẫn ngoài contexts
    ],
)
def test_invalid_records_raise(bad):
    rec = _rec("h1", "zero_shot")
    rec.update(bad)
    with pytest.raises(ValueError):
        hm.evaluate_rag_and_hallucination([rec], audit_sample_size=0)


def test_duplicate_qid_system_raises():
    with pytest.raises(ValueError):
        hm.evaluate_rag_and_hallucination([_rec("h1", "qlora"), _rec("h1", "qlora")], audit_sample_size=0)


# ---------------------------------------------------------------- 100 mẫu chấm tay
def _audit_records(n_wiki_has=30, n_wiki_no=20, n_law=15):
    recs = []
    for domain, impossible, n in (("wiki", False, n_wiki_has), ("wiki", True, n_wiki_no), ("law", False, n_law)):
        for i in range(n):
            for system in ("zero_shot", "qlora"):
                if impossible:
                    recs.append(_rec(f"{domain}_1_{i}", system, impossible=True, answer=REFUSAL, cited=(), domain=domain))
                else:
                    recs.append(_rec(f"{domain}_0_{i}", system, domain=domain))
    return recs


def test_audit_fields_and_defaults():
    _, audit = hm.evaluate_rag_and_hallucination(_audit_records(), seed=42)
    assert len(audit) == 100
    assert [s["audit_id"] for s in audit] == [f"audit_{i:03d}" for i in range(1, 101)]
    for s in audit:
        assert list(s) == AUDIT_FIELDS
        assert s["human_grounding_label"] is None and s["human_notes"] == ""
        assert s["auto_faithfulness_score"] is None           # không có bộ chấm NLI
        if s["is_impossible"]:
            assert s["auto_is_abstained"] is True and s["valid_cited_ids"] == [] and s["raw_citations"] == []
        else:
            assert s["auto_is_abstained"] is False and s["raw_citations"] == [1] and s["valid_cited_ids"] == ["c1"]


def test_audit_double_annotated_are_whole_pairs():
    _, audit = hm.evaluate_rag_and_hallucination(_audit_records(), seed=42)
    flagged: dict[str, set[str]] = {}
    for s in audit:
        if s["double_annotated"]:
            flagged.setdefault(s["qid"], set()).add(s["system"])
    assert len(flagged) == 15 and all(v == {"zero_shot", "qlora"} for v in flagged.values())


def test_audit_faithfulness_for_abstention_is_one():
    _, audit = hm.evaluate_rag_and_hallucination(_audit_records(), nli_scorer=FakeScorer({}, 0.0), seed=42)
    assert all(s["auto_faithfulness_score"] == 1.0 for s in audit if s["auto_is_abstained"])


def test_audit_seed_changes_selection():
    _, a = hm.evaluate_rag_and_hallucination(_audit_records(), seed=42)
    _, b = hm.evaluate_rag_and_hallucination(_audit_records(), seed=7)
    assert {s["qid"] for s in a} != {s["qid"] for s in b}


def test_audit_fixed_qids_are_reused():
    _, first = hm.evaluate_rag_and_hallucination(_audit_records(), seed=42)
    qids = hm.audit_qids(first)
    assert len(qids) == 50 and qids == sorted(qids)
    _, again = hm.evaluate_rag_and_hallucination(_audit_records(), seed=999, fixed_qids=qids)
    assert [(s["audit_id"], s["qid"], s["system"]) for s in again] == [(s["audit_id"], s["qid"], s["system"]) for s in first]


def test_audit_fixed_qids_missing_raises():
    with pytest.raises(ValueError):
        hm.evaluate_rag_and_hallucination(_audit_records(), fixed_qids=["khong_co"] * 50)


def test_audit_not_enough_questions_in_stratum_raises():
    with pytest.raises(ValueError, match="law"):
        hm.evaluate_rag_and_hallucination(_audit_records(n_law=5), seed=42)


def test_audit_uses_only_questions_answered_by_both_systems():
    recs = [r for r in _audit_records() if not (r["qid"] == "wiki_0_0" and r["system"] == "qlora")]
    _, audit = hm.evaluate_rag_and_hallucination(recs, seed=42)
    assert "wiki_0_0" not in {s["qid"] for s in audit}


def test_audit_custom_strata():
    strata = {"wiki_has_answer": 4, "wiki_no_answer": 2, "law": 0}
    _, audit = hm.evaluate_rag_and_hallucination(
        _audit_records(), audit_sample_size=12, double_annotated_size=4, strata=strata, seed=1)
    assert len(audit) == 12 and sum(s["double_annotated"] for s in audit) == 4


@pytest.mark.parametrize(("size", "double"), [(99, 30), (100, 31), (100, 102)])
def test_audit_bad_sizes_raise(size, double):
    with pytest.raises(ValueError):
        hm.evaluate_rag_and_hallucination(_audit_records(), audit_sample_size=size, double_annotated_size=double)


# ---------------------------------------------------------------- ghi tệp
def test_write_audit_files(tmp_path):
    _, audit = hm.evaluate_rag_and_hallucination(_audit_records(), seed=42)
    jsonl, csv_path = tmp_path / "a.jsonl", tmp_path / "a.csv"
    hm.write_audit_files(audit, jsonl, csv_path)

    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100 and json.loads(lines[0]) == audit[0]

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100 and list(rows[0]) == AUDIT_FIELDS
    assert rows[0]["human_grounding_label"] == "" and rows[0]["audit_id"] == "audit_001"
    assert "Bài 1" in rows[0]["contexts"] and "[1]" in rows[0]["contexts"]


def test_audit_qids_file_roundtrip(tmp_path):
    path = tmp_path / "splits" / "audit_qids.txt"
    hm.write_audit_qids(path, ["b", "a"])
    assert hm.read_audit_qids(path) == ["a", "b"]
    assert hm.read_audit_qids(tmp_path / "khong_co.txt") is None


# ---------------------------------------------------------------- chuyển dòng kết quả notebook 02
def test_records_from_generation_rows():
    corpus = {"c1": _ctx(1), "c2": _ctx(2)}
    rows = [{
        "qid": "q1", "k": 2, "question": "Q?", "answers": ["Nội dung 1"], "is_impossible": False, "gold_id": "c1",
        "context_ids": ["c2", "c1"], "raw_output": "Nội dung 1 [2].", "answer": "Nội dung 1 [2].",
        "cited_ids": ["c1"], "raw_citations": [2], "refused": False,
    }]
    recs = hm.records_from_generation_rows(rows, system="qlora", corpus=corpus)
    assert recs[0]["system"] == "qlora" and recs[0]["domain"] == "wiki"
    assert [c["id"] for c in recs[0]["contexts"]] == ["c2", "c1"]
    assert recs[0]["predicted_answer"] == "Nội dung 1 [2]." and recs[0]["positive_ids"] == ["c1"]
    summary, _ = hm.evaluate_rag_and_hallucination(recs, audit_sample_size=0)
    assert summary["qlora/overall/answer_containment"] == 1.0


def test_records_from_generation_rows_missing_chunk_raises():
    rows = [{"qid": "q1", "question": "Q?", "answers": [], "is_impossible": True, "gold_id": "c1",
             "context_ids": ["c9"], "answer": REFUSAL, "cited_ids": []}]
    with pytest.raises(KeyError):
        hm.records_from_generation_rows(rows, system="zero_shot", corpus={"c1": _ctx(1)})
