"""Kiểm thử kịch bản đánh giá Extractive QA `scripts/eval_qa.py` (T038), không cần GPU hay checkpoint thật.

Người sở hữu: Hà Huy Hưng

Phần được kiểm thử:
- Đọc hiểu trên đoạn đúng (gold context): gọi `span_predictor(question, [context])` lấy `{"text", "delta"}` thô của
  từng câu, áp τ_null rồi chấm EM/F1 (overall, HasAns, NoAns) bằng `evaluate_qa`.
- Ablation suy luận: cửa sổ trượt `max_len:stride` khác lúc huấn luyện (`--windows`), đường cong EM/F1 theo τ_null
  (`--sweep-threshold`). Ablation tách từ là hai checkpoint (XLM-R, PhoBERT), truyền nhiều `--config`.
- Extractive RAG cơ sở: retriever (thật hoặc `MockRetriever`) lấy k đoạn, `ExtractiveReader` trả lời; từ chối
  (`cited_ids == []`) tính là "không có đáp án".
- `summary.json` đúng hợp đồng contracts/config-and-cli.md để `reproduce_all.build_extractive_qa_table` đọc được.

Phần cần dữ liệu thật (nạp ViQuAD có ngữ cảnh, cửa sổ trượt) nằm sau `load_test_samples` và
`src.qa.reader.build_span_predictor`; các test thay hai hàm này bằng bản giả, nên script phải tra chúng qua module
lúc chạy (không `from ... import` sẵn vào biến cục bộ).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from src.runtime import load_config, load_jsonl
from tests.mocks import MockExtractiveReader, MockRetriever, load_mock_corpus

ROOT = Path(__file__).resolve().parents[2]
PHOBERT_CONFIG = ROOT / "configs" / "qa_phobert.yaml"
REFUSAL = "Không tìm thấy thông tin trong tài liệu."


@pytest.fixture(scope="module")
def eq():
    path = ROOT / "scripts" / "eval_qa.py"
    assert path.is_file(), "chưa có scripts/eval_qa.py (T038)"
    spec = importlib.util.spec_from_file_location("eval_qa_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_ra():
    name = "reproduce_all_for_eval_qa"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "reproduce_all.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # dataclass cần tìm được module qua sys.modules
    spec.loader.exec_module(module)
    return module


# Ba câu có đáp án, hai câu không; ngữ cảnh gốc đi kèm từng câu như bản nạp ViQuAD (T033) sẽ trả về.
SAMPLES: list[dict[str, Any]] = [
    {"qid": "q1", "question": "Thủ đô của Việt Nam là gì?", "context": "Hà Nội là thủ đô của Việt Nam.",
     "answers": ["Hà Nội"], "is_impossible": False},
    {"qid": "q2", "question": "Sông Hồng bắt nguồn từ đâu?", "context": "Sông Hồng bắt nguồn từ tỉnh Vân Nam.",
     "answers": ["tỉnh Vân Nam", "Vân Nam"], "is_impossible": False},
    {"qid": "q3", "question": "Vịnh Hạ Long ở tỉnh nào?", "context": "Vịnh Hạ Long thuộc tỉnh Quảng Ninh.",
     "answers": ["Quảng Ninh"], "is_impossible": False},
    {"qid": "q4", "question": "Ai là vua đầu tiên của Hà Nội năm 1900?", "context": "Hà Nội là thủ đô của Việt Nam.",
     "answers": [], "is_impossible": True},
    {"qid": "q5", "question": "Sông Hồng dài bao nhiêu dặm Anh năm 1800?",
     "context": "Sông Hồng bắt nguồn từ tỉnh Vân Nam.", "answers": [], "is_impossible": True},
]

# Đầu ra thô giả lập theo câu hỏi: span tốt nhất của đoạn và Δ = s_null − s_best.
RAW_BY_QUESTION: dict[str, dict[str, Any]] = {
    SAMPLES[0]["question"]: {"text": "Hà Nội", "delta": -4.0},
    SAMPLES[1]["question"]: {"text": "Vân Nam", "delta": -1.0},
    SAMPLES[2]["question"]: {"text": "tỉnh Quảng", "delta": 0.5},     # đúng một phần, Δ dương
    SAMPLES[3]["question"]: {"text": "Hà Nội", "delta": 2.0},          # câu không đáp án, mô hình khá chắc là không
    SAMPLES[4]["question"]: {"text": "Vân Nam", "delta": -0.5},        # câu không đáp án nhưng mô hình muốn trả lời
}


class FakeSpanPredictor:
    """`(question, texts) -> [{"text", "delta"}]`, ghi lại các lần gọi."""

    def __init__(self, raw_by_question: dict[str, dict[str, Any]] | None = None):
        self.raw = raw_by_question or RAW_BY_QUESTION
        self.calls: list[tuple[str, list[str]]] = []

    def __call__(self, question: str, texts):
        self.calls.append((question, list(texts)))
        return [dict(self.raw[question]) for _ in texts]


def _raw() -> dict[str, dict[str, Any]]:
    return {s["qid"]: dict(RAW_BY_QUESTION[s["question"]]) for s in SAMPLES}


def _assert_qa_scores(entry: dict[str, Any]) -> None:
    for group in ("overall", "has_ans", "no_ans"):
        assert set(entry[group]) >= {"em", "f1", "count"}
        assert 0.0 <= entry[group]["em"] <= 1.0 and 0.0 <= entry[group]["f1"] <= 1.0
    assert entry["overall"]["count"] == entry["has_ans"]["count"] + entry["no_ans"]["count"]


# ---------------------------------------------------------------- cửa sổ trượt khi suy luận
@pytest.mark.parametrize("text,expected", [("256:64", (256, 64)), ("192:48", (192, 48)), (" 384:128 ", (384, 128))])
def test_parse_window(eq, text, expected):
    assert eq.parse_window(text) == expected


@pytest.mark.parametrize("text", ["256", "a:b", "64:256", "128:128", "0:0", "192:-1", "192:48:1"])
def test_parse_window_rejects_invalid(eq, text):
    with pytest.raises(ValueError):
        eq.parse_window(text)


def test_run_name_marks_window_ablation(eq):
    assert eq.run_name("qa-phobert-maxlen256") == "qa-phobert-maxlen256"
    assert eq.run_name("qa-phobert-maxlen256", (192, 48)) == "qa-phobert-maxlen256@192:48"


# ---------------------------------------------------------------- đọc hiểu trên đoạn đúng
def test_collect_raw_predictions_reads_each_gold_context_alone(eq):
    predictor = FakeSpanPredictor()
    raw = eq.collect_raw_predictions(predictor, SAMPLES)
    assert raw == _raw()
    assert predictor.calls == [(s["question"], [s["context"]]) for s in SAMPLES]


def test_collect_raw_predictions_rejects_wrong_output_length(eq):
    def two_results(question, texts):
        return [{"text": "x", "delta": 0.0}, {"text": "y", "delta": 0.0}]

    with pytest.raises(ValueError):
        eq.collect_raw_predictions(two_results, SAMPLES[:1])


def test_score_raw_applies_tau_and_follows_contract(eq):
    entry = eq.score_raw(_raw(), SAMPLES, tau=0.0)
    _assert_qa_scores(entry)
    assert entry["null_threshold"] == 0.0
    # τ = 0: trả lời q1, q2, q5 (Δ ≤ 0); từ chối q3, q4.
    assert entry["has_ans"]["em"] == pytest.approx(2 / 3)
    assert entry["no_ans"]["em"] == pytest.approx(1 / 2)
    assert entry["overall"]["count"] == 5


def test_score_raw_answers_when_delta_equals_tau(eq):
    assert eq.score_raw(_raw(), SAMPLES, tau=-1.0)["has_ans"]["em"] == pytest.approx(2 / 3)


def test_threshold_sweep_covers_grid_in_order(eq):
    grid = [1.0, -5.0, 3.0, 0.0]
    rows = eq.threshold_sweep(_raw(), SAMPLES, grid)
    assert [r["tau"] for r in rows] == [-5.0, 0.0, 1.0, 3.0]
    for row in rows:
        assert set(row) >= {"tau", "em", "f1", "has_ans_f1", "no_ans_f1"}
    lowest, highest = rows[0], rows[-1]
    # τ rất nhỏ: từ chối hết, đúng mọi câu không đáp án và sai mọi câu có đáp án; τ lớn thì ngược lại.
    assert lowest["no_ans_f1"] == 1.0 and lowest["has_ans_f1"] == 0.0
    assert highest["no_ans_f1"] == 0.0 and highest["has_ans_f1"] > 0.0
    assert rows[1]["f1"] == pytest.approx(eq.score_raw(_raw(), SAMPLES, tau=0.0)["overall"]["f1"])


# ---------------------------------------------------------------- Extractive RAG cơ sở
def _mock_rag_samples():
    return load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl")


class _CountingRetriever:
    def __init__(self, inner):
        self.inner, self.ks = inner, []

    def retrieve(self, query, k):
        self.ks.append(k)
        return self.inner.retrieve(query, k)


class _AlwaysRefuse:
    def answer(self, question, contexts):
        return {"answer": REFUSAL, "cited_ids": []}


def test_run_extractive_rag_with_mock_retriever(eq):
    corpus = load_mock_corpus()
    samples = _mock_rag_samples()
    retriever = _CountingRetriever(MockRetriever(corpus))
    entry = eq.run_extractive_rag(samples, corpus, retriever, MockExtractiveReader(), k=3)
    _assert_qa_scores(entry)
    assert entry["k"] == 3 and retriever.ks == [3] * len(samples)
    assert 0.0 <= entry["gold_in_context"] <= 1.0
    assert entry["overall"]["count"] == len(samples)


def test_run_extractive_rag_counts_refusal_as_no_answer(eq):
    corpus = load_mock_corpus()
    samples = _mock_rag_samples()
    entry = eq.run_extractive_rag(samples, corpus, MockRetriever(corpus), _AlwaysRefuse(), k=2)
    assert entry["has_ans"]["f1"] == 0.0
    assert entry["no_ans"]["em"] == 1.0


# ---------------------------------------------------------------- summary.json
def test_merge_summary_keeps_previous_runs(eq, tmp_path):
    path = tmp_path / "summary.json"
    first = eq.score_raw(_raw(), SAMPLES, tau=0.0)
    eq.merge_summary(path, {"qa-xlmr": first})
    second = eq.score_raw(_raw(), SAMPLES, tau=1.0)
    summary = eq.merge_summary(path, {"qa-phobert": second})
    assert set(summary["models"]) == {"qa-xlmr", "qa-phobert"}
    assert json.loads(path.read_text(encoding="utf-8")) == summary
    # Chạy lại cùng tên run thì ghi đè đúng mục đó.
    summary = eq.merge_summary(path, {"qa-xlmr": second})
    assert summary["models"]["qa-xlmr"]["null_threshold"] == 1.0


def test_mock_cli_writes_contract_summary_readable_by_reproduce_all(eq, tmp_path):
    out = tmp_path / "eval_qa_mock"
    assert eq.main(["--mock", "--output-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mock"] is True
    assert len(summary["models"]) == 1
    for entry in summary["models"].values():
        _assert_qa_scores(entry)
        assert "null_threshold" in entry
    (rag,) = summary["rag"].values()
    _assert_qa_scores(rag)
    assert {"k", "gold_in_context"} <= set(rag)
    table = _load_ra().build_extractive_qa_table(out)
    assert len(table.rows) == 1 and table.notes        # ghi chú "giả lập"


# ---------------------------------------------------------------- chạy thật với checkpoint giả
def _write_checkpoint(path: Path, tau: float = 0.0) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    meta = {"model_name": "vinai/phobert-base-v2", "word_segment": True, "segmenter": "auto", "max_len": 256,
            "stride": 64, "n_best_size": 20, "max_answer_len": 40, "null_threshold": tau}
    (path / "qa_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_real_mode_checks_checkpoint_before_loading_data(eq, tmp_path, monkeypatch):
    def must_not_load(*args, **kwargs):
        raise AssertionError("không được nạp dữ liệu khi checkpoint chưa hợp lệ")

    monkeypatch.setattr(eq, "load_test_samples", must_not_load)
    with pytest.raises(FileNotFoundError, match="qa_meta.json"):
        eq.main(["--config", str(PHOBERT_CONFIG), "--checkpoint-dir", str(tmp_path / "trong"),
                 "--output-dir", str(tmp_path / "out"), "--override", "wandb.enabled=false"])


def test_real_mode_with_fake_model_scores_windows_and_threshold_sweep(eq, tmp_path, monkeypatch):
    import src.qa.reader as reader_mod

    ckpt = _write_checkpoint(tmp_path / "qa-phobert", tau=0.0)
    built: list[dict[str, Any]] = []

    def fake_build(checkpoint_dir, meta, **kwargs):
        assert Path(checkpoint_dir) == ckpt
        built.append(dict(meta))
        return FakeSpanPredictor()

    monkeypatch.setattr(reader_mod, "build_span_predictor", fake_build)
    monkeypatch.setattr(eq, "load_test_samples", lambda config, **kwargs: [dict(s) for s in SAMPLES])
    out = tmp_path / "out"
    code = eq.main(["--config", str(PHOBERT_CONFIG), "--checkpoint-dir", str(ckpt), "--output-dir", str(out),
                    "--windows", "192:48", "--sweep-threshold", "--override", "wandb.enabled=false"])
    assert code == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert not summary.get("mock")
    base = "qa-phobert-maxlen256"                                 # experiment.name của configs/qa_phobert.yaml
    assert set(summary["models"]) == {base, f"{base}@192:48"}
    entry = summary["models"][base]
    _assert_qa_scores(entry)
    assert entry["null_threshold"] == 0.0                          # τ_null lấy từ qa_meta.json, không dò lại trên test
    assert entry["overall"]["f1"] == pytest.approx(eq.score_raw(_raw(), SAMPLES, tau=0.0)["overall"]["f1"])
    assert [r["tau"] for r in entry["threshold_sweep"]] == sorted(
        float(t) for t in load_config(PHOBERT_CONFIG)["model"]["null_threshold_grid"])
    # Cửa sổ gốc dựng trước, rồi cửa sổ ablation; các tham số khác của checkpoint giữ nguyên.
    assert [(m["max_len"], m["stride"]) for m in built] == [(256, 64), (192, 48)]
    assert all(m["null_threshold"] == 0.0 and m["word_segment"] is True for m in built)


def test_checkpoint_dir_option_needs_single_config(eq, tmp_path):
    xlmr = ROOT / "configs" / "qa_xlmr.yaml"
    with pytest.raises(SystemExit):
        eq.main(["--config", str(PHOBERT_CONFIG), str(xlmr), "--checkpoint-dir", str(tmp_path),
                 "--output-dir", str(tmp_path / "out")])


def test_tau_sweep_rows_are_finite(eq):
    for row in eq.threshold_sweep(_raw(), SAMPLES, [-1.0, 0.0]):
        assert all(math.isfinite(row[key]) for key in ("tau", "em", "f1", "has_ans_f1", "no_ans_f1"))


# ---------------------------------------------------------------- nạp ViQuAD qua bộ nạp của T033
def _viquad_row(qid: str, title: str, impossible: bool = False) -> dict[str, Any]:
    context = f"Bài {title} nói về Hà Nội."
    answers = {"text": [], "answer_start": []} if impossible else {"text": ["Hà Nội"], "answer_start": [context.index("Hà Nội")]}
    return {"id": qid, "title": title, "context": context, "question": f"Câu {qid}?", "answers": answers,
            "is_impossible": impossible}


def _viquad_config(tmp_path: Path) -> dict[str, Any]:
    raw = tmp_path / "raw"
    raw.mkdir()
    train = [_viquad_row(f"tr{t}{j}", f"Bài {t}") for t in range(5) for j in range(2)]
    test = [_viquad_row("te1", "Bài test"), _viquad_row("te2", "Bài test", impossible=True)]
    for name, rows in (("train.jsonl", train), ("validation.jsonl", test)):
        (raw / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    titles = tmp_path / "val_titles.txt"
    titles.write_text("Bài 3\n", encoding="utf-8")
    config = load_config(PHOBERT_CONFIG)
    config["data"] = {"strict_splits": False, "raw_dir": str(raw), "train_file": "train.jsonl",
                      "test_file": "validation.jsonl", "wiki_val_titles_path": str(titles)}
    return config


def test_load_test_samples_returns_original_validation_as_test(eq, tmp_path):
    samples = eq.load_test_samples(_viquad_config(tmp_path), split="test")
    assert [s["qid"] for s in samples] == ["te1", "te2"]
    assert samples[0]["context"].startswith("Bài Bài test") and samples[0]["answers"] == ["Hà Nội"]
    assert samples[1]["is_impossible"] is True and samples[1]["answers"] == []


def test_load_test_samples_val_reads_fixed_title_list(eq, tmp_path):
    samples = eq.load_test_samples(_viquad_config(tmp_path), split="val")
    assert {s["title"] for s in samples} == {"Bài 3"} and len(samples) == 2


def test_load_test_samples_rejects_unknown_split(eq, tmp_path):
    with pytest.raises(ValueError, match="split"):
        eq.load_test_samples(_viquad_config(tmp_path), split="train")


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "viquad" / "validation.jsonl").is_file()
                    or not (ROOT / "data" / "splits" / "wiki_test_qids.txt").is_file(),
                    reason="cần dữ liệu ViQuAD thật (scripts/download_data.py --only viquad)")
def test_load_test_samples_on_real_viquad_matches_fixed_test_list(eq):
    samples = eq.load_test_samples(load_config(PHOBERT_CONFIG), split="test")
    qids = (ROOT / "data" / "splits" / "wiki_test_qids.txt").read_text(encoding="utf-8").split()
    assert {s["qid"] for s in samples} == set(qids)
    assert all(s["context"] and (s["is_impossible"] or s["answers"]) for s in samples)
