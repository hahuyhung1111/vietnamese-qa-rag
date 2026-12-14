"""Kiểm thử kịch bản đánh giá RAG toàn diện `scripts/eval_rag.py` (T051), chạy bằng bản giả lập, không cần GPU.

Người sở hữu: Hà Huy Hưng
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from src.runtime import load_config, load_jsonl
from tests.mocks import MockExtractiveReader, MockGenerativeReader, MockRetriever, load_mock_corpus

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "generation_qlora.yaml"
REFUSAL = "Không tìm thấy thông tin trong tài liệu."


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_rag_script", ROOT / "scripts" / "eval_rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


er = _load_script()


def _clock(step=1.0):
    t = [0.0]

    def clock():
        t[0] += step
        return t[0]

    return clock


def _mock_samples():
    return load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl") + \
        load_jsonl(ROOT / "tests" / "fixtures" / "mock_law_eval.jsonl")


def _mock_readers():
    return {"zero_shot": MockGenerativeReader, "qlora": MockGenerativeReader, "extractive": MockExtractiveReader}


def _run(samples=None, corpus=None, systems=("extractive", "zero_shot", "qlora"), k_values=(1, 3), **kw):
    corpus = corpus or load_mock_corpus()
    samples = samples if samples is not None else _mock_samples()
    readers = _mock_readers()
    return er.run_evaluation(
        samples, corpus, MockRetriever(corpus), systems=list(systems), k_values=list(k_values),
        reader_factory=lambda system: readers[system](), clock=kw.pop("clock", _clock()), **kw)


# ---------------------------------------------------------------- truy hồi và chạy từng hệ thống
def test_rows_cover_every_system_k_and_question():
    rows = _run()
    samples = _mock_samples()
    assert len(rows) == len(samples) * 3 * 2
    keys = {(r["system"], r["k"], r["qid"]) for r in rows}
    assert len(keys) == len(rows)


def test_contexts_are_shared_across_systems_and_prefixes_across_k():
    rows = _run()
    by = {(r["system"], r["k"], r["qid"]): tuple(r["context_ids"]) for r in rows}
    for qid in {r["qid"] for r in rows}:
        k1 = {by[(s, 1, qid)] for s in ("extractive", "zero_shot", "qlora")}
        k3 = {by[(s, 3, qid)] for s in ("extractive", "zero_shot", "qlora")}
        assert len(k1) == 1 and len(k3) == 1           # mọi hệ thống nhận cùng ngữ cảnh
        (c1,), (c3,) = k1, k3
        assert c3[: len(c1)] == c1 and len(c1) <= 1 and len(c3) <= 3


def test_retrieval_runs_once_per_question():
    corpus = load_mock_corpus()
    calls = []

    class Counting(MockRetriever):
        def retrieve(self, query, k=10):
            calls.append(k)
            return super().retrieve(query, k)

    readers = _mock_readers()
    er.run_evaluation(_mock_samples(), corpus, Counting(corpus), systems=["zero_shot", "qlora"], k_values=[1, 3, 5],
                      reader_factory=lambda s: readers[s](), clock=_clock())
    assert calls == [5] * len(_mock_samples())


def test_each_system_is_loaded_once_and_released():
    loaded, released = [], []
    readers = _mock_readers()

    def factory(system):
        loaded.append(system)
        return readers[system]()

    corpus = load_mock_corpus()
    er.run_evaluation(_mock_samples(), corpus, MockRetriever(corpus), systems=["zero_shot", "qlora"], k_values=[1, 3],
                      reader_factory=factory, release=lambda reader: released.append(type(reader).__name__),
                      clock=_clock())
    assert loaded == ["zero_shot", "qlora"] and len(released) == 2


def test_latency_is_retrieval_plus_answer():
    # Đồng hồ tăng 1 giây mỗi lần gọi: truy hồi 1 giây/câu, trả lời 1 giây/câu -> latency 2 giây.
    rows = _run(systems=["zero_shot"], k_values=[1])
    assert all(r["retrieval_sec"] == pytest.approx(1.0) and r["answer_sec"] == pytest.approx(1.0) for r in rows)
    assert all(r["latency_sec"] == pytest.approx(2.0) for r in rows)


def test_raw_output_from_answer_with_raw_when_available():
    class RawReader(MockGenerativeReader):
        def answer_with_raw(self, question, contexts):
            result = self.answer(question, contexts)
            return result, result["answer"] + " [9]"

    corpus = load_mock_corpus()
    rows = er.run_evaluation(_mock_samples()[:2], corpus, MockRetriever(corpus), systems=["zero_shot"], k_values=[1],
                             reader_factory=lambda s: RawReader(), clock=_clock())
    assert all(r["raw_output"].endswith("[9]") for r in rows)
    plain = _run(samples=_mock_samples()[:2], systems=["extractive"], k_values=[1])
    assert all(r["raw_output"] == r["predicted_answer"] for r in plain)


def test_reader_output_is_validated():
    class Liar:
        def answer(self, question, contexts):
            return {"answer": "Bịa [1].", "cited_ids": ["khong_ton_tai"]}

    corpus = load_mock_corpus()
    with pytest.raises(ValueError):
        er.run_evaluation(_mock_samples()[:1], corpus, MockRetriever(corpus), systems=["zero_shot"], k_values=[1],
                          reader_factory=lambda s: Liar(), clock=_clock())


@pytest.mark.parametrize(("systems", "k_values"), [(["gpt"], [1]), (["zero_shot"], []), (["zero_shot"], [0])])
def test_bad_arguments_raise(systems, k_values):
    with pytest.raises(ValueError):
        _run(systems=systems, k_values=k_values)


# ---------------------------------------------------------------- tổng hợp chỉ số
def test_summary_has_metrics_per_k_system_latency_and_gold_in_context():
    samples = _mock_samples()
    rows = _run()
    summary, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    for k in (1, 3):
        for system in ("extractive", "zero_shot", "qlora"):
            assert f"k{k}/{system}/overall/answer_containment" in summary
            assert summary[f"k{k}/{system}/latency/mean_sec"] == pytest.approx(2.0)
            assert summary[f"k{k}/{system}/latency/meets_target"] == 1.0
            assert summary[f"k{k}/{system}/latency/under_target_rate"] == 1.0
        assert 0.0 <= summary[f"k{k}/retrieval/wiki/gold_in_context"] <= 1.0
        assert f"k{k}/retrieval/law/gold_in_context" in summary
    assert summary["k1/retrieval/wiki/gold_in_context"] <= summary["k3/retrieval/wiki/gold_in_context"]
    assert all(isinstance(v, (int, float)) for v in summary.values())


def test_latency_target_flag():
    rows = _run(systems=["zero_shot"], k_values=[1], clock=_clock(10.0))   # 20 giây/câu
    summary, _, _ = er.summarize(rows, _mock_samples(), k_values=[1], main_k=1, latency_target_sec=15.0)
    assert summary["k1/zero_shot/latency/mean_sec"] == pytest.approx(20.0)
    assert summary["k1/zero_shot/latency/meets_target"] == 0.0
    assert summary["k1/zero_shot/latency/under_target_rate"] == 0.0


def test_audit_skipped_with_warning_when_not_enough_questions():
    rows = _run()
    _, audit, warnings = er.summarize(rows, _mock_samples(), k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                      audit_sample_size=100, double_annotated_size=30)
    assert audit == [] and any("100 mẫu" in w for w in warnings)


def test_nli_only_on_main_k():
    calls = []

    def scorer(premise, hypothesis):
        calls.append(hypothesis)
        return 0.5

    rows = _run(systems=["zero_shot"], k_values=[1, 3])
    summary, _, _ = er.summarize(rows, _mock_samples(), k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                 nli_scorer=scorer)
    assert "k3/zero_shot/overall/faithfulness" in summary
    assert "k1/zero_shot/overall/faithfulness" not in summary


def _big_dataset():
    """Đủ câu cho 100 mẫu chấm tay: 30 wiki có đáp án, 20 wiki không đáp án, 15 law."""
    corpus, samples = {}, []
    plan = [("wiki", False, 30), ("wiki", True, 20), ("law", False, 15)]
    for domain, impossible, n in plan:
        for i in range(n):
            cid = f"{domain}_{int(impossible)}_{i}_0"
            corpus[cid] = {"id": cid, "title": f"Bài {domain} {i}", "text": f"Chủ đề {domain} số {i} có giá trị {i}.",
                           "domain": domain, "source": "test"}
            samples.append({"qid": f"q_{domain}_{int(impossible)}_{i}", "question": f"Chủ đề {domain} số {i} là gì?",
                            "answers": [] if impossible else [f"giá trị {i}"], "positive_ids": [cid],
                            "is_impossible": impossible, "domain": domain})
    return samples, corpus


def test_audit_built_at_main_k_and_reused_from_fixed_qids():
    samples, corpus = _big_dataset()
    rows = _run(samples=samples, corpus=corpus, systems=["zero_shot", "qlora"], k_values=[1, 3])
    _, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                                      audit_sample_size=100, double_annotated_size=30, seed=42)
    assert len(audit) == 100 and warnings == []
    assert all(len(a["contexts"]) <= 3 for a in audit)
    qids = sorted({a["qid"] for a in audit})
    _, again, _ = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0,
                               audit_sample_size=100, double_annotated_size=30, seed=7, fixed_qids=qids)
    assert [a["audit_id"] + a["qid"] for a in again] == [a["audit_id"] + a["qid"] for a in audit]


def test_main_k_must_be_in_k_values():
    with pytest.raises(ValueError):
        er.summarize(_run(k_values=[1]), _mock_samples(), k_values=[1], main_k=5, latency_target_sec=15.0)


# ---------------------------------------------------------------- dữ liệu và chống rò rỉ
def test_limit_per_domain_is_seeded():
    samples, _ = _big_dataset()
    a = er.limit_per_domain(samples, 5, seed=1)
    assert a == er.limit_per_domain(samples, 5, seed=1)
    assert sum(s["domain"] == "wiki" for s in a) == 5 and sum(s["domain"] == "law" for s in a) == 5
    assert er.limit_per_domain(samples, None, seed=1) == samples


def _write_train(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def test_overlap_with_qlora_training_data_is_rejected(tmp_path):
    samples = _mock_samples()
    target = samples[0]
    train = tmp_path / "qlora_train.jsonl"
    # Cùng câu hỏi, khác hoa thường và khoảng trắng, khác mã câu: vẫn là rò rỉ.
    _write_train(train, [{"qid": "ma_khac", "question": "  " + target["question"].upper().replace(" ", "   ") + " "}])
    with pytest.raises(ValueError, match=target["qid"]):
        er.check_no_training_overlap(samples, train)
    assert er.check_no_training_overlap(samples, tmp_path / "khong_co.jsonl") is None   # không có tệp: bỏ qua


def test_overlap_check_ignores_shared_qid_with_different_question(tmp_path):
    # ViQuAD train và validation đánh mã câu cùng kiểu (0001-0002-0002...): trùng mã nhưng khác câu không phải rò rỉ.
    samples = _mock_samples()
    train = tmp_path / "qlora_train.jsonl"
    _write_train(train, [{"qid": s["qid"], "question": f"Câu hỏi huấn luyện khác số {i}?"}
                         for i, s in enumerate(samples)])
    assert er.check_no_training_overlap(samples, train) == len(samples)


def test_overlap_check_reports_number_of_training_questions_checked(tmp_path):
    train = tmp_path / "qlora_train.jsonl"
    _write_train(train, [{"qid": "a", "question": "Câu một?"}, {"qid": "b", "question": "Câu hai?"}])
    assert er.check_no_training_overlap(_mock_samples(), train) == 2


def test_load_eval_samples_validates_against_corpus(tmp_path):
    corpus = load_mock_corpus()
    path = tmp_path / "wiki_test.jsonl"
    path.write_text(json.dumps({"qid": "x", "question": "Q?", "answers": ["a"], "positive_ids": ["khong_co"],
                                "is_impossible": False, "domain": "wiki"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        er.load_eval_samples({"wiki": path}, corpus)


# ---------------------------------------------------------------- ghi kết quả và CLI
def test_write_outputs(tmp_path):
    samples = _mock_samples()
    rows = _run()
    summary, audit, warnings = er.summarize(rows, samples, k_values=[1, 3], main_k=3, latency_target_sec=15.0)
    er.write_outputs(tmp_path, rows, summary, audit, warnings + ["cảnh báo thử"],
                     audit_jsonl=tmp_path / "audit.jsonl", audit_csv=tmp_path / "audit.csv",
                     audit_qids_path=tmp_path / "audit_qids.txt")
    pred = load_jsonl(tmp_path / "predictions_zero_shot_k3.jsonl")
    assert len(pred) == len(samples) and "contexts" not in pred[0] and pred[0]["context_ids"]
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["metrics"] == summary and "cảnh báo thử" in saved["warnings"]
    with (tmp_path / "summary_table.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    assert {(r["k"], r["system"], r["scope"]) for r in table} >= {("3", "qlora", "overall"), ("1", "extractive", "wiki")}
    assert not (tmp_path / "audit.jsonl").exists()          # không có mẫu chấm tay thì không ghi


def _write_run(out, faithfulness=0.77):
    """Kết quả một lần chạy như trên Kaggle: có faithfulness NLI, câu law không có chuỗi đáp án."""
    samples = _mock_samples()
    rows = _run(systems=("zero_shot", "qlora"), k_values=(3,))
    for r in rows:
        if r["domain"] == "law":
            r["answers"] = []
    summary, audit, warnings = er.summarize(rows, samples, k_values=[3], main_k=3, latency_target_sec=15.0)
    summary = {**summary, "k3/qlora/overall/faithfulness": faithfulness, "k3/qlora/law/faithfulness": 0.5}
    er.write_outputs(out, rows, summary, audit, ["cảnh báo cũ"], audit_jsonl=out / "audit.jsonl",
                     audit_csv=out / "audit.csv", audit_qids_path=out / "audit_qids.txt",
                     extra={"mock": False, "systems": ["zero_shot", "qlora"], "k_values": [3], "main_k": 3})
    return summary


def test_resummarize_recomputes_metrics_from_saved_predictions(tmp_path):
    old = _write_run(tmp_path)
    preds = {p.name: p.read_bytes() for p in tmp_path.glob("predictions_*.jsonl")}
    original = (tmp_path / "summary.json").read_text(encoding="utf-8")

    assert er.main(["--resummarize", str(tmp_path)]) == 0

    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    m = saved["metrics"]
    assert saved["resummarized"] is True and saved["main_k"] == 3 and "cảnh báo cũ" in saved["warnings"]
    # law mock: câu có đáp án không có chuỗi đáp án; EM law chỉ còn câu không đáp án zalo_mock_004
    assert "k3/qlora/law/answer_containment" not in m and "k3/qlora/law/f1_has_answer" not in m
    assert m["k3/qlora/law/n_has_answer_text"] == 0 and m["k3/qlora/law/n_no_answer"] == 1
    assert "k3/qlora/law/citation_precision" in m
    # NLI không chạy lại: giữ nguyên điểm của lần chạy gốc
    assert m["k3/qlora/overall/faithfulness"] == 0.77 and m["k3/qlora/law/faithfulness"] == 0.5
    for key in ("k3/zero_shot/latency/mean_sec", "k3/retrieval/wiki/gold_in_context", "k3/qlora/wiki/em"):
        assert m[key] == pytest.approx(old[key])
    # bản gốc được giữ lại; predictions không đổi
    assert (tmp_path / "summary_before_resummarize.json").read_text(encoding="utf-8") == original
    assert {p.name: p.read_bytes() for p in tmp_path.glob("predictions_*.jsonl")} == preds
    with (tmp_path / "summary_table.csv").open(encoding="utf-8-sig", newline="") as f:
        law = next(r for r in csv.DictReader(f) if r["system"] == "qlora" and r["scope"] == "law")
    assert law["answer_containment"] == "" and law["citation_precision"] != ""


def test_resummarize_twice_keeps_first_backup(tmp_path):
    _write_run(tmp_path)
    original = (tmp_path / "summary.json").read_text(encoding="utf-8")
    assert er.main(["--resummarize", str(tmp_path)]) == 0
    assert er.main(["--resummarize", str(tmp_path)]) == 0
    assert (tmp_path / "summary_before_resummarize.json").read_text(encoding="utf-8") == original


def test_resummarize_missing_predictions_fails_clearly(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": {}, "main_k": 5, "k_values": [5]}),
                                           encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="predictions_"):
        er.main(["--resummarize", str(tmp_path)])


def test_cli_mock_end_to_end(tmp_path):
    out = tmp_path / "eval"
    splits_file = ROOT / "data" / "splits" / "audit_qids.txt"
    existed = splits_file.exists()
    code = er.main(["--mock", "--k", "1", "3", "--override", f"eval.output_dir={out}"])
    assert code == 0
    assert (out / "summary.json").is_file() and (out / "predictions_qlora_k3.jsonl").is_file()
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["mock"] is True and any("100 mẫu" in w for w in saved["warnings"])
    assert splits_file.exists() == existed            # chế độ giả lập không ghi vào data/splits


def test_config_has_eval_block():
    cfg = load_config(CONFIG)
    ev = cfg["eval"]
    assert cfg["retrieval_k"] in ev["k_values"]
    assert set(ev["systems"]) == {"extractive", "zero_shot", "qlora"}
    assert ev["latency_target_sec"] == 15
    assert set(ev["eval_paths"]) == {"wiki", "law"}



def test_eval_rag_uses_shared_retriever_builder():
    from src.demo import retrievers

    assert er.build_retriever is retrievers.build_retriever
    assert er.RETRIEVER_MODES == retrievers.RETRIEVER_MODES
    assert load_config(CONFIG)["eval"]["retriever_mode"] in er.RETRIEVER_MODES


# ---------------------------------------------------------------- Extractive RAG từ checkpoint (T038)
def test_config_has_extractive_checkpoint():
    cfg = load_config(CONFIG)
    assert isinstance(cfg["extractive"]["checkpoint_dir"], str) and cfg["extractive"]["checkpoint_dir"]


def test_reader_factory_loads_extractive_checkpoint(monkeypatch, tmp_path):
    from src.qa.reader import ExtractiveReader

    calls = []

    def fake_from_pretrained(cls, checkpoint_dir, **kwargs):
        calls.append((Path(checkpoint_dir), kwargs))
        return "reader"

    monkeypatch.setattr(ExtractiveReader, "from_pretrained", classmethod(fake_from_pretrained))
    ckpt = tmp_path / "qa-phobert"
    cfg = load_config(CONFIG, [f"extractive.checkpoint_dir={ckpt}"])
    assert er.make_reader_factory(cfg)("extractive") == "reader"
    (path, kwargs), = calls
    assert path == ckpt
    # Câu từ chối của reader trùng prompt.refusal_text để detect_semantic_abstention nhận ra như với LLM.
    assert kwargs["refusal_text"] == cfg["prompt"]["refusal_text"]


def test_reader_factory_resolves_relative_checkpoint_from_repo_root(monkeypatch):
    from src.qa.reader import ExtractiveReader

    calls = []
    monkeypatch.setattr(ExtractiveReader, "from_pretrained",
                        classmethod(lambda cls, checkpoint_dir, **kw: calls.append(Path(checkpoint_dir))))
    cfg = load_config(CONFIG, ["extractive.checkpoint_dir=checkpoints/qa-phobert"])
    er.make_reader_factory(cfg)("extractive")
    assert calls == [ROOT / "checkpoints" / "qa-phobert"]


def test_reader_factory_missing_extractive_checkpoint_fails_clearly(tmp_path):
    cfg = load_config(CONFIG, [f"extractive.checkpoint_dir={tmp_path / 'khong_co'}"])
    with pytest.raises(FileNotFoundError, match="qa_meta.json"):
        er.make_reader_factory(cfg)("extractive")


# ---------------------------------------------------------------- bộ nhớ GPU, lưu dần và dùng lại predictions
class _Counting(MockGenerativeReader):
    """Đếm số câu thật sự phải trả lời; `fail_after` mô phỏng phiên Kaggle hỏng giữa chừng (hết VRAM)."""

    def __init__(self, calls, fail_after=None):
        super().__init__()
        self.calls, self.fail_after = calls, fail_after

    def answer(self, question, contexts):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("CUDA out of memory")
        self.calls.append((question, len(contexts)))
        return super().answer(question, contexts)


def _evaluate(calls, *, fail_after=None, **kw):
    corpus = load_mock_corpus()
    return er.run_evaluation(_mock_samples(), corpus, MockRetriever(corpus), systems=["zero_shot"], k_values=[1, 3],
                             reader_factory=lambda s: _Counting(calls, fail_after), clock=_clock(), **kw)


def test_largest_k_runs_first():
    # k lớn nhất tốn VRAM nhất: chạy trước để nếu hỏng thì hỏng ngay, không phải sau nhiều giờ.
    rows = _run(systems=["zero_shot"], k_values=[1, 3, 5])
    assert list(dict.fromkeys(r["k"] for r in rows)) == [5, 3, 1]


def test_previous_reader_is_freed_before_loading_the_next():
    import weakref

    refs, alive_when_loading = [], []

    def factory(system):
        alive_when_loading.append([r() is not None for r in refs])
        reader = _mock_readers()[system]()
        refs.append(weakref.ref(reader))
        return reader

    corpus = load_mock_corpus()
    er.run_evaluation(_mock_samples(), corpus, MockRetriever(corpus), systems=["zero_shot", "qlora"], k_values=[1],
                      reader_factory=factory, clock=_clock())
    assert alive_when_loading == [[], [False]]


def test_cli_frees_retriever_before_loading_reader(tmp_path, monkeypatch):
    import weakref

    refs, alive = [], []
    original = er._mock_components

    def components():
        corpus, samples, retriever, factory = original()
        refs.append(weakref.ref(retriever))

        def checked(system):
            alive.append(refs[0]() is not None)
            return factory(system)

        return corpus, samples, retriever, checked

    monkeypatch.setattr(er, "_mock_components", components)
    assert er.main(["--mock", "--systems", "zero_shot", "--k", "1", "--override", f"eval.output_dir={tmp_path}"]) == 0
    assert alive == [False]


def test_rows_are_saved_as_they_are_produced_and_resumed_after_a_crash(tmp_path):
    n = len(_mock_samples())
    done = []
    with pytest.raises(RuntimeError, match="out of memory"):
        _evaluate(done, fail_after=n + 2, save_dir=tmp_path)        # xong k=3, hỏng ở câu thứ 3 của k=1
    assert len(load_jsonl(tmp_path / "partial_zero_shot_k3.jsonl")) == n
    assert len(load_jsonl(tmp_path / "partial_zero_shot_k1.jsonl")) == 2

    # Dòng cuối ghi dở khi tiến trình bị ngắt thì bỏ qua, câu đó chạy lại.
    with (tmp_path / "partial_zero_shot_k1.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"qid": "ghi do')
    resumed = []
    rows = _evaluate(resumed, save_dir=tmp_path, reuse=er.load_reusable_rows([tmp_path]))
    assert len(resumed) == n - 2
    strip = lambda rs: [{k: v for k, v in r.items() if not k.endswith("_sec")} for r in rs]  # noqa: E731
    assert strip(rows) == strip(_evaluate([]))                      # giống hệt một lần chạy trọn vẹn, đúng thứ tự
    assert len(load_jsonl(tmp_path / "partial_zero_shot_k1.jsonl")) == n


def test_reuse_only_rows_with_same_question_and_contexts(tmp_path):
    samples = _mock_samples()
    rows = _evaluate([])
    er.write_outputs(tmp_path, rows, {}, [], [], audit_jsonl=tmp_path / "a.jsonl", audit_csv=tmp_path / "a.csv",
                     audit_qids_path=tmp_path / "q.txt")
    path = tmp_path / "predictions_zero_shot_k3.jsonl"
    saved = load_jsonl(path)
    saved[0]["context_ids"] = saved[0]["context_ids"][::-1] + ["doan_khac"]    # truy hồi khác lần trước
    saved[1]["question"] += " (câu khác)"
    del saved[2]                                                               # câu không có trong lần trước
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in saved), encoding="utf-8")
    calls = []
    again = _evaluate(calls, reuse=er.load_reusable_rows([tmp_path]))
    assert sorted(q for q, _ in calls) == sorted(s["question"] for s in samples[:3])
    assert len(again) == 2 * len(samples) and all("contexts" in r for r in again)


def test_reuse_missing_directory_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="khong_co"):
        er.load_reusable_rows([tmp_path / "khong_co"])
    with pytest.raises(FileNotFoundError, match="predictions_"):
        er.load_reusable_rows([tmp_path])


def test_cli_reuse_predictions_and_cleans_partial_files(tmp_path):
    first, second = tmp_path / "main", tmp_path / "ksweep"
    base = ["--mock", "--systems", "zero_shot"]
    assert er.main([*base, "--k", "3", "--override", f"eval.output_dir={first}"]) == 0
    assert er.main([*base, "--k", "1", "3", "--reuse-predictions", str(first),
                    "--override", f"eval.output_dir={second}"]) == 0
    saved = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    assert saved["reused"] == {"zero_shot/k3": len(_mock_samples())}
    assert (second / "predictions_zero_shot_k3.jsonl").is_file()
    assert not list(second.glob("partial_*"))
