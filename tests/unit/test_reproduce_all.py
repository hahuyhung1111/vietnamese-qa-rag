"""Kiểm thử `scripts/reproduce_all.py` (T053): điều phối các script đánh giá và dựng bảng báo cáo cuối.

Người sở hữu: Hà Huy Hưng

Phần dựng bảng kiểm tra trên kết quả dựng tay (biết trước số); phần điều phối dùng runner giả. Một ca chạy thật
toàn bộ ở chế độ `--mock` (gọi `eval_rag.py --mock` bằng tiến trình con), ghi vào thư mục tạm.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.runtime import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "reproduce.yaml"


def _load_script():
    spec = importlib.util.spec_from_file_location("reproduce_all_script", ROOT / "scripts" / "reproduce_all.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclass cần tìm được module của lớp
    spec.loader.exec_module(module)
    return module


ra = _load_script()


def _cfg(tmp_path, *overrides):
    return load_config(CONFIG, [f"output_dir={tmp_path / 'final'}", f"mock_output_dir={tmp_path / 'final_mock'}",
                                *overrides])


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- config và các bước
def test_config_lists_every_report_table_step():
    cfg = load_config(CONFIG)
    assert set(cfg["steps"]) == {"retrieval", "retrieval_ablation", "extractive_qa", "rag", "rag_ksweep",
                                 "human_audit"}
    for name, step in cfg["steps"].items():
        for key in ("title", "task", "script", "args", "results_dir", "mock_results_dir"):
            assert key in step, (name, key)
    for name in ("rag", "rag_ksweep", "human_audit"):
        assert (ROOT / cfg["steps"][name]["script"]).is_file()


def test_load_steps_fills_placeholders_and_separates_mock_outputs(tmp_path):
    cfg = _cfg(tmp_path)
    real = {s.name: s for s in ra.load_steps(cfg, mock=False)}
    mock = {s.name: s for s in ra.load_steps(cfg, mock=True)}
    assert real["rag"].results_dir == ROOT / "outputs" / "eval_rag"
    assert f"eval.output_dir={real['rag'].results_dir}" in real["rag"].args
    assert mock["rag"].results_dir == tmp_path / "final_mock" / "runs" / "eval_rag"
    assert "--mock" in mock["rag"].args and f"eval.output_dir={mock['rag'].results_dir}" in mock["rag"].args
    assert mock["retrieval_ablation"].args is None          # giả lập: ablation chạy chung bước retrieval
    # T038 đã có scripts/eval_qa.py: bản giả lập chạy script thật với --mock thay cho kết quả dựng sẵn.
    assert mock["extractive_qa"].builtin_mock is None and "--mock" in mock["extractive_qa"].args


def test_step_command_uses_current_python(tmp_path):
    step = {s.name: s for s in ra.load_steps(_cfg(tmp_path), mock=False)}["rag"]
    cmd = ra.step_command(step)
    assert cmd[0] == sys.executable and cmd[1] == str(ROOT / "scripts" / "eval_rag.py") and cmd[2:] == step.args


class _Runner:
    def __init__(self, returncode=0):
        self.returncode, self.calls = returncode, []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))

        class Done:
            returncode = self.returncode

        return Done()


def test_run_step_statuses(tmp_path):
    steps = {s.name: s for s in ra.load_steps(_cfg(tmp_path), mock=True)}
    ok = _Runner(0)
    assert ra.run_step(steps["rag"], runner=ok).status == "ok"
    assert ok.calls[0][1]["env"]["PYTHONIOENCODING"] == "utf-8"
    assert ra.run_step(steps["rag"], runner=_Runner(2)).status == "failed"
    assert ra.run_step(steps["retrieval_ablation"], runner=ok).status == "reused"
    missing = ra.Step(**{**steps["rag"].__dict__, "script": tmp_path / "khong_co.py", "builtin_mock": None})
    assert ra.run_step(missing, runner=ok).status == "missing_script"


def test_builtin_mock_extractive_qa_writes_contract_summary(tmp_path):
    step = {s.name: s for s in ra.load_steps(_cfg(tmp_path), mock=True)}["extractive_qa"]
    step = ra.Step(**{**step.__dict__, "script": tmp_path / "khong_co.py", "builtin_mock": "extractive_qa"})
    result = ra.run_step(step, runner=_Runner(0))
    assert result.status == "builtin"
    summary = json.loads((step.results_dir / "summary.json").read_text(encoding="utf-8"))
    (name, scores), = summary["models"].items()
    assert set(scores) >= {"overall", "has_ans", "no_ans"} and scores["overall"]["count"] == 6


# ---------------------------------------------------------------- dựng bảng từ kết quả
def _rag_summary(path: Path, k_values=(1, 5), with_nli=True):
    metrics = {}
    for k in k_values:
        for i, system in enumerate(("extractive", "zero_shot", "qlora")):
            for scope in ("overall", "wiki", "law"):
                base = f"k{k}/{system}/{scope}"
                metrics.update({f"{base}/answer_containment": 0.5 + 0.1 * i, f"{base}/f1_has_answer": 0.4 + 0.1 * i,
                                f"{base}/false_answer_rate": 0.8 - 0.3 * i, f"{base}/false_abstention_rate": 0.05 * i,
                                f"{base}/invalid_citation_rate": 0.01 * i, f"{base}/citation_precision": 0.7,
                                f"{base}/citation_recall": 0.6, f"{base}/n": 10, f"{base}/n_no_answer": 4})
                if with_nli and k == k_values[-1]:
                    metrics[f"{base}/faithfulness"] = 0.9
                if scope != "overall":
                    metrics.update({f"{base}/n_gold_hit": 8, f"{base}/n_gold_miss": 2,
                                    f"{base}/false_abstention_gold_hit": 0.1 * i,
                                    f"{base}/abstention_gold_miss": 0.25 + 0.25 * i})
            metrics.update({f"k{k}/{system}/latency/mean_sec": 1.0 + i, f"k{k}/{system}/latency/p95_sec": 2.0 + i,
                            f"k{k}/{system}/latency/meets_target": 1.0})
        metrics[f"k{k}/retrieval/wiki/gold_in_context"] = 0.7
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps(
        {"mock": False, "systems": ["extractive", "zero_shot", "qlora"], "k_values": list(k_values),
         "main_k": k_values[-1], "metrics": metrics, "warnings": ["cảnh báo thử"]}, ensure_ascii=False),
        encoding="utf-8")


def test_rag_comparison_table_uses_main_k(tmp_path):
    _rag_summary(tmp_path / "rag")
    tables = ra.build_rag_tables(tmp_path / "rag")
    rows, columns = tables["rag_comparison"].rows, tables["rag_comparison"].columns
    assert [r["Hệ thống"] for r in rows] == ["Extractive RAG", "Qwen3-4B zero-shot", "Qwen3-4B + QLoRA"]
    qlora = rows[2]
    assert qlora["Chứa đáp án (wiki)"] == pytest.approx(0.7) and qlora["Trả lời bừa (wiki)"] == pytest.approx(0.2)
    assert qlora["Latency TB (s)"] == 3.0 and "Faithfulness" in columns
    assert tables["rag_comparison"].notes == ["cảnh báo thử"]


def test_abstention_table_splits_by_gold_in_context(tmp_path):
    _rag_summary(tmp_path / "rag")
    table = ra.build_rag_tables(tmp_path / "rag")["rag_abstention"]
    assert len(table.rows) == 6                                   # 3 hệ thống x 2 miền
    qlora_law = next(r for r in table.rows if r["Hệ thống"] == "Qwen3-4B + QLoRA" and r["Miền"] == "law")
    assert qlora_law["Có đoạn vàng"] == 8 and qlora_law["Trượt đoạn vàng"] == 2
    assert qlora_law["Từ chối khi có đoạn vàng"] == pytest.approx(0.2)
    assert qlora_law["Từ chối khi trượt đoạn vàng"] == pytest.approx(0.75)
    assert table.notes == ["cảnh báo thử"]


def test_abstention_table_skips_scopes_without_split(tmp_path):
    _rag_summary(tmp_path / "rag")
    summary_path = tmp_path / "rag" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["metrics"] = {k: v for k, v in summary["metrics"].items() if "/law/" not in k or "gold" not in k}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    assert {r["Miền"] for r in ra.build_rag_tables(tmp_path / "rag")["rag_abstention"].rows} == {"wiki"}


def test_faithfulness_column_dropped_without_nli(tmp_path):
    _rag_summary(tmp_path / "rag", with_nli=False)
    assert "Faithfulness" not in ra.build_rag_tables(tmp_path / "rag")["rag_comparison"].columns


def test_hallucination_table_has_each_system_and_scope(tmp_path):
    _rag_summary(tmp_path / "rag")
    rows = ra.build_rag_tables(tmp_path / "rag")["hallucination"].rows
    assert len(rows) == 9
    first = rows[0]
    assert (first["Hệ thống"], first["Phạm vi"]) == ("Extractive RAG", "overall")
    assert first["Trả lời bừa"] == pytest.approx(0.8)


def test_k_sweep_table_has_row_per_k_and_system(tmp_path):
    _rag_summary(tmp_path / "ks", k_values=(1, 3, 5, 10), with_nli=False)
    rows = ra.build_k_sweep_table(tmp_path / "ks").rows
    assert [(r["k"], r["Hệ thống"]) for r in rows][:3] == [(1, "Extractive RAG"), (1, "Qwen3-4B zero-shot"),
                                                            (1, "Qwen3-4B + QLoRA")]
    assert len(rows) == 12 and rows[0]["Đoạn đúng trong ngữ cảnh (wiki)"] == pytest.approx(0.7)


def test_extractive_qa_table_from_summary(tmp_path):
    out = tmp_path / "qa"
    out.mkdir()
    g = lambda em, f1, n: {"em": em, "f1": f1, "count": n}  # noqa: E731
    (out / "summary.json").write_text(json.dumps({"models": {
        "qa-xlmr-maxlen384": {"overall": g(0.6, 0.7, 10), "has_ans": g(0.5, 0.65, 6), "no_ans": g(0.75, 0.75, 4),
                              "null_threshold": -1.5}}}), encoding="utf-8")
    row, = ra.build_extractive_qa_table(out).rows
    assert row["Mô hình"] == "qa-xlmr-maxlen384" and row["F1"] == 0.7 and row["NoAns EM"] == 0.75
    assert row["τ_null"] == -1.5


def test_retrieval_tables_copy_duy_outputs(tmp_path):
    out = tmp_path / "ret"
    out.mkdir()
    (out / "retrieval_table.csv").write_text("system,domain,Recall@5\nbm25,wiki,0.5\n", encoding="utf-8")
    (out / "retrieval_table.md").write_text("# Bảng\n| system |\n", encoding="utf-8")
    table = ra.build_retrieval_table(out)
    assert table.rows == [{"system": "bm25", "domain": "wiki", "Recall@5": "0.5"}]
    assert table.markdown_source == out / "retrieval_table.md"


def _label_block(n, counts, n_answered, hall):
    full = {lab: counts.get(lab, 0) for lab in ra.AUDIT_LABEL_COLUMNS}
    return {"n": n, "counts": full, "rates": {k: v / n for k, v in full.items()}, "n_answered": n_answered,
            "hallucination_rate_answered": hall}


def _audit_summary(path, *, partial=False, mock=False):
    zs = _label_block(4, {"grounded": 1, "extrinsic_hallucination": 2, "intrinsic_hallucination": 1}, 4, 0.75)
    ql = _label_block(4, {"grounded": 2, "correct_abstention": 1, "false_abstention": 1}, 2, 0.0)
    summary = {
        "mock": mock, "partial": partial, "n_samples": 8, "n_labeled": 8 if not partial else 6,
        "systems": ["zero_shot", "qlora"], "strata": ["wiki_has_answer", "law"],
        "labels": {"zero_shot": zs, "qlora": ql},
        "labels_by_stratum": {"zero_shot": {"wiki_has_answer": zs, "law": zs},
                              "qlora": {"wiki_has_answer": ql, "law": ql}},
        "agreement": {"n_pairs": 2, "observed": 0.5, "kappa": 1 / 3, "observed_coarse": 1.0, "kappa_coarse": 1.0},
        "disagreements": [{"audit_id": "audit_001", "annotator1": "extrinsic_hallucination",
                           "annotator2": "intrinsic_hallucination"}],
        "auto_abstention": {"n": 8, "agreement": 0.875, "both": 1, "human_only": 1, "auto_only": 0, "neither": 6},
        "faithfulness_by_label": {"grounded": {"n": 3, "mean": 0.6667}, "hallucination": {"n": 3, "mean": 0.2}},
        "errors": ["Người 1: audit_003 chưa có nhãn"] if partial else [],
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


def test_audit_tables_from_summary(tmp_path):
    _audit_summary(tmp_path / "audit")
    tables = ra.build_audit_tables(tmp_path / "audit")
    assert set(tables) == {"audit_labels", "audit_labels_by_stratum", "audit_agreement", "audit_vs_auto"}

    labels = {r["Hệ thống"]: r for r in tables["audit_labels"].rows}
    assert labels["Qwen3-4B zero-shot"]["Ảo giác ngoại lai"] == pytest.approx(0.5)
    assert labels["Qwen3-4B zero-shot"]["Ảo giác / câu đã trả lời"] == pytest.approx(0.75)
    assert labels["Qwen3-4B + QLoRA"]["Số mẫu"] == 4
    assert len(tables["audit_labels_by_stratum"].rows) == 4
    assert {r["Tầng"] for r in tables["audit_labels_by_stratum"].rows} == {"Wiki có đáp án", "Luật"}

    agreement = tables["audit_agreement"].rows
    assert agreement[0]["Số cặp"] == 2 and agreement[0]["Cohen's κ"] == pytest.approx(1 / 3)
    assert agreement[1]["Cohen's κ"] == pytest.approx(1.0)

    auto = tables["audit_vs_auto"].rows
    assert any(r["Giá trị"] == pytest.approx(0.875) for r in auto)
    assert any(r["Giá trị"] == pytest.approx(0.2) and r["Số mẫu"] == 3 for r in auto)
    notes = " ".join(tables["audit_labels"].notes)
    assert "giả lập" not in notes and "CHƯA ĐỦ" not in notes and "người 1" in notes


def test_audit_tables_flag_partial_and_mock(tmp_path):
    _audit_summary(tmp_path / "audit", partial=True, mock=True)
    notes = " ".join(ra.build_audit_tables(tmp_path / "audit")["audit_labels"].notes)
    assert "giả lập" in notes and "6/8" in notes


def test_missing_results_give_none(tmp_path):
    assert ra.build_extractive_qa_table(tmp_path / "khong_co") is None
    assert ra.build_rag_tables(tmp_path / "khong_co") == {}
    assert ra.build_audit_tables(tmp_path / "khong_co") == {}
    assert ra.build_retrieval_table(tmp_path / "khong_co") is None


def test_write_table_csv_markdown_latex(tmp_path):
    table = ra.Table(title="Bảng thử", columns=["Hệ thống", "F1", "Ghi chú"],
                     rows=[{"Hệ thống": "Qwen3-4B + QLoRA", "F1": 0.71234, "Ghi chú": "50% & k_1"},
                           {"Hệ thống": "Extractive RAG", "F1": None, "Ghi chú": ""}])
    paths = ra.write_table(tmp_path, "thu", table, decimals=3)
    rows = _read_csv(paths["csv"])
    assert rows[0]["F1"] == "0.712" and rows[1]["F1"] == ""
    md = paths["md"].read_text(encoding="utf-8")
    assert "| Qwen3-4B + QLoRA | 0.712 |" in md and "| Extractive RAG | – |" in md
    tex = paths["tex"].read_text(encoding="utf-8")
    assert "\\toprule" in tex and "50\\% \\& k\\_1" in tex and "--" in tex
    assert ra._tex_escape("Cohen's κ") == "Cohen's $\\kappa$"


# ---------------------------------------------------------------- CLI
def test_collect_only_builds_tables_without_running(tmp_path, monkeypatch):
    cfg_overrides = [f"output_dir={tmp_path / 'final'}", f"steps.rag.results_dir={tmp_path / 'rag'}",
                     f"steps.rag_ksweep.results_dir={tmp_path / 'ks'}",
                     f"steps.rag.audit_files=[{tmp_path / 'audit.csv'}]",
                     # các bước còn lại trỏ vào thư mục trống, không đọc kết quả thật trong outputs/ của repo
                     *(f"steps.{s}.results_dir={tmp_path / 'empty' / s}"
                       for s in ("retrieval", "retrieval_ablation", "extractive_qa", "human_audit"))]
    _rag_summary(tmp_path / "rag")
    _rag_summary(tmp_path / "ks", k_values=(1, 3), with_nli=False)
    (tmp_path / "audit.csv").write_text("qid,system\nq1,qlora\n", encoding="utf-8")
    runner = _Runner(0)
    monkeypatch.setattr(ra, "DEFAULT_RUNNER", runner)
    code = ra.main(["--collect-only", "--override", *cfg_overrides])
    assert code == 0 and runner.calls == []
    final = tmp_path / "final"
    assert len(_read_csv(final / "rag_comparison.csv")) == 3
    assert (final / "hallucination.tex").is_file() and (final / "rag_k_sweep.md").is_file()
    assert len(_read_csv(final / "rag_abstention.csv")) == 6
    assert (final / "audit" / "audit.csv").is_file()
    index = (final / "README.md").read_text(encoding="utf-8")
    assert "rag_comparison" in index and "chưa có kết quả" in index      # bảng truy hồi/extractive chưa có
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] is False and manifest["tables"]["rag_comparison"]["status"] == "ok"


def test_dry_run_prints_commands_only(tmp_path, monkeypatch, capsys):
    runner = _Runner(0)
    monkeypatch.setattr(ra, "DEFAULT_RUNNER", runner)
    code = ra.main(["--dry-run", "--steps", "rag", "--override", f"output_dir={tmp_path / 'final'}"])
    assert code == 0 and runner.calls == [] and not (tmp_path / "final").exists()
    assert "eval_rag.py" in capsys.readouterr().out


def test_failed_step_returns_1_but_still_writes_index(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "DEFAULT_RUNNER", _Runner(1))
    code = ra.main(["--steps", "rag", "--override", f"output_dir={tmp_path / 'final'}",
                    f"steps.rag.results_dir={tmp_path / 'rag'}"])
    assert code == 1
    manifest = json.loads((tmp_path / "final" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["steps"]["rag"]["status"] == "failed"


def test_unknown_step_is_rejected():
    with pytest.raises(SystemExit):
        ra.main(["--steps", "khong_co"])


def test_mock_end_to_end_runs_real_scripts(tmp_path):
    code = ra.main(["--mock", "--steps", "extractive_qa", "rag", "rag_ksweep", "human_audit",
                    "--override", f"mock_output_dir={tmp_path / 'final_mock'}"])
    assert code == 0
    final = tmp_path / "final_mock"
    assert {r["Hệ thống"] for r in _read_csv(final / "rag_comparison.csv")} == {
        "Extractive RAG", "Qwen3-4B zero-shot", "Qwen3-4B + QLoRA"}
    assert len(_read_csv(final / "rag_k_sweep.csv")) == 12
    assert len(_read_csv(final / "rag_abstention.csv")) == 6
    assert len(_read_csv(final / "extractive_qa.csv")) == 1
    assert len(_read_csv(final / "audit_labels.csv")) == 2 and len(_read_csv(final / "audit_agreement.csv")) == 2
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] is True and manifest["steps"]["extractive_qa"]["status"] == "ok"
    assert "GIẢ LẬP" in (final / "README.md").read_text(encoding="utf-8")
