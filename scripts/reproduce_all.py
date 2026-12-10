"""Tái tạo toàn bộ bảng kết quả báo cáo cuối vào `outputs/final_tables/` (T053).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo:

    python scripts/reproduce_all.py --mock               # thử toàn luồng bằng giả lập (không GPU, không dữ liệu thật)
    python scripts/reproduce_all.py                      # chạy thật mọi bước
    python scripts/reproduce_all.py --steps rag rag_ksweep
    python scripts/reproduce_all.py --collect-only       # chỉ dựng bảng từ kết quả đã có (vd. chép từ Kaggle về)
    python scripts/reproduce_all.py --dry-run            # in các lệnh sẽ chạy

Luồng:

1. Đọc `configs/reproduce.yaml`: mỗi bước là một script đánh giá có sẵn kèm tham số và thư mục kết quả. Bản giả lập
   dùng `mock_args` và ghi vào `mock_output_dir`, không chạm vào kết quả thật.
2. Chạy lần lượt từng bước bằng tiến trình con (cùng trình thông dịch Python). Bước lỗi được ghi lại rồi chạy tiếp
   các bước sau; script chưa có (vd. `eval_qa.py` trước T038) được đánh dấu "thiếu script". Ở chế độ giả lập, bước
   có `mock_builtin` tự sinh kết quả giả lập đúng định dạng để thử được phần dựng bảng.
3. Dựng bảng từ kết quả của mỗi bước, ghi `<bảng>.csv` (mở được bằng Excel), `.md` và `.tex` (booktabs, chép vào báo
   cáo ACL), chép 100 mẫu chấm tay vào `audit/`, rồi ghi `README.md` (mục lục, trạng thái) và `manifest.json`.

Các bảng: `retrieval` (Recall@k, MRR@10 theo miền), `retrieval_ablation`, `extractive_qa` (EM/F1 HasAns/NoAns/
Overall), `rag_comparison` (ba hệ thống ở k chính), `hallucination` (trả lời bừa, từ chối nhầm, trích dẫn sai,
faithfulness theo miền), `rag_abstention` (từ chối trên câu có đáp án, tách theo việc ngữ cảnh có đoạn được gán
nhãn hay không), `rag_k_sweep` (theo k), và từ kết quả chấm tay (`scripts/summarize_audit.py`):
`audit_labels`, `audit_labels_by_stratum` (tỉ lệ nhãn người chấm), `audit_agreement` (Cohen's kappa),
`audit_vs_auto` (nhãn người so với chỉ số tự động).

Trả về mã 1 nếu có bước chạy lỗi (bảng của các bước khác vẫn được ghi).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime import load_config, set_seed  # noqa: E402

SYSTEM_NAMES = {"extractive": "Extractive RAG", "zero_shot": "Qwen3-4B zero-shot", "qlora": "Qwen3-4B + QLoRA"}
STATUS_TEXT = {"ok": "đã chạy", "builtin": "giả lập dựng sẵn", "reused": "dùng lại kết quả bước khác",
               "missing_script": "thiếu script", "failed": "lỗi", "not_run": "không chạy (dùng kết quả có sẵn)"}
DEFAULT_RUNNER: Callable[..., Any] = subprocess.run
AUDIT_LABEL_COLUMNS = {"grounded": "Có căn cứ", "intrinsic_hallucination": "Ảo giác nội tại",
                       "extrinsic_hallucination": "Ảo giác ngoại lai", "correct_abstention": "Từ chối đúng",
                       "false_abstention": "Từ chối nhầm"}
AUDIT_STRATA = {"wiki_has_answer": "Wiki có đáp án", "wiki_no_answer": "Wiki không đáp án", "law": "Luật"}


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _rel(path: Path) -> str:
    """Đường dẫn tương đối theo gốc repo (dấu /) để hiển thị; ngoài repo thì giữ nguyên."""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


# ---------------------------------------------------------------- các bước
@dataclass
class Step:
    name: str
    title: str
    task: str
    script: Path
    args: list[str] | None          # None: không chạy, dùng lại kết quả của bước khác
    results_dir: Path
    audit_files: list[Path] = field(default_factory=list)
    builtin_mock: str | None = None


@dataclass
class StepResult:
    status: str
    detail: str = ""


def load_steps(config: Mapping[str, Any], *, mock: bool) -> list[Step]:
    """Các bước theo thứ tự trong config, đã thay `{results_dir}`, `{mock_output_dir}`."""
    mock_out = str(_resolve(config["mock_output_dir"]))
    steps = []
    for name, s in config["steps"].items():
        results_dir = _resolve(str(s["mock_results_dir" if mock else "results_dir"]).format(mock_output_dir=mock_out))
        values = {"results_dir": str(results_dir), "mock_output_dir": mock_out}
        raw_args = s.get("mock_args") if mock else s.get("args")
        audit = s.get("mock_audit_files" if mock else "audit_files") or []
        steps.append(Step(
            name=name, title=str(s["title"]), task=str(s["task"]), script=_resolve(s["script"]),
            args=None if raw_args is None else [str(a).format(**values) for a in raw_args],
            results_dir=results_dir, audit_files=[_resolve(str(a).format(**values)) for a in audit],
            builtin_mock=s.get("mock_builtin") if mock else None,
        ))
    return steps


def step_command(step: Step) -> list[str]:
    return [sys.executable, str(step.script), *(step.args or [])]


def run_step(step: Step, *, runner: Callable[..., Any] | None = None) -> StepResult:
    """Chạy một bước; không ném lỗi, trạng thái nằm trong kết quả."""
    if step.args is None:
        return StepResult("reused")
    if not step.script.is_file():
        if step.builtin_mock:
            BUILTIN_MOCKS[step.builtin_mock](step.results_dir)
            return StepResult("builtin", f"chưa có {step.script.name}, dùng kết quả giả lập dựng sẵn")
        return StepResult("missing_script", f"chưa có {_rel(step.script)}")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    done = (runner or DEFAULT_RUNNER)(step_command(step), cwd=str(ROOT), env=env)
    if done.returncode != 0:
        return StepResult("failed", f"mã thoát {done.returncode}")
    return StepResult("ok")


def _mock_extractive_qa(results_dir: Path) -> None:
    """Kết quả Extractive QA giả lập: `MockExtractiveReader` đọc đoạn đúng của các câu ViQuAD giả lập."""
    from src.evaluation.hallucination_metrics import detect_semantic_abstention
    from src.evaluation.qa_metrics import evaluate_qa
    from src.runtime import load_jsonl
    from tests.mocks import MockExtractiveReader, load_mock_corpus

    corpus = load_mock_corpus()
    samples = load_jsonl(ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl")
    reader = MockExtractiveReader()
    predictions = {}
    for s in samples:
        contexts = [corpus[cid] for cid in s["positive_ids"] if cid in corpus]
        out = reader.answer(s["question"], contexts)
        predictions[s["qid"]] = "" if detect_semantic_abstention(out["answer"], out["cited_ids"]) else out["answer"]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps(
        {"mock": True, "models": {"mock-extractive (giả lập)": evaluate_qa(predictions, samples)}},
        ensure_ascii=False, indent=1), encoding="utf-8")


BUILTIN_MOCKS: dict[str, Callable[[Path], None]] = {"extractive_qa": _mock_extractive_qa}


# ---------------------------------------------------------------- bảng
@dataclass
class Table:
    title: str
    columns: list[str]
    rows: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)
    markdown_source: Path | None = None     # bảng có sẵn Markdown đầy đủ hơn (vd. của eval_retrieval.py) thì chép


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def build_retrieval_table(results_dir: Path, title: str = "Truy hồi đa miền") -> Table | None:
    """Chép bảng của `scripts/eval_retrieval.py` (Nguyễn Bảo Duy): `retrieval_table.csv` và `.md`."""
    csv_path = results_dir / "retrieval_table.csv"
    if not csv_path.is_file():
        return None
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    md = results_dir / "retrieval_table.md"
    return Table(title, columns, rows, markdown_source=md if md.is_file() else None)


def build_extractive_qa_table(results_dir: Path) -> Table | None:
    """`summary.json` của `scripts/eval_qa.py`: `{"models": {tên: {"overall"|"has_ans"|"no_ans": {em, f1, count},
    "null_threshold": τ}}}`."""
    summary = _read_json(results_dir / "summary.json")
    if summary is None:
        return None
    columns = ["Mô hình", "EM", "F1", "HasAns EM", "HasAns F1", "NoAns EM", "NoAns F1", "Số câu", "τ_null"]
    rows = []
    for name, s in summary["models"].items():
        rows.append({"Mô hình": name, "EM": s["overall"]["em"], "F1": s["overall"]["f1"],
                     "HasAns EM": s["has_ans"]["em"], "HasAns F1": s["has_ans"]["f1"],
                     "NoAns EM": s["no_ans"]["em"], "NoAns F1": s["no_ans"]["f1"],
                     "Số câu": s["overall"]["count"], "τ_null": s.get("null_threshold")})
    notes = ["Kết quả giả lập, không phải số thật."] if summary.get("mock") else []
    return Table("Extractive QA trên UIT-ViQuAD 2.0", columns, rows, notes)


def _systems(summary: Mapping[str, Any]) -> list[str]:
    return [s for s in summary.get("systems", SYSTEM_NAMES) if s in SYSTEM_NAMES]


def build_rag_tables(results_dir: Path) -> dict[str, Table]:
    """Bảng so sánh ba hệ thống, bảng ảo giác và bảng từ chối theo đoạn vàng ở k chính, từ `summary.json` của
    `scripts/eval_rag.py`."""
    summary = _read_json(results_dir / "summary.json")
    if summary is None:
        return {}
    m, k = summary["metrics"], int(summary["main_k"])
    systems = _systems(summary)
    has_nli = any(f"k{k}/{s}/overall/faithfulness" in m for s in systems)
    get = lambda s, key: m.get(f"k{k}/{s}/{key}")  # noqa: E731

    columns = ["Hệ thống", "Chứa đáp án (wiki)", "F1 có đáp án (wiki)", "Trả lời bừa (wiki)",
               "Citation P (law)", "Citation R (law)", "Từ chối nhầm", "Trích dẫn sai"]
    columns += ["Faithfulness"] if has_nli else []
    columns += ["Latency TB (s)", "Latency p95 (s)", "Đạt < 15 s"]
    comparison = []
    for s in systems:
        row = {"Hệ thống": SYSTEM_NAMES[s], "Chứa đáp án (wiki)": get(s, "wiki/answer_containment"),
               "F1 có đáp án (wiki)": get(s, "wiki/f1_has_answer"), "Trả lời bừa (wiki)": get(s, "wiki/false_answer_rate"),
               "Citation P (law)": get(s, "law/citation_precision"), "Citation R (law)": get(s, "law/citation_recall"),
               "Từ chối nhầm": get(s, "overall/false_abstention_rate"),
               "Trích dẫn sai": get(s, "overall/invalid_citation_rate"),
               "Latency TB (s)": get(s, "latency/mean_sec"), "Latency p95 (s)": get(s, "latency/p95_sec"),
               "Đạt < 15 s": get(s, "latency/meets_target")}
        if has_nli:
            row["Faithfulness"] = get(s, "overall/faithfulness")
        comparison.append(row)

    h_columns = ["Hệ thống", "Phạm vi", "Số câu", "Số câu không đáp án", "Trả lời bừa", "Từ chối nhầm", "Trích dẫn sai"]
    h_columns += ["Faithfulness"] if has_nli else []
    hallucination = []
    for s in systems:
        for scope in ("overall", "wiki", "law"):
            if get(s, f"{scope}/n") is None:
                continue
            row = {"Hệ thống": SYSTEM_NAMES[s], "Phạm vi": scope, "Số câu": get(s, f"{scope}/n"),
                   "Số câu không đáp án": get(s, f"{scope}/n_no_answer"),
                   "Trả lời bừa": get(s, f"{scope}/false_answer_rate"),
                   "Từ chối nhầm": get(s, f"{scope}/false_abstention_rate"),
                   "Trích dẫn sai": get(s, f"{scope}/invalid_citation_rate")}
            if has_nli:
                row["Faithfulness"] = get(s, f"{scope}/faithfulness")
            hallucination.append(row)

    # Phân tích lỗi: tỉ lệ từ chối trên câu có đáp án, tách theo việc ngữ cảnh có đoạn được gán nhãn hay không
    a_columns = ["Hệ thống", "Miền", "Có đoạn vàng", "Từ chối khi có đoạn vàng", "Trượt đoạn vàng",
                 "Từ chối khi trượt đoạn vàng"]
    abstention = [{"Hệ thống": SYSTEM_NAMES[s], "Miền": scope, "Có đoạn vàng": get(s, f"{scope}/n_gold_hit"),
                   "Từ chối khi có đoạn vàng": get(s, f"{scope}/false_abstention_gold_hit"),
                   "Trượt đoạn vàng": get(s, f"{scope}/n_gold_miss"),
                   "Từ chối khi trượt đoạn vàng": get(s, f"{scope}/abstention_gold_miss")}
                  for s in systems for scope in ("wiki", "law") if get(s, f"{scope}/n_gold_hit") is not None]

    notes = list(summary.get("warnings", []))
    if summary.get("mock"):
        notes.insert(0, "Kết quả giả lập, không phải số thật.")
    tables = {"rag_comparison": Table(f"So sánh ba hệ thống RAG (k = {k})", columns, comparison, notes),
              "hallucination": Table(f"Kiểm định ảo giác (k = {k})", h_columns, hallucination, notes)}
    if abstention:
        tables["rag_abstention"] = Table(f"Từ chối theo việc truy hồi có đoạn vàng (k = {k})", a_columns,
                                         abstention, notes)
    return tables


def build_k_sweep_table(results_dir: Path) -> Table | None:
    summary = _read_json(results_dir / "summary.json")
    if summary is None:
        return None
    m = summary["metrics"]
    columns = ["k", "Hệ thống", "Chứa đáp án", "F1 có đáp án", "Trả lời bừa", "Đoạn đúng trong ngữ cảnh (wiki)",
               "Latency TB (s)"]
    rows = [{"k": k, "Hệ thống": SYSTEM_NAMES[s], "Chứa đáp án": m.get(f"k{k}/{s}/overall/answer_containment"),
             "F1 có đáp án": m.get(f"k{k}/{s}/overall/f1_has_answer"),
             "Trả lời bừa": m.get(f"k{k}/{s}/overall/false_answer_rate"),
             "Đoạn đúng trong ngữ cảnh (wiki)": m.get(f"k{k}/retrieval/wiki/gold_in_context"),
             "Latency TB (s)": m.get(f"k{k}/{s}/latency/mean_sec")}
            for k in summary["k_values"] for s in _systems(summary)]
    notes = ["Kết quả giả lập, không phải số thật."] if summary.get("mock") else []
    return Table("Khảo sát số đoạn k", columns, rows, notes)


def _audit_label_row(stats: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"Số mẫu": stats["n"]}
    row.update({col: stats["rates"].get(label) for label, col in AUDIT_LABEL_COLUMNS.items()})
    row["Ảo giác / câu đã trả lời"] = stats.get("hallucination_rate_answered")
    return row


def build_audit_tables(results_dir: Path) -> dict[str, Table]:
    """Bảng chấm tay từ `summary.json` của `scripts/summarize_audit.py summarize`."""
    summary = _read_json(results_dir / "summary.json")
    if summary is None:
        return {}
    notes = ["Tỉ lệ trên số mẫu người 1 chấm (sau khi hai người thống nhất các mẫu lệch nhau)."]
    if summary.get("partial"):
        notes.insert(0, f"CHƯA ĐỦ: mới chấm {summary['n_labeled']}/{summary['n_samples']} mẫu.")
    if summary.get("mock"):
        notes.insert(0, "Kết quả giả lập, không phải số thật.")
    rate_cols = ["Số mẫu", *AUDIT_LABEL_COLUMNS.values(), "Ảo giác / câu đã trả lời"]
    name = lambda s: SYSTEM_NAMES.get(s, s)  # noqa: E731

    labels = [{"Hệ thống": name(s), **_audit_label_row(st)} for s, st in summary["labels"].items()]
    by_stratum = [{"Hệ thống": name(s), "Tầng": AUDIT_STRATA.get(st, st), **_audit_label_row(stats)}
                  for s, strata in summary["labels_by_stratum"].items() for st, stats in strata.items()]

    ag = summary["agreement"]
    agreement = [
        {"Thang nhãn": "5 nhãn", "Số cặp": ag["n_pairs"], "Tỉ lệ đồng ý": ag["observed"], "Cohen's κ": ag["kappa"]},
        {"Thang nhãn": "3 nhóm (có căn cứ / ảo giác / từ chối)", "Số cặp": ag["n_pairs"],
         "Tỉ lệ đồng ý": ag["observed_coarse"], "Cohen's κ": ag["kappa_coarse"]},
    ]
    ab, faith = summary["auto_abstention"], summary["faithfulness_by_label"]
    vs_auto = [
        {"Đối chiếu": "Từ chối: máy và người cùng kết luận (tỉ lệ)", "Số mẫu": ab["n"], "Giá trị": ab["agreement"]},
        {"Đối chiếu": "Từ chối: người thấy, máy bỏ sót (số mẫu)", "Số mẫu": ab["n"], "Giá trị": ab["human_only"]},
        {"Đối chiếu": "Từ chối: máy báo, người không thấy (số mẫu)", "Số mẫu": ab["n"], "Giá trị": ab["auto_only"]},
        {"Đối chiếu": "Faithfulness TB: câu có căn cứ", "Số mẫu": faith["grounded"]["n"],
         "Giá trị": faith["grounded"]["mean"]},
        {"Đối chiếu": "Faithfulness TB: câu ảo giác", "Số mẫu": faith["hallucination"]["n"],
         "Giá trị": faith["hallucination"]["mean"]},
    ]
    return {
        "audit_labels": Table("Chấm tay: tỉ lệ nhãn theo hệ thống", ["Hệ thống", *rate_cols], labels, notes),
        "audit_labels_by_stratum": Table("Chấm tay: tỉ lệ nhãn theo tầng", ["Hệ thống", "Tầng", *rate_cols],
                                         by_stratum, notes),
        "audit_agreement": Table("Chấm tay: độ đồng thuận giữa hai người chấm",
                                 ["Thang nhãn", "Số cặp", "Tỉ lệ đồng ý", "Cohen's κ"], agreement, notes[:-1]),
        "audit_vs_auto": Table("Chấm tay: đối chiếu nhãn người với chỉ số tự động", ["Đối chiếu", "Số mẫu", "Giá trị"],
                               vs_auto, notes),
    }


# ---------------------------------------------------------------- ghi bảng
def _fmt(value: Any, decimals: int) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _tex_escape(text: str) -> str:
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                 ("$", "\\$"), ("{", "\\{"), ("}", "\\}"), ("τ", "$\\tau$"), ("κ", "$\\kappa$"), ("<", "$<$")):
        text = text.replace(a, b)
    return text


def write_table(out_dir: Path, name: str, table: Table, *, decimals: int) -> dict[str, Path]:
    """Ghi `<name>.csv`, `<name>.md`, `<name>.tex`; ô trống hiện "–" ở Markdown, "--" ở LaTeX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = [[_fmt(row.get(c), decimals) for c in table.columns] for row in table.rows]
    paths = {"csv": out_dir / f"{name}.csv", "md": out_dir / f"{name}.md", "tex": out_dir / f"{name}.tex"}

    with paths["csv"].open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(table.columns)
        writer.writerows(cells)

    if table.markdown_source is not None:
        md = table.markdown_source.read_text(encoding="utf-8")
    else:
        lines = [f"# {table.title}", "", "| " + " | ".join(table.columns) + " |",
                 "|" + "---|" * len(table.columns)]
        lines += ["| " + " | ".join(c or "–" for c in row) + " |" for row in cells]
        lines += [""] + [f"- {n}" for n in table.notes]
        md = "\n".join(lines).rstrip() + "\n"
    paths["md"].write_text(md, encoding="utf-8")

    tex = ["\\begin{table}[t]", "\\centering", "\\small",
           "\\begin{tabular}{" + "l" * min(2, len(table.columns)) + "r" * max(0, len(table.columns) - 2) + "}",
           "\\toprule", " & ".join(_tex_escape(c) for c in table.columns) + " \\\\", "\\midrule"]
    tex += [" & ".join(_tex_escape(c) if c else "--" for c in row) + " \\\\" for row in cells]
    tex += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{_tex_escape(table.title)}}}",
            f"\\label{{tab:{name.replace('_', '-')}}}", "\\end{table}"]
    paths["tex"].write_text("\n".join(tex) + "\n", encoding="utf-8")
    return paths


def collect_tables(steps: Mapping[str, Step]) -> dict[str, tuple[Table | None, str]]:
    """`{tên bảng: (bảng hoặc None, tên bước nguồn)}` cho các bước được chọn."""
    tables: dict[str, tuple[Table | None, str]] = {}
    if "retrieval" in steps:
        tables["retrieval"] = (build_retrieval_table(steps["retrieval"].results_dir, steps["retrieval"].title),
                               "retrieval")
    if "retrieval_ablation" in steps:
        step = steps["retrieval_ablation"]
        tables["retrieval_ablation"] = (build_retrieval_table(step.results_dir, step.title), "retrieval_ablation")
    if "extractive_qa" in steps:
        tables["extractive_qa"] = (build_extractive_qa_table(steps["extractive_qa"].results_dir), "extractive_qa")
    if "rag" in steps:
        built = build_rag_tables(steps["rag"].results_dir)
        for name in ("rag_comparison", "hallucination", "rag_abstention"):
            tables[name] = (built.get(name), "rag")
    if "rag_ksweep" in steps:
        tables["rag_k_sweep"] = (build_k_sweep_table(steps["rag_ksweep"].results_dir), "rag_ksweep")
    if "human_audit" in steps:
        built = build_audit_tables(steps["human_audit"].results_dir)
        for name in ("audit_labels", "audit_labels_by_stratum", "audit_agreement", "audit_vs_auto"):
            tables[name] = (built.get(name), "human_audit")
    return tables


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_index(out_dir: Path, *, mock: bool, steps: Mapping[str, Step], results: Mapping[str, StepResult],
                tables: Mapping[str, tuple[Table | None, str]], audit: list[str]) -> None:
    commit, now = _git_commit(), datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = ["# Bảng kết quả báo cáo cuối", ""]
    if mock:
        lines += ["> **GIẢ LẬP**: số trong thư mục này sinh từ dữ liệu và mô hình giả lập, không dùng cho báo cáo.", ""]
    lines += [f"Tạo lúc {now}, commit `{commit}`, bằng `python scripts/reproduce_all.py{' --mock' if mock else ''}`.",
              "", "## Bảng", "", "| Bảng | Trạng thái | Từ bước | Tệp |", "|---|---|---|---|"]
    manifest_tables = {}
    for name, (table, source) in tables.items():
        status = "ok" if table is not None else "missing"
        files = f"`{name}.csv`, `{name}.md`, `{name}.tex`" if table is not None else ""
        lines.append(f"| {name} | {'có' if table is not None else 'chưa có kết quả'} | {source} | {files} |")
        manifest_tables[name] = {"status": status, "step": source,
                                 "results_dir": _rel(steps[source].results_dir)}
    lines += ["", "## Các bước", "", "| Bước | Task | Trạng thái | Thư mục kết quả |", "|---|---|---|---|"]
    for name, step in steps.items():
        r = results[name]
        detail = f" ({r.detail})" if r.detail else ""
        lines.append(f"| {name}: {step.title} | {step.task} | {STATUS_TEXT[r.status]}{detail} | `{_rel(step.results_dir)}` |")
    if audit:
        lines += ["", "## Mẫu chấm tay", ""] + [f"- `audit/{a}`" for a in audit]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"mock": mock, "git_commit": commit, "created_at": now, "tables": manifest_tables,
                "steps": {n: {"status": r.status, "detail": r.detail, "task": steps[n].task}
                          for n, r in results.items()},
                "audit_files": audit}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None, step_names: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/reproduce.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="Ghi đè config, dạng a.b=value")
    parser.add_argument("--mock", action="store_true", help="Chạy bằng giả lập, ghi vào mock_output_dir")
    parser.add_argument("--steps", nargs="+", choices=list(step_names), help="Chỉ chạy các bước này (mặc định tất cả)")
    parser.add_argument("--collect-only", action="store_true", help="Không chạy script, chỉ dựng bảng từ kết quả có sẵn")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in các lệnh sẽ chạy")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="configs/reproduce.yaml")
    pre.add_argument("--override", nargs="*", default=[])
    known, _ = pre.parse_known_args(argv)
    config = load_config(_resolve(known.config), known.override)
    args = parse_args(argv, list(config["steps"]))
    set_seed(int(config["experiment"]["seed"]))

    all_steps = {s.name: s for s in load_steps(config, mock=args.mock)}
    steps = {n: s for n, s in all_steps.items() if not args.steps or n in args.steps}
    out_dir = _resolve(config["mock_output_dir" if args.mock else "output_dir"])

    if args.dry_run:
        for step in steps.values():
            print(f"[{step.name}] " + (" ".join(step_command(step)) if step.args is not None else "(dùng lại kết quả)"))
        return 0

    results: dict[str, StepResult] = {}
    for name, step in steps.items():
        if args.collect_only:
            results[name] = StepResult("not_run")
            continue
        print(f"[reproduce_all] {name}: {step.title}", flush=True)
        results[name] = run_step(step)
        print(f"[reproduce_all] {name}: {STATUS_TEXT[results[name].status]} {results[name].detail}", flush=True)

    tables = collect_tables(steps)
    decimals = int(config.get("decimals", 3))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (table, _) in tables.items():
        if table is not None:
            write_table(out_dir, name, table, decimals=decimals)

    audit: list[str] = []
    if "rag" in steps:
        for path in steps["rag"].audit_files:
            if path.is_file():
                (out_dir / "audit").mkdir(exist_ok=True)
                shutil.copy2(path, out_dir / "audit" / path.name)
                audit.append(path.name)

    write_index(out_dir, mock=args.mock, steps=steps, results=results, tables=tables, audit=audit)
    missing = [n for n, (t, _) in tables.items() if t is None]
    print(f"[reproduce_all] bảng ở {out_dir}" + (f"; chưa có: {', '.join(missing)}" if missing else ""))
    return 1 if any(r.status == "failed" for r in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
