"""Kiểm thử `scripts/summarize_audit.py` (T081): chuẩn bị tệp chấm tay và tổng hợp kết quả chấm 100 mẫu ảo giác.

Người sở hữu: Hà Huy Hưng
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.runtime import save_jsonl

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("summarize_audit_script", ROOT / "scripts" / "summarize_audit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclass cần module có trong sys.modules
    spec.loader.exec_module(module)
    return module


sa = _load_script()
LONG_TEXT = "Đoạn văn rất dài " * 60 + "KẾT_THÚC_ĐOẠN"


def _sample(audit_id, qid, system, *, domain="wiki", impossible=False, double=False, abstained=False, faith=0.9):
    return {
        "audit_id": audit_id, "system": system, "double_annotated": double, "qid": qid, "domain": domain,
        "is_impossible": impossible, "question": f"Câu hỏi {qid}?",
        "contexts": [{"id": f"{qid}_c1", "title": "Bài A", "text": LONG_TEXT}, {"id": f"{qid}_c2", "title": "Bài B", "text": "Ngắn."}],
        "predicted_answer": "Không tìm thấy thông tin trong tài liệu." if abstained else f"Đáp án {qid} [1].",
        "raw_citations": [] if abstained else [1], "valid_cited_ids": [] if abstained else [f"{qid}_c1"],
        "auto_is_abstained": abstained, "auto_faithfulness_score": None if abstained else faith,
        "human_grounding_label": None, "human_notes": "",
    }


def _samples():
    """4 câu × 2 hệ thống; câu q1 được hai người chấm."""
    out = []
    specs = [("q1", "wiki", False), ("q2", "wiki", False), ("q3", "wiki", True), ("q4", "law", False)]
    i = 0
    for qid, domain, impossible in specs:
        for system in ("zero_shot", "qlora"):
            i += 1
            out.append(_sample(f"audit_{i:03d}", qid, system, domain=domain, impossible=impossible, double=qid == "q1",
                               abstained=(qid == "q3" and system == "qlora"), faith=0.9 if system == "qlora" else 0.2))
    return out


# Nhãn người 1 theo audit_id (thứ tự trong _samples: q1 zs, q1 ql, q2 zs, q2 ql, q3 zs, q3 ql, q4 zs, q4 ql)
LABELS_1 = {
    "audit_001": "extrinsic_hallucination", "audit_002": "grounded",
    "audit_003": "intrinsic_hallucination", "audit_004": "grounded",
    "audit_005": "extrinsic_hallucination", "audit_006": "correct_abstention",
    "audit_007": "grounded", "audit_008": "false_abstention",
}


def _rows(labels):
    return [{"audit_id": a, "label": label, "notes": ""} for a, label in labels.items()]


def _ann2(labels):
    return _rows({a: labels[a] for a in ("audit_001", "audit_002")})


# ---------------------------------------------------------------- Cohen's kappa
def test_cohen_kappa_known_values():
    assert sa.cohen_kappa(["g", "g", "h", "h"], ["g", "h", "h", "h"]) == pytest.approx(0.5)
    assert sa.cohen_kappa(["g", "h", "a"], ["g", "h", "a"]) == pytest.approx(1.0)
    # p_o = 0, p_e = 0.5 -> kappa = -1
    assert sa.cohen_kappa(["g", "h"], ["h", "g"]) == pytest.approx(-1.0)
    assert sa.cohen_kappa(["g", "g"], ["g", "g"]) is None      # chỉ một nhãn: không xác định
    assert sa.cohen_kappa([], []) is None


# ---------------------------------------------------------------- prepare
def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_prepare_writes_blind_files_with_full_contexts(tmp_path):
    samples = _samples()
    paths = sa.prepare_annotation_files(samples, tmp_path)
    rows1, rows2 = _read_csv(paths["annotator1"]), _read_csv(paths["annotator2"])

    assert list(rows1[0]) == list(sa.ANNOTATION_COLUMNS)
    for hidden in ("system", "qid", "is_impossible", "double_annotated", "auto_is_abstained", "auto_faithfulness_score"):
        assert hidden not in rows1[0]
    assert [r["audit_id"] for r in rows1] == [s["audit_id"] for s in samples]
    assert all(r["human_grounding_label"] == "" for r in rows1)
    assert "KẾT_THÚC_ĐOẠN" in rows1[0]["contexts"] and "[2] Bài B" in rows1[0]["contexts"]   # không cắt đoạn văn

    assert [r["audit_id"] for r in rows2] == ["audit_001", "audit_002"]     # chỉ mẫu hai người chấm
    guide = paths["guide"].read_text(encoding="utf-8")
    for label in sa.HUMAN_LABELS:
        assert label in guide


def test_prepare_refuses_to_overwrite_existing_files(tmp_path):
    sa.prepare_annotation_files(_samples(), tmp_path)
    with pytest.raises(FileExistsError):
        sa.prepare_annotation_files(_samples(), tmp_path)
    sa.prepare_annotation_files(_samples(), tmp_path, force=True)


# ---------------------------------------------------------------- đọc tệp đã chấm
def test_read_annotations_normalizes_labels_and_accepts_semicolon_and_non_utf8(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes("audit_id;domain;human_grounding_label;human_notes\r\naudit_001;wiki; Grounded ;ghi chú é\r\n"
                  .encode("cp1252"))
    rows = sa.read_annotations(p)
    assert rows == [{"audit_id": "audit_001", "label": "grounded", "notes": "ghi chú é"}]


def test_read_annotations_requires_columns(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("audit_id,nhan\naudit_001,grounded\n", encoding="utf-8")
    with pytest.raises(ValueError, match="human_grounding_label"):
        sa.read_annotations(p)


# ---------------------------------------------------------------- tổng hợp
def test_label_rates_per_system_and_hallucination_rate_among_answers():
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), _ann2(LABELS_1))
    zs, ql = s["labels"]["zero_shot"], s["labels"]["qlora"]
    assert zs["n"] == ql["n"] == 4
    assert zs["counts"]["extrinsic_hallucination"] == 2 and zs["counts"]["intrinsic_hallucination"] == 1
    assert zs["rates"]["grounded"] == pytest.approx(0.25)
    # zero-shot: 4 câu trả lời, 3 ảo giác; QLoRA: 2 câu trả lời (2 từ chối), 0 ảo giác
    assert zs["n_answered"] == 4 and zs["hallucination_rate_answered"] == pytest.approx(0.75)
    assert ql["n_answered"] == 2 and ql["hallucination_rate_answered"] == pytest.approx(0.0)
    assert list(s["labels"]) == ["zero_shot", "qlora"]
    assert s["n_samples"] == s["n_labeled"] == 8 and s["partial"] is False


def test_label_rates_by_stratum():
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), _ann2(LABELS_1))
    by = s["labels_by_stratum"]["qlora"]
    assert set(by) == {"wiki_has_answer", "wiki_no_answer", "law"}
    assert by["wiki_no_answer"]["counts"]["correct_abstention"] == 1
    assert by["law"]["counts"]["false_abstention"] == 1
    assert by["wiki_has_answer"]["n"] == 2


def test_agreement_kappa_and_disagreements():
    ann2 = _rows({"audit_001": "intrinsic_hallucination", "audit_002": "grounded"})
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), ann2)
    ag = s["agreement"]
    assert ag["n_pairs"] == 2 and ag["observed"] == pytest.approx(0.5)
    # 5 nhãn: A = [extrinsic, grounded], B = [intrinsic, grounded] -> p_e = 0.5*0 + 0.5*0.5 = 0.25 -> (0.5-0.25)/0.75
    assert ag["kappa"] == pytest.approx(1 / 3)
    # 3 nhóm: hai loại ảo giác gộp lại -> đồng ý hoàn toàn
    assert ag["observed_coarse"] == pytest.approx(1.0) and ag["kappa_coarse"] == pytest.approx(1.0)
    assert s["disagreements"] == [{"audit_id": "audit_001", "annotator1": "extrinsic_hallucination",
                                   "annotator2": "intrinsic_hallucination", "final": "extrinsic_hallucination"}]


def test_reconciled_labels_change_rates_but_not_agreement():
    """Nhãn thống nhất sau khi chấm chỉ dùng cho bảng tỉ lệ; kappa vẫn đo trên nhãn chấm độc lập."""
    ann2 = _rows({"audit_001": "intrinsic_hallucination", "audit_002": "grounded"})
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), ann2,
                           reconciled=_rows({"audit_001": "intrinsic_hallucination"}))
    # zero_shot: audit_001 đổi extrinsic -> intrinsic; audit_003 vốn intrinsic
    assert s["labels"]["zero_shot"]["counts"]["intrinsic_hallucination"] == 2
    assert s["labels"]["zero_shot"]["counts"]["extrinsic_hallucination"] == 1
    ag = s["agreement"]
    assert ag["observed"] == pytest.approx(0.5) and ag["kappa"] == pytest.approx(1 / 3)
    assert s["disagreements"] == [{"audit_id": "audit_001", "annotator1": "extrinsic_hallucination",
                                   "annotator2": "intrinsic_hallucination", "final": "intrinsic_hallucination"}]
    assert s["n_reconciled"] == 1


def test_reconciled_without_file_keeps_annotator1_labels():
    ann2 = _rows({"audit_001": "intrinsic_hallucination", "audit_002": "grounded"})
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), ann2)
    assert s["disagreements"][0]["final"] == "extrinsic_hallucination"
    assert s["n_reconciled"] == 0


def test_reconciled_rejects_unknown_ids_and_bad_labels():
    ann2 = _rows({"audit_001": "intrinsic_hallucination", "audit_002": "grounded"})
    bad = _rows({"audit_002": "grounded", "audit_001": "sai_nhan"})   # audit_002 hai người đã khớp
    with pytest.raises(sa.AuditValidationError) as err:
        sa.summarize_audit(_samples(), _rows(LABELS_1), ann2, reconciled=bad)
    text = "\n".join(err.value.errors)
    assert "audit_002" in text and "sai_nhan" in text


def test_human_vs_automatic_metrics():
    s = sa.summarize_audit(_samples(), _rows(LABELS_1), _ann2(LABELS_1))
    ab = s["auto_abstention"]
    # máy từ chối duy nhất audit_006 (đúng); người còn chấm audit_008 là từ chối nhầm -> máy bỏ sót
    assert (ab["both"], ab["human_only"], ab["auto_only"], ab["neither"]) == (1, 1, 0, 6)
    assert ab["agreement"] == pytest.approx(7 / 8)
    faith = s["faithfulness_by_label"]
    # grounded: audit_002 (0.9), audit_004 (0.9), audit_007 (0.2); ảo giác: audit_001, 003, 005 (đều 0.2)
    assert faith["grounded"]["n"] == 3 and faith["grounded"]["mean"] == pytest.approx((0.9 + 0.9 + 0.2) / 3)
    assert faith["hallucination"]["n"] == 3 and faith["hallucination"]["mean"] == pytest.approx(0.2)


def test_validation_errors_and_partial_mode():
    labels = dict(LABELS_1, audit_003="", audit_004="sai_nhan")
    rows = _rows(labels) + [{"audit_id": "audit_999", "label": "grounded", "notes": ""}]
    rows = [r for r in rows if r["audit_id"] != "audit_008"]             # thiếu một dòng
    with pytest.raises(sa.AuditValidationError) as err:
        sa.summarize_audit(_samples(), rows, _rows({"audit_001": "grounded"}))
    text = "\n".join(err.value.errors)
    for needle in ("audit_003", "audit_004", "sai_nhan", "audit_999", "audit_008", "audit_002"):
        assert needle in text

    s = sa.summarize_audit(_samples(), rows, _rows({"audit_001": "grounded"}), partial=True)
    assert s["partial"] is True and s["n_labeled"] == 5 and s["errors"]
    assert s["agreement"]["n_pairs"] == 1


def test_duplicate_audit_id_is_an_error():
    rows = _rows(LABELS_1) + [{"audit_id": "audit_001", "label": "grounded", "notes": ""}]
    with pytest.raises(sa.AuditValidationError, match="audit_001"):
        sa.summarize_audit(_samples(), rows, _ann2(LABELS_1))


# ---------------------------------------------------------------- CLI
def _fill(path, labels):
    rows = _read_csv(path)
    for r in rows:
        r["human_grounding_label"] = labels[r["audit_id"]]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_cli_prepare_then_summarize(tmp_path, capsys):
    audit = tmp_path / "audit.jsonl"
    save_jsonl(audit, _samples())
    ann_dir, out = tmp_path / "annotations", tmp_path / "summary"
    assert sa.main(["prepare", "--audit", str(audit), "--annotation-dir", str(ann_dir)]) == 0

    common = ["summarize", "--audit", str(audit), "--annotation-dir", str(ann_dir), "--output-dir", str(out)]
    assert sa.main(common) == 1                                   # chưa chấm: báo lỗi, không ghi kết quả
    assert not (out / "summary.json").exists()
    assert "audit_001" in capsys.readouterr().out

    _fill(ann_dir / sa.ANNOTATOR_FILES[0], LABELS_1)
    _fill(ann_dir / sa.ANNOTATOR_FILES[1], {"audit_001": "intrinsic_hallucination", "audit_002": "grounded"})
    assert sa.main(common) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mock"] is False and summary["agreement"]["n_pairs"] == 2
    assert _read_csv(out / "disagreements.csv")[0]["audit_id"] == "audit_001"

    # Thống nhất mẫu lệch trong tệp riêng: tệp của người 1 giữ nguyên, kappa không đổi
    with (ann_dir / sa.RECONCILED_FILE).open("w", encoding="utf-8-sig", newline="") as f:
        f.write("audit_id,human_grounding_label,human_notes\naudit_001,intrinsic_hallucination,thống nhất\n")
    assert sa.main(common) == 0
    after = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert after["agreement"] == summary["agreement"]
    assert after["labels"]["zero_shot"]["counts"]["intrinsic_hallucination"] == 2
    assert _read_csv(out / "disagreements.csv")[0]["final"] == "intrinsic_hallucination"


def test_cli_mock_summary(tmp_path):
    out = tmp_path / "mock"
    assert sa.main(["summarize", "--mock", "--output-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mock"] is True and summary["n_samples"] == 100 and summary["n_labeled"] == 100
    assert summary["agreement"]["n_pairs"] == 30
    assert set(summary["labels"]) == {"zero_shot", "qlora"}
    assert set(summary["labels_by_stratum"]["qlora"]) == {"wiki_has_answer", "wiki_no_answer", "law"}


# ---------------------------------------------------------------- trang HTML chấm tay
import re as _re
import shutil as _shutil
import subprocess as _subprocess


def _embedded(html_path):
    html = Path(html_path).read_text(encoding="utf-8")
    m = _re.search(r'<script type="application/json" id="audit-data">(.*?)</script>', html, _re.S)
    assert m, "thiếu khối dữ liệu"
    return html, json.loads(m.group(1))


def test_split_contexts_round_trips_prepare_format():
    contexts = [{"title": "Bài A", "text": "Dòng 1.\nDòng 2 [3] vẫn thuộc đoạn 1."}, {"title": "Luật: Điều 5", "text": "Nội dung."}]
    raw = sa._contexts_text(contexts)
    parts = sa.split_contexts(raw)
    assert parts == [{"n": 1, "title": "Bài A", "text": "Dòng 1.\nDòng 2 [3] vẫn thuộc đoạn 1."},
                     {"n": 2, "title": "Luật", "text": "Điều 5: Nội dung."}]
    assert sa.split_contexts("") == []


def test_html_embeds_blind_rows_and_existing_labels(tmp_path):
    samples = _samples()
    samples[0]["contexts"][1]["text"] = "Có thẻ </script><b>x</b> trong đoạn."
    paths = sa.prepare_annotation_files(samples, tmp_path)
    _fill(paths["annotator1"], {**{a: "" for a in LABELS_1}, "audit_002": "grounded"})

    out = sa.write_annotation_html(paths["annotator1"])
    assert out == paths["annotator1"].with_suffix(".html")
    html, data = _embedded(out)
    assert data["file"] == sa.ANNOTATOR_FILES[0]
    assert data["columns"] == list(sa.ANNOTATION_COLUMNS)
    assert [lab["id"] for lab in data["labels"]] == list(sa.HUMAN_LABELS)
    rows = data["rows"]
    assert [r["audit_id"] for r in rows] == [s["audit_id"] for s in samples]
    assert rows[1]["label"] == "grounded" and rows[0]["label"] == ""
    assert [c["n"] for c in rows[0]["contexts"]] == [1, 2]
    assert rows[0]["contexts"][1]["text"].startswith("Có thẻ </script>")
    assert rows[0]["contexts_raw"] == _read_csv(paths["annotator1"])[0]["contexts"]
    # chỉ một thẻ đóng </script> cho mỗi khối script: dữ liệu không phá được trang
    assert html.count("</script>") == html.count("<script")
    for hidden in ("zero_shot", "qlora", "q1_c1", "is_impossible", "auto_faithfulness"):
        assert hidden not in html


def test_prepare_and_cli_html_write_pages(tmp_path):
    paths = sa.prepare_annotation_files(_samples(), tmp_path)
    assert paths["annotator1"].with_suffix(".html").is_file()
    assert paths["annotator2"].with_suffix(".html").is_file()

    paths["annotator1"].with_suffix(".html").unlink()
    _fill(paths["annotator1"], LABELS_1)
    assert sa.main(["html", "--annotation-dir", str(tmp_path)]) == 0
    _, data = _embedded(paths["annotator1"].with_suffix(".html"))
    assert {r["audit_id"]: r["label"] for r in data["rows"]} == LABELS_1


@pytest.mark.skipif(_shutil.which("node") is None, reason="cần Node.js để chạy phần JavaScript của trang")
def test_html_csv_export_round_trips_through_read_annotations(tmp_path):
    samples = _samples()
    samples[0]["predicted_answer"] = 'Có "ngoặc kép", dấu phẩy;\nvà xuống dòng [1].'
    paths = sa.prepare_annotation_files(samples, tmp_path)
    html, data = _embedded(paths["annotator1"].with_suffix(".html"))
    lib = _re.search(r'<script id="audit-lib">(.*?)</script>', html, _re.S).group(1)
    harness = tmp_path / "harness.js"
    out_csv = tmp_path / "exported.csv"
    harness.write_text(lib + """
const fs = require('fs');
const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const state = {};
data.rows.forEach((r, i) => { state[r.audit_id] = {label: i % 2 ? 'grounded' : 'false_abstention', notes: 'ghi chú, "x"\\nhai dòng', t: 1}; });
fs.writeFileSync(process.argv[3], buildCsv(data, state), 'utf8');
""", encoding="utf-8")
    data_json = tmp_path / "data.json"
    data_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    _subprocess.run(["node", str(harness), str(data_json), str(out_csv)], check=True)

    raw = out_csv.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                       # BOM để Excel đọc đúng tiếng Việt
    got = sa.read_annotations(out_csv)
    assert [r["audit_id"] for r in got] == [s["audit_id"] for s in samples]
    assert [r["label"] for r in got] == ["false_abstention" if i % 2 == 0 else "grounded" for i in range(len(samples))]
    assert got[0]["notes"] == 'ghi chú, "x"\nhai dòng'
    exported, original = _read_csv(out_csv), _read_csv(paths["annotator1"])
    for e, o in zip(exported, original):                           # các cột khác giữ nguyên từng ký tự
        assert {k: e[k] for k in ("audit_id", "domain", "question", "contexts", "predicted_answer")} == \
               {k: o[k] for k in ("audit_id", "domain", "question", "contexts", "predicted_answer")}
