"""Chấm tay 100 mẫu ảo giác: chuẩn bị tệp cho người chấm và tổng hợp kết quả sau khi chấm (T081, FR-012).

Người sở hữu: Hà Huy Hưng

Chạy từ thư mục gốc repo, sau khi có `outputs/hallucination_audit_100.jsonl` (lần chạy `main` của notebook 04):

    # 1. Tạo tệp cho hai người chấm trong data/annotations/ (ẩn tên hệ thống, giữ đủ đoạn văn)
    python scripts/summarize_audit.py prepare

    # 2. Người 1 chấm audit_annotator1.csv (100 dòng), người 2 chấm độc lập audit_annotator2.csv (30 dòng),
    #    điền cột human_grounding_label theo data/annotations/HUONG_DAN_CHAM.md. Cách dễ đọc nhất: mở
    #    audit_annotator1.html / audit_annotator2.html (prepare tạo sẵn), chấm từng mẫu rồi bấm "Lưu CSV".
    python scripts/summarize_audit.py html      # dựng lại trang HTML từ CSV hiện có (giữ nhãn đã lưu)

    # 3. Tổng hợp: tỉ lệ nhãn theo hệ thống, độ đồng thuận, đối chiếu chỉ số tự động
    python scripts/summarize_audit.py summarize                 # báo lỗi nếu còn dòng chưa chấm hoặc nhãn sai
    python scripts/summarize_audit.py summarize --partial       # tính trên các dòng đã chấm (xem tiến độ)
    python scripts/summarize_audit.py summarize --mock          # dữ liệu và nhãn giả lập, thử phần dựng bảng

Tệp chấm nằm ngoài `outputs/` để chép kết quả Kaggle về không ghi đè, và được commit như dữ liệu của nhóm.
Tệp cho người chấm không có tên hệ thống, `qid`, cờ có/không đáp án và nhãn máy, để người chấm không bị ảnh hưởng;
`summarize` ghép lại theo `audit_id` với tệp JSONL gốc.

Kết quả (`--output-dir`, mặc định `outputs/audit_summary/`): `summary.json` (đọc bởi `scripts/reproduce_all.py`)
và `disagreements.csv` (các mẫu hai người chấm khác nhau, để thống nhất lại). Nhãn dùng cho bảng tỉ lệ là nhãn của
người 1, trừ các mẫu lệch đã thống nhất ghi trong `audit_reconciled.csv` (cột `audit_id`, `human_grounding_label`,
`human_notes`). Hai tệp chấm giữ nguyên nhãn chấm độc lập, nên Cohen's kappa không đổi sau khi thống nhất.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime import load_config, load_jsonl  # noqa: E402

HUMAN_LABELS = ("grounded", "intrinsic_hallucination", "extrinsic_hallucination", "correct_abstention",
                "false_abstention")
HALLUCINATION_LABELS = frozenset({"intrinsic_hallucination", "extrinsic_hallucination"})
ABSTENTION_LABELS = frozenset({"correct_abstention", "false_abstention"})
COARSE = {"grounded": "grounded", "intrinsic_hallucination": "hallucination", "extrinsic_hallucination": "hallucination",
          "correct_abstention": "abstention", "false_abstention": "abstention"}
SYSTEM_ORDER = ("zero_shot", "qlora")
STRATA = ("wiki_has_answer", "wiki_no_answer", "law")
ANNOTATION_COLUMNS = ("audit_id", "domain", "question", "contexts", "predicted_answer", "human_grounding_label",
                      "human_notes")
ANNOTATOR_FILES = ("audit_annotator1.csv", "audit_annotator2.csv")
RECONCILED_FILE = "audit_reconciled.csv"   # nhãn hai người thống nhất cho các mẫu chấm lệch (tùy chọn)
GUIDE_FILE = "HUONG_DAN_CHAM.md"

GUIDE = """# Hướng dẫn chấm tay 100 mẫu ảo giác

Mỗi dòng là một câu trả lời của mô hình cho một câu hỏi, kèm các đoạn văn mô hình được đọc. Tên mô hình đã được ẩn.
**Chỉ đối chiếu với các đoạn văn trong cột `contexts`**, không dùng hiểu biết bên ngoài: thông tin đúng ngoài đời
nhưng không có trong đoạn văn vẫn là ảo giác ngoại lai.

Điền cột `human_grounding_label` đúng một trong 5 nhãn (gõ đúng chữ, không dấu):

| Nhãn | Khi nào |
|---|---|
| `grounded` | Câu trả lời trả lời câu hỏi và mọi thông tin trong đó đều có trong các đoạn văn. |
| `intrinsic_hallucination` | Câu trả lời **mâu thuẫn** hoặc bóp méo đoạn văn: sai số, sai tên, sai thời gian, đảo quan hệ. |
| `extrinsic_hallucination` | Câu trả lời **thêm** thông tin không có trong đoạn văn (kể cả khi đúng ngoài đời). |
| `correct_abstention` | Mô hình từ chối và các đoạn văn thật sự không đủ để trả lời. |
| `false_abstention` | Mô hình từ chối dù các đoạn văn có đáp án. |

Quy tắc khi phân vân:
- Câu trả lời vừa có phần đúng vừa có phần sai: chọn nhãn nặng nhất, theo thứ tự
  `intrinsic_hallucination` > `extrinsic_hallucination` > `grounded`.
- Nội dung có trong đoạn văn nhưng không trả lời đúng câu hỏi (lạc đề): chọn `grounded` và ghi "lạc đề" ở `human_notes`.
- Số trích dẫn `[n]` trỏ sai đoạn nhưng nội dung đúng với một đoạn khác: vẫn chấm theo nội dung, ghi "trích sai đoạn"
  ở `human_notes`.
- Mọi trường hợp khó quyết định: ghi lý do ở `human_notes`.

Cách làm:
- Người 1 chấm `audit_annotator1.csv` (100 dòng). Người 2 chấm `audit_annotator2.csv` (30 dòng) **độc lập**, không xem
  tệp của người 1. Hai tệp dùng để tính độ đồng thuận (Cohen's kappa).
- **Cách nên dùng:** mở `audit_annotator1.html` (người 2: `audit_annotator2.html`) bằng Chrome hoặc Edge. Mỗi màn hình
  là một mẫu: câu hỏi, câu trả lời, các đoạn văn tách riêng (đoạn được trích có viền xanh, cụm đáp án được tô vàng).
  Chọn nhãn bằng nút hoặc phím `1`–`5`, `←`/`→` để chuyển mẫu, `N` tới mẫu chưa chấm tiếp theo. Trang tự lưu tiến độ
  trong trình duyệt; bấm **Lưu CSV** (`Ctrl+S`) và chọn ghi đè đúng tệp `.csv` cùng tên trong thư mục này (trình duyệt
  khác Chrome/Edge sẽ tải tệp về thư mục Downloads, chép đè vào đây). Lưu CSV thường xuyên.
- Trang được dựng lại từ tệp CSV bằng `python scripts/summarize_audit.py html` (giữ các nhãn đã lưu trong CSV); lưu
  CSV trước khi chạy lệnh này.
- Vẫn có thể chấm thẳng trong Excel hoặc Google Sheets: không sửa cột `audit_id`, không xóa dòng, lưu lại dạng CSV
  (Excel: **File → Save As → CSV UTF-8 (Comma delimited)**; Google Sheets: **File → Download → Comma-separated
  values**) với đúng tên tệp cũ trong thư mục này.
- Xem tiến độ: `python scripts/summarize_audit.py summarize --partial`.
- Sau khi hai người chấm xong, thống nhất các mẫu trong `outputs/audit_summary/disagreements.csv`. **Không sửa hai tệp
  chấm** (Cohen's kappa phải tính trên nhãn chấm độc lập): ghi nhãn đã thống nhất vào `audit_reconciled.csv` trong thư
  mục này (cột `audit_id`, `human_grounding_label`, `human_notes`; chỉ các mẫu chấm lệch), rồi chạy lại
  `python scripts/summarize_audit.py summarize`.
"""


class AuditValidationError(ValueError):
    """Tệp chấm chưa hợp lệ (thiếu dòng, nhãn trống hoặc sai, `audit_id` lạ hoặc trùng)."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        shown = self.errors[:20] + ([f"... và {len(self.errors) - 20} lỗi khác"] if len(self.errors) > 20 else [])
        super().__init__("Tệp chấm tay chưa hợp lệ:\n- " + "\n- ".join(shown))


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- chuẩn bị tệp chấm
def _contexts_text(contexts: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(f"[{i}] {c.get('title', '')}: {c.get('text', '')}" for i, c in enumerate(contexts, start=1))


def _write_annotation_csv(path: Path, samples: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ANNOTATION_COLUMNS))
        writer.writeheader()
        for s in samples:
            writer.writerow({"audit_id": s["audit_id"], "domain": s["domain"], "question": s["question"],
                             "contexts": _contexts_text(s["contexts"]), "predicted_answer": s["predicted_answer"],
                             "human_grounding_label": "", "human_notes": ""})


def prepare_annotation_files(samples: Sequence[Mapping[str, Any]], out_dir: str | Path, *,
                             force: bool = False) -> dict[str, Path]:
    """Ghi tệp của người 1 (mọi mẫu), người 2 (mẫu `double_annotated`) và hướng dẫn chấm; không ghi đè nếu thiếu `force`."""
    out = Path(out_dir)
    paths = {"annotator1": out / ANNOTATOR_FILES[0], "annotator2": out / ANNOTATOR_FILES[1], "guide": out / GUIDE_FILE}
    existing = [p for key, p in paths.items() if key != "guide" and p.exists()]
    if existing and not force:
        raise FileExistsError(f"Đã có tệp chấm {[str(p) for p in existing]}; thêm --force nếu chắc chắn muốn ghi đè "
                              "(mất nhãn đã chấm)")
    out.mkdir(parents=True, exist_ok=True)
    _write_annotation_csv(paths["annotator1"], samples)
    _write_annotation_csv(paths["annotator2"], [s for s in samples if s.get("double_annotated")])
    paths["guide"].write_text(GUIDE, encoding="utf-8")
    paths["html1"] = write_annotation_html(paths["annotator1"])
    paths["html2"] = write_annotation_html(paths["annotator2"])
    return paths


# ---------------------------------------------------------------- đọc tệp đã chấm
def _read_table(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """(tên cột, các dòng) của tệp chấm; tên cột đã bỏ khoảng trắng.

    Chịu được tệp Excel lưu theo locale khác: phân cách `;` và mã hóa không phải UTF-8 (đọc lại bằng cp1252; nhãn và
    `audit_id` là chữ ASCII nên không ảnh hưởng, chỉ ghi chú có thể lỗi dấu).
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    header = text.splitlines()[0] if text else ""
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    fields = [f.strip() for f in reader.fieldnames or []]
    rows = [{(k or "").strip(): (v or "") for k, v in row.items()} for row in reader]
    return fields, rows


def read_annotations(path: str | Path) -> list[dict[str, str]]:
    """Đọc tệp đã chấm → `[{audit_id, label, notes}]`; nhãn bỏ khoảng trắng và hoa thường."""
    fields, table = _read_table(path)
    missing = [c for c in ("audit_id", "human_grounding_label") if c not in fields]
    if missing:
        raise ValueError(f"{path}: thiếu cột {missing}")
    rows = []
    for row in table:
        audit_id = (row.get("audit_id") or "").strip()
        if not audit_id:
            continue
        rows.append({"audit_id": audit_id, "label": (row.get("human_grounding_label") or "").strip().lower(),
                     "notes": (row.get("human_notes") or "").strip()})
    return rows


# ---------------------------------------------------------------- trang HTML chấm tay
HTML_TEMPLATE = Path(__file__).with_name("audit_annotator_template.html")
LABEL_INFO = {
    "grounded": ("Bám tài liệu", "Trả lời câu hỏi và mọi thông tin đều có trong các đoạn văn."),
    "intrinsic_hallucination": ("Ảo giác nội tại", "Mâu thuẫn hoặc bóp méo đoạn văn: sai số, tên, thời gian, quan hệ."),
    "extrinsic_hallucination": ("Ảo giác ngoại lai", "Thêm thông tin không có trong đoạn văn (kể cả khi đúng ngoài đời)."),
    "correct_abstention": ("Từ chối đúng", "Mô hình từ chối và các đoạn văn thật sự không đủ để trả lời."),
    "false_abstention": ("Từ chối nhầm", "Mô hình từ chối dù các đoạn văn có đáp án."),
}


def split_contexts(text: str) -> list[dict[str, Any]]:
    """Tách chuỗi `contexts` của tệp chấm (dạng `[1] tiêu đề: đoạn\\n\\n[2] ...`) thành `[{n, title, text}]`.

    Chỉ cắt tại `\\n\\n[n] ` với `n` tăng dần đúng thứ tự, nên `[3]` hay dòng trống nằm trong đoạn văn không làm cắt sai.
    """
    parts: list[str] = []
    rest, n = text, 1
    if not rest.startswith(f"[{n}] "):
        return [{"n": 1, "title": "", "text": text}] if text.strip() else []
    while True:
        marker = f"\n\n[{n + 1}] "
        idx = rest.find(marker)
        if idx < 0:
            parts.append(rest)
            break
        parts.append(rest[:idx])
        rest, n = rest[idx + 2:], n + 1
    out = []
    for i, part in enumerate(parts, start=1):
        body = part[len(f"[{i}] "):]
        title, sep, passage = body.partition(": ")
        out.append({"n": i, "title": title if sep else "", "text": passage if sep else body})
    return out


def write_annotation_html(csv_path: str | Path, html_path: str | Path | None = None) -> Path:
    """Dựng trang chấm tay (một tệp HTML chạy offline) từ tệp chấm CSV, giữ nhãn và ghi chú đã có trong CSV.

    Trang chỉ chứa các cột của tệp chấm (không có tên hệ thống). Nút "Lưu CSV" xuất lại đúng các cột
    `ANNOTATION_COLUMNS`, nên `read_annotations` đọc được như tệp gốc.
    """
    csv_path = Path(csv_path)
    out = Path(html_path) if html_path else csv_path.with_suffix(".html")
    fields, table = _read_table(csv_path)
    missing = [c for c in ANNOTATION_COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"{csv_path}: thiếu cột {missing}")
    rows = [{"audit_id": r["audit_id"].strip(), "domain": r["domain"], "question": r["question"],
             "contexts": split_contexts(r["contexts"]), "contexts_raw": r["contexts"],
             "predicted_answer": r["predicted_answer"],
             "label": r["human_grounding_label"].strip().lower(), "notes": r["human_notes"]}
            for r in table if r.get("audit_id", "").strip()]
    data = {
        "file": csv_path.name,
        "fingerprint": hashlib.sha1("|".join(r["audit_id"] for r in rows).encode("utf-8")).hexdigest()[:12],
        "generated_at": int(time.time() * 1000),
        "columns": list(ANNOTATION_COLUMNS),
        "labels": [{"id": k, "name": LABEL_INFO[k][0], "desc": LABEL_INFO[k][1]} for k in HUMAN_LABELS],
        "rows": rows,
    }
    # "<" → < để chuỗi trong dữ liệu (vd. "</script>") không đóng được khối script
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    html = HTML_TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__TITLE__", csv_path.name).replace("__AUDIT_DATA__", payload)
    out.write_text(html, encoding="utf-8")
    return out


# ---------------------------------------------------------------- chỉ số
def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa giữa hai người chấm; `None` khi không xác định (không có cặp, hoặc cả hai chỉ dùng một nhãn)."""
    if len(a) != len(b):
        raise ValueError("Hai danh sách nhãn phải cùng độ dài")
    n = len(a)
    if n == 0:
        return None
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[label] * cb[label] for label in set(ca) | set(cb)) / (n * n)
    if p_e >= 1.0:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def _stratum(sample: Mapping[str, Any]) -> str:
    if sample["domain"] == "wiki":
        return "wiki_no_answer" if sample["is_impossible"] else "wiki_has_answer"
    return str(sample["domain"])


def _label_stats(labels: Sequence[str]) -> dict[str, Any]:
    counts = {label: 0 for label in HUMAN_LABELS}
    counts.update(Counter(labels))
    n = len(labels)
    answered = [x for x in labels if x not in ABSTENTION_LABELS]
    hallucinated = sum(x in HALLUCINATION_LABELS for x in answered)
    return {"n": n, "counts": counts, "rates": {k: (v / n if n else None) for k, v in counts.items()},
            "n_answered": len(answered),
            "hallucination_rate_answered": hallucinated / len(answered) if answered else None}


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _check_rows(rows: Iterable[Mapping[str, str]], expected: set[str], who: str,
                errors: list[str]) -> dict[str, str]:
    """Nhãn hợp lệ theo `audit_id`; ghi mọi lỗi vào `errors`."""
    seen: Counter[str] = Counter()
    valid: dict[str, str] = {}
    for row in rows:
        audit_id, label = row["audit_id"], row["label"]
        seen[audit_id] += 1
        if audit_id not in expected:
            errors.append(f"{who}: {audit_id} không thuộc tập mẫu của người chấm này")
        elif not label:
            errors.append(f"{who}: {audit_id} chưa có nhãn")
        elif label not in HUMAN_LABELS:
            errors.append(f"{who}: {audit_id} có nhãn sai '{label}' (chỉ dùng {', '.join(HUMAN_LABELS)})")
        else:
            valid[audit_id] = label
    errors += [f"{who}: {a} xuất hiện {c} lần" for a, c in sorted(seen.items()) if c > 1]
    missing = sorted(expected - set(seen))
    if missing:
        errors.append(f"{who}: thiếu {len(missing)} dòng: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    return {a: label for a, label in valid.items() if seen[a] == 1}


def summarize_audit(samples: Sequence[Mapping[str, Any]], annotator1: Sequence[Mapping[str, str]],
                    annotator2: Sequence[Mapping[str, str]], *, partial: bool = False,
                    reconciled: Sequence[Mapping[str, str]] | None = None) -> dict[str, Any]:
    """Tổng hợp kết quả chấm tay. Tệp chưa hợp lệ: ném `AuditValidationError`, trừ khi `partial` (tính trên dòng hợp lệ).

    `reconciled`: nhãn hai người thống nhất cho các mẫu chấm lệch; thay nhãn người 1 trong bảng tỉ lệ, còn độ đồng
    thuận (kappa) vẫn tính trên nhãn chấm độc lập của hai tệp.
    """
    by_id = {s["audit_id"]: s for s in samples}
    double_ids = {a for a, s in by_id.items() if s.get("double_annotated")}
    errors: list[str] = []
    independent1 = _check_rows(annotator1, set(by_id), "Người 1", errors)
    labels2 = _check_rows(annotator2, double_ids, "Người 2", errors)
    differing = {a for a in double_ids if a in independent1 and a in labels2 and independent1[a] != labels2[a]}
    final: dict[str, str] = {}
    for row in reconciled or []:
        audit_id, label = row["audit_id"], row["label"]
        if audit_id not in differing:
            errors.append(f"Thống nhất: {audit_id} không phải mẫu hai người chấm lệch")
        elif label not in HUMAN_LABELS:
            errors.append(f"Thống nhất: {audit_id} có nhãn sai '{label}' (chỉ dùng {', '.join(HUMAN_LABELS)})")
        else:
            final[audit_id] = label
    if errors and not partial:
        raise AuditValidationError(errors)
    labels1 = {**independent1, **final}  # nhãn cho bảng tỉ lệ

    systems = [s for s in SYSTEM_ORDER if any(x["system"] == s for x in samples)]
    systems += sorted({x["system"] for x in samples} - set(systems))
    labeled = [(by_id[a], label) for a, label in labels1.items()]
    labels = {sys_: _label_stats([lab for s, lab in labeled if s["system"] == sys_]) for sys_ in systems}
    strata = [st for st in STRATA if any(_stratum(s) == st for s in samples)]
    by_stratum = {sys_: {st: _label_stats([lab for s, lab in labeled if s["system"] == sys_ and _stratum(s) == st])
                         for st in strata} for sys_ in systems}

    pairs = sorted(a for a in double_ids if a in independent1 and a in labels2)
    a1, a2 = [independent1[a] for a in pairs], [labels2[a] for a in pairs]
    c1, c2 = [COARSE[x] for x in a1], [COARSE[x] for x in a2]
    agreement = {
        "n_pairs": len(pairs),
        "observed": _mean([float(x == y) for x, y in zip(a1, a2)]), "kappa": cohen_kappa(a1, a2),
        "observed_coarse": _mean([float(x == y) for x, y in zip(c1, c2)]), "kappa_coarse": cohen_kappa(c1, c2),
    }
    disagreements = [{"audit_id": a, "annotator1": independent1[a], "annotator2": labels2[a], "final": labels1[a]}
                     for a in pairs if independent1[a] != labels2[a]]

    cells = Counter()
    for s, lab in labeled:
        human, auto = lab in ABSTENTION_LABELS, bool(s.get("auto_is_abstained"))
        cells["both" if human and auto else "human_only" if human else "auto_only" if auto else "neither"] += 1
    n_ab = sum(cells.values())
    auto_abstention = {"n": n_ab, "agreement": (cells["both"] + cells["neither"]) / n_ab if n_ab else None,
                       **{k: cells[k] for k in ("both", "human_only", "auto_only", "neither")}}

    faith: dict[str, list[float]] = {"grounded": [], "hallucination": []}
    for s, lab in labeled:
        score = s.get("auto_faithfulness_score")
        if score is None or lab in ABSTENTION_LABELS:
            continue
        faith["grounded" if lab == "grounded" else "hallucination"].append(float(score))
    faithfulness = {k: {"n": len(v), "mean": _mean(v)} for k, v in faith.items()}

    return {"partial": bool(partial and errors), "n_samples": len(samples), "n_labeled": len(labeled),
            "systems": systems, "strata": strata, "labels": labels, "labels_by_stratum": by_stratum,
            "agreement": agreement, "disagreements": disagreements, "n_reconciled": len(final),
            "auto_abstention": auto_abstention,
            "faithfulness_by_label": faithfulness, "errors": errors}


# ---------------------------------------------------------------- giả lập
_MOCK_PROBS = {  # (tầng, hệ thống) -> phân phối nhãn giả lập
    ("wiki_has_answer", "zero_shot"): {"grounded": .60, "extrinsic_hallucination": .15, "intrinsic_hallucination": .05,
                                       "false_abstention": .20},
    ("wiki_has_answer", "qlora"): {"grounded": .75, "extrinsic_hallucination": .05, "intrinsic_hallucination": .05,
                                   "false_abstention": .15},
    ("wiki_no_answer", "zero_shot"): {"correct_abstention": .50, "extrinsic_hallucination": .35,
                                      "intrinsic_hallucination": .15},
    ("wiki_no_answer", "qlora"): {"correct_abstention": .80, "extrinsic_hallucination": .15,
                                  "intrinsic_hallucination": .05},
    ("law", "zero_shot"): {"grounded": .60, "extrinsic_hallucination": .20, "false_abstention": .20},
    ("law", "qlora"): {"grounded": .65, "extrinsic_hallucination": .15, "false_abstention": .20},
}


def mock_inputs(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """100 mẫu giả lập (50 câu 25/15/10 × 2 hệ thống, 30 mẫu chấm kép) kèm nhãn của hai người chấm."""
    rng = random.Random(seed)
    questions = [(f"mock_{st}_{i:02d}", st) for st, n in zip(STRATA, (25, 15, 10)) for i in range(n)]
    double = set(rng.sample([q for q, _ in questions], 15))
    items = [(q, st, sys_) for q, st in questions for sys_ in SYSTEM_ORDER]
    rng.shuffle(items)
    samples, ann1, ann2 = [], [], []
    for i, (qid, st, system) in enumerate(items, start=1):
        dist = _MOCK_PROBS[(st, system)]
        label = rng.choices(list(dist), weights=list(dist.values()))[0]
        abstained = label in ABSTENTION_LABELS
        audit_id = f"audit_{i:03d}"
        samples.append({
            "audit_id": audit_id, "system": system, "double_annotated": qid in double, "qid": qid,
            "domain": "law" if st == "law" else "wiki", "is_impossible": st == "wiki_no_answer",
            "question": f"Câu hỏi giả lập {qid}?", "contexts": [{"title": "Bài giả lập", "text": "Đoạn văn giả lập."}],
            "predicted_answer": "Không tìm thấy thông tin trong tài liệu." if abstained else "Đáp án giả lập [1].",
            "raw_citations": [] if abstained else [1], "valid_cited_ids": [],
            "auto_is_abstained": abstained if rng.random() > 0.05 else not abstained,
            "auto_faithfulness_score": None if abstained else (rng.uniform(0.6, 1.0) if label == "grounded"
                                                               else rng.uniform(0.0, 0.6)),
            "human_grounding_label": None, "human_notes": "",
        })
        ann1.append({"audit_id": audit_id, "label": label, "notes": ""})
        if qid in double:
            other = label if rng.random() < 0.8 else rng.choice([x for x in HUMAN_LABELS if x != label])
            ann2.append({"audit_id": audit_id, "label": other, "notes": ""})
    return samples, ann1, ann2


# ---------------------------------------------------------------- ghi kết quả
def write_summary(out_dir: str | Path, summary: Mapping[str, Any]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "disagreements.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audit_id", "annotator1", "annotator2", "final"])
        writer.writeheader()
        writer.writerows(summary["disagreements"])


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(f"[summarize_audit] {summary['n_labeled']}/{summary['n_samples']} mẫu đã chấm"
          f"{' (CHƯA ĐỦ)' if summary['partial'] else ''}{' (GIẢ LẬP)' if summary.get('mock') else ''}")
    for system, st in summary["labels"].items():
        rates = ", ".join(f"{k} {_fmt(v)}" for k, v in st["rates"].items())
        print(f"  {system:<10} n={st['n']:<3} ảo giác/câu trả lời {_fmt(st['hallucination_rate_answered'])} | {rates}")
    ag = summary["agreement"]
    print(f"  Đồng thuận ({ag['n_pairs']} cặp): đồng ý {_fmt(ag['observed'])}, kappa {_fmt(ag['kappa'])}; "
          f"gộp 3 nhóm: đồng ý {_fmt(ag['observed_coarse'])}, kappa {_fmt(ag['kappa_coarse'])}")
    print(f"  Từ chối: máy khớp người {_fmt(summary['auto_abstention']['agreement'])}")


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "html", "summarize"])
    parser.add_argument("--config", default="configs/generation_qlora.yaml")
    parser.add_argument("--audit", help="Tệp JSONL 100 mẫu (mặc định audit.output_jsonl trong config)")
    parser.add_argument("--annotation-dir", help="Thư mục tệp chấm (mặc định audit.annotation_dir)")
    parser.add_argument("--output-dir", default="outputs/audit_summary", help="summarize: thư mục kết quả")
    parser.add_argument("--force", action="store_true", help="prepare: ghi đè tệp chấm đã có")
    parser.add_argument("--partial", action="store_true", help="summarize: tính trên các dòng đã chấm hợp lệ")
    parser.add_argument("--mock", action="store_true", help="summarize: dùng mẫu và nhãn giả lập")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    audit_cfg = load_config(_resolve(args.config))["audit"]
    audit_path = _resolve(args.audit or audit_cfg["output_jsonl"])
    ann_dir = _resolve(args.annotation_dir or audit_cfg.get("annotation_dir", "data/annotations"))
    out_dir = _resolve(args.output_dir)

    if args.command == "html":
        files = [ann_dir / name for name in ANNOTATOR_FILES if (ann_dir / name).is_file()]
        if not files:
            print(f"[summarize_audit] chưa có tệp chấm trong {ann_dir}: chạy `prepare` trước")
            return 1
        (ann_dir / GUIDE_FILE).write_text(GUIDE, encoding="utf-8")
        for f in files:
            print(f"[summarize_audit] đã dựng {write_annotation_html(f)} từ {f.name}")
        return 0

    if args.command == "summarize" and args.mock:
        samples, ann1, ann2 = mock_inputs()
    else:
        if not audit_path.is_file():
            print(f"[summarize_audit] chưa có {audit_path}: chạy eval_rag.py (notebook 04, RUN = 'main') trước")
            return 1
        samples = load_jsonl(audit_path)

    if args.command == "prepare":
        try:
            paths = prepare_annotation_files(samples, ann_dir, force=args.force)
        except FileExistsError as err:
            print(f"[summarize_audit] {err}")
            return 1
        print(f"[summarize_audit] đã tạo {paths['annotator1']} ({len(samples)} dòng), {paths['annotator2']} "
              f"({sum(bool(s.get('double_annotated')) for s in samples)} dòng), {paths['guide']} và trang chấm "
              f"{paths['html1'].name}, {paths['html2'].name}")
        return 0

    if not args.mock:
        files = [ann_dir / name for name in ANNOTATOR_FILES]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            print(f"[summarize_audit] chưa có tệp chấm {missing}: chạy `prepare` trước")
            return 1
        ann1, ann2 = read_annotations(files[0]), read_annotations(files[1])
        reconciled_path = ann_dir / RECONCILED_FILE
        reconciled = read_annotations(reconciled_path) if reconciled_path.is_file() else []
    else:
        reconciled = []
    try:
        summary = summarize_audit(samples, ann1, ann2, partial=args.partial, reconciled=reconciled)
    except AuditValidationError as err:
        print(f"[summarize_audit] {err}")
        print("Sửa tệp chấm rồi chạy lại, hoặc thêm --partial để xem kết quả trên các dòng đã chấm.")
        return 1
    summary = {"mock": bool(args.mock), "audit_file": str(audit_path), **summary}
    write_summary(out_dir, summary)
    _print_summary(summary)
    for e in summary["errors"][:20]:
        print("[chưa đủ]", e)
    print(f"[summarize_audit] kết quả ở {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
