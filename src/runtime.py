"""Tiện ích chạy thực nghiệm dùng chung: YAML config, cố định seed, W&B và kiểm định hợp đồng dữ liệu.

Người sở hữu: Nguyễn Bảo Duy

Mọi ràng buộc schema trong mô-đun này bám sát đặc tả tại:
- specs/001-vietnamese-qa-rag/data-model.md
- specs/001-vietnamese-qa-rag/contracts/data-schemas.md
- specs/001-vietnamese-qa-rag/contracts/config-and-cli.md
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

VALID_DOMAINS: frozenset[str] = frozenset({"wiki", "law", "edu"})
VALID_WANDB_MODES: frozenset[str] = frozenset({"online", "offline", "disabled"})


def normalize_unicode(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về dạng Unicode NFC."""
    if not isinstance(text, str):
        raise TypeError(f"Kỳ vọng chuỗi str, nhận được {type(text).__name__}")
    return unicodedata.normalize("NFC", text)


def _parse_override_value(raw_value: str) -> Any:
    """Chuyển đổi giá trị chuỗi từ cờ CLI --override sang kiểu Python tương ứng bằng YAML parser."""
    return yaml.safe_load(raw_value)


def _apply_override(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Ghi đè giá trị lồng nhau theo đường dẫn phân tách dấu chấm (ví dụ: experiment.seed=123)."""
    parts = [part.strip() for part in dotted_key.split(".") if part.strip()]
    if not parts:
        raise ValueError(f"Khóa override không hợp lệ: {dotted_key!r}")

    cursor: dict[str, Any] = config
    for part in parts[:-1]:
        existing = cursor.get(part)
        if not isinstance(existing, dict):
            existing = {}
            cursor[part] = existing
        cursor = existing
    cursor[parts[-1]] = value


def load_config(
    config_path: str | Path,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Nạp tệp cấu hình YAML và áp dụng tùy chọn ghi đè dạng `key.subkey=value`.

    Args:
        config_path: Đường dẫn tới tệp cấu hình YAML.
        overrides: Danh sách chuỗi ghi đè theo định dạng `"a.b=value"`.

    Returns:
        Từ điển cấu hình đã nạp.

    Raises:
        FileNotFoundError: Nếu tệp cấu hình không tồn tại.
        ValueError: Nếu nội dung YAML không phải ánh xạ (dict) hoặc chuỗi override sai cú pháp.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        config: dict[str, Any] = {}
    elif isinstance(data, dict):
        config = data
    else:
        raise ValueError(
            f"Tệp cấu hình YAML phải chứa ánh xạ mức gốc (dict), nhận được {type(data).__name__}"
        )

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(
                    f"Tham số override phải có dạng 'key=value', nhận được: {item!r}"
                )
            key, raw_val = item.split("=", 1)
            _apply_override(config, key, _parse_override_value(raw_val))

    return config


def set_seed(seed: int) -> None:
    """Cố định đồng bộ hạt giống ngẫu nhiên cho Python, NumPy, PyTorch, CUDA và Transformers.

    Các thư viện tùy chọn (`numpy`, `torch`, `transformers`) được nạp an toàn để hàm vẫn hoạt động
    trong môi trường nhẹ chỉ chạy kiểm thử đơn vị.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed phải là số nguyên int, nhận được {type(seed).__name__}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except ImportError:
        pass


def _get_git_commit() -> str:
    """Lấy mã commit git ngắn hiện tại (`git rev-parse --short HEAD`), trả về `'unknown'` nếu lỗi."""
    try:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = proc.stdout.strip()
        return commit if proc.returncode == 0 and commit else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def init_wandb(
    config: Mapping[str, Any],
    *,
    run_name: str | None = None,
    tags: Sequence[str] | None = None,
) -> Any | None:
    """Khởi tạo phiên ghi nhật ký Weights & Biases hỗ trợ chế độ `online`, `offline`, `disabled`.

    Args:
        config: Từ điển cấu hình nạp từ YAML (đọc khối `wandb` và `experiment`).
        run_name: Tên phiên chạy tùy chọn (mặc định lấy `experiment.name`).
        tags: Danh sách nhãn gắn cho phiên chạy.

    Returns:
        Đối tượng `wandb.Run` hoặc `None` nếu `wandb` bị tắt (`enabled: false` hoặc `mode: "disabled"`).
    """
    wandb_cfg = config.get("wandb", {})
    if not isinstance(wandb_cfg, Mapping):
        raise ValueError("Khối cấu hình 'wandb' phải là dict")

    enabled = bool(wandb_cfg.get("enabled", False))
    mode = str(wandb_cfg.get("mode", "disabled" if not enabled else "online")).lower()
    if mode not in VALID_WANDB_MODES:
        raise ValueError(
            f"Chế độ wandb không hợp lệ: {mode!r}. Giá trị cho phép: {sorted(VALID_WANDB_MODES)}"
        )

    if not enabled or mode == "disabled":
        return None

    import wandb

    exp_cfg = config.get("experiment", {})
    default_name = exp_cfg.get("name") if isinstance(exp_cfg, Mapping) else None
    project = str(wandb_cfg.get("project", "vietnamese-qa-rag"))
    entity = wandb_cfg.get("entity")

    wandb_config = dict(config)
    wandb_config["git_commit"] = _get_git_commit()

    return wandb.init(
        project=project,
        entity=entity,
        name=run_name or default_name,
        mode=mode,
        config=wandb_config,
        tags=list(tags) if tags is not None else None,
    )


def _require_non_empty_str(record: Mapping[str, Any], field: str, entity_name: str) -> str:
    if field not in record:
        raise ValueError(f"{entity_name} thiếu trường bắt buộc '{field}'")
    value = record[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{entity_name}.{field} phải là chuỗi không rỗng")
    return value


def validate_corpus_chunk(chunk: Mapping[str, Any]) -> dict[str, Any]:
    """Kiểm tra hợp đồng schema `CorpusChunk` theo `data-model.md`.

    Các trường bắt buộc:
        - `id`: chuỗi duy nhất, không rỗng
        - `title`: tiêu đề văn bản/điều luật, không rỗng
        - `text`: nội dung đoạn văn đã chuẩn hóa NFC, không rỗng
        - `domain`: thuộc `{"wiki", "law", "edu"}`
        - `source`: tên nguồn dữ liệu hoặc URL, không rỗng
    """
    if not isinstance(chunk, Mapping):
        raise TypeError(f"CorpusChunk phải là Mapping, nhận được {type(chunk).__name__}")

    chunk_id = _require_non_empty_str(chunk, "id", "CorpusChunk")
    title = _require_non_empty_str(chunk, "title", "CorpusChunk")
    text = _require_non_empty_str(chunk, "text", "CorpusChunk")
    domain = _require_non_empty_str(chunk, "domain", "CorpusChunk")
    source = _require_non_empty_str(chunk, "source", "CorpusChunk")

    if domain not in VALID_DOMAINS:
        raise ValueError(
            f"CorpusChunk.domain={domain!r} không hợp lệ; phải thuộc {sorted(VALID_DOMAINS)}"
        )

    return {
        "id": chunk_id,
        "title": title,
        "text": text,
        "domain": domain,
        "source": source,
    }


def validate_evaluation_sample(
    sample: Mapping[str, Any],
    *,
    valid_chunk_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Kiểm tra hợp đồng schema `EvaluationSample` theo `data-model.md`.

    Các trường bắt buộc:
        - `qid`: mã câu hỏi, không rỗng
        - `question`: câu hỏi tiếng Việt, không rỗng
        - `answers`: `list[str]`; bắt buộc rỗng nếu `is_impossible=True`;
          bắt buộc `>= 1` phần tử không rỗng nếu `is_impossible=False` và `domain == "wiki"`
        - `positive_ids`: `list[str]`; nếu truyền `valid_chunk_ids`, mọi mã đều phải tồn tại
        - `is_impossible`: `bool`
        - `domain`: thuộc `{"wiki", "law", "edu"}`
    """
    if not isinstance(sample, Mapping):
        raise TypeError(f"EvaluationSample phải là Mapping, nhận được {type(sample).__name__}")

    qid = _require_non_empty_str(sample, "qid", "EvaluationSample")
    question = _require_non_empty_str(sample, "question", "EvaluationSample")
    domain = _require_non_empty_str(sample, "domain", "EvaluationSample")
    if domain not in VALID_DOMAINS:
        raise ValueError(
            f"EvaluationSample.domain={domain!r} không hợp lệ; phải thuộc {sorted(VALID_DOMAINS)}"
        )

    if "is_impossible" not in sample or not isinstance(sample["is_impossible"], bool):
        raise ValueError("EvaluationSample.is_impossible bắt buộc có kiểu bool")
    is_impossible: bool = sample["is_impossible"]

    if "answers" not in sample or not isinstance(sample["answers"], list):
        raise ValueError("EvaluationSample.answers bắt buộc có kiểu list[str]")
    answers = sample["answers"]
    if any(not isinstance(ans, str) or not ans.strip() for ans in answers):
        raise ValueError("Mọi phần tử trong EvaluationSample.answers phải là chuỗi không rỗng")

    if is_impossible and len(answers) != 0:
        raise ValueError(
            f"EvaluationSample(qid={qid!r}) có is_impossible=True nên answers bắt buộc phải rỗng"
        )
    if not is_impossible and domain == "wiki" and len(answers) == 0:
        raise ValueError(
            f"EvaluationSample(qid={qid!r}) miền 'wiki' có is_impossible=False nên phải có >= 1 đáp án"
        )

    if "positive_ids" not in sample or not isinstance(sample["positive_ids"], list):
        raise ValueError("EvaluationSample.positive_ids bắt buộc có kiểu list[str]")
    positive_ids = sample["positive_ids"]
    if any(not isinstance(pid, str) or not pid.strip() for pid in positive_ids):
        raise ValueError("Mọi phần tử trong EvaluationSample.positive_ids phải là chuỗi không rỗng")

    if valid_chunk_ids is not None:
        missing = [pid for pid in positive_ids if pid not in valid_chunk_ids]
        if missing:
            raise ValueError(
                f"EvaluationSample(qid={qid!r}) chứa positive_ids không tồn tại trong corpus: {missing}"
            )

    return {
        "qid": qid,
        "question": question,
        "answers": list(answers),
        "positive_ids": list(positive_ids),
        "is_impossible": is_impossible,
        "domain": domain,
    }


def validate_grounded_answer(
    result: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]] | None = None,
    *,
    is_abstained: bool = False,
) -> dict[str, Any]:
    """Kiểm tra hợp đồng đầu ra `GroundedAnswer` của Extractive Reader và Generative RAG.

    Các trường bắt buộc:
        - `answer`: `str`
        - `cited_ids`: `list[str]`, không trùng lặp, bảo toàn thứ tự xuất hiện

    Bất biến kiểm định:
        - Nếu truyền `contexts`, mọi phần tử trong `cited_ids` phải thuộc `{ctx["id"] for ctx in contexts}`.
        - Nếu `contexts` rỗng (`[]`) hoặc `is_abstained=True`, `cited_ids` bắt buộc là `[]`.
    """
    if not isinstance(result, Mapping):
        raise TypeError(f"GroundedAnswer phải là Mapping, nhận được {type(result).__name__}")

    if "answer" not in result or not isinstance(result["answer"], str):
        raise ValueError("GroundedAnswer.answer bắt buộc có kiểu str")
    if "cited_ids" not in result or not isinstance(result["cited_ids"], list):
        raise ValueError("GroundedAnswer.cited_ids bắt buộc có kiểu list[str]")

    answer_text: str = result["answer"]
    cited_ids: list[str] = result["cited_ids"]

    seen: set[str] = set()
    for cid in cited_ids:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Mọi phần tử trong GroundedAnswer.cited_ids phải là chuỗi không rỗng")
        if cid in seen:
            raise ValueError(f"GroundedAnswer.cited_ids chứa mã trùng lặp: {cid!r}")
        seen.add(cid)

    if is_abstained and cited_ids:
        raise ValueError("Khi từ chối trả lời (abstention), GroundedAnswer.cited_ids bắt buộc là []")

    if contexts is not None:
        if len(contexts) == 0 and cited_ids:
            raise ValueError("Khi contexts rỗng, GroundedAnswer.cited_ids bắt buộc là []")
        allowed_ids = {str(ctx["id"]) for ctx in contexts if "id" in ctx}
        invalid_ids = [cid for cid in cited_ids if cid not in allowed_ids]
        if invalid_ids:
            raise ValueError(
                f"GroundedAnswer.cited_ids chứa mã nằm ngoài contexts đầu vào: {invalid_ids}"
            )

    return {
        "answer": answer_text,
        "cited_ids": list(cited_ids),
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Đọc toàn bộ bản ghi JSON từ tệp JSONL mã hóa UTF-8."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(
                    f"Dòng {line_no} trong {file_path} không phải đối tượng JSON (dict)"
                )
            records.append(item)
    return records


def save_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Ghi danh sách bản ghi ra tệp JSONL mã hóa UTF-8 giữ nguyên dấu tiếng Việt."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
