r"""Vòng lặp huấn luyện PyTorch Bi-encoder DPR với InfoNCE Contrastive Loss tự cài đặt (T020, T069–T072).

Người sở hữu: Nguyễn Bảo Duy

Công thức hàm mất mát InfoNCE (In-batch Negatives có lọc đồng-positive + BM25 Hard Negatives):
---------------------------------------------------------------------------------------------
Trong mỗi lô huấn luyện gồm :math:`B` cặp :math:`(q_i, p_i^+)` kèm :math:`M` đoạn âm tính khó
từ BM25 :math:`\{p_{i,1}^-, \dots, p_{i,M}^-\}` (đều đã chuẩn hóa L2 về cầu đơn vị), ký hiệu
:math:`\mathcal{N}_{\text{ib}}(i) = \{j \in \{1,\dots,B\} : j = i \text{ hoặc } p_j^+ \notin R_i\}`
là tập chỉ số trong lô sau khi loại mọi đoạn đồng-positive :math:`p_j^+ \in R_i` (:math:`j \ne i`):

.. math::

   \mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B}
   \log \frac{\exp\!\big(\text{sim}(q_i, p_i^+) / \tau\big)}
   {\sum_{j \in \mathcal{N}_{\text{ib}}(i)} \exp\!\big(\text{sim}(q_i, p_j^+) / \tau\big)
    + \sum_{m=1}^{M} \exp\!\big(\text{sim}(q_i, p_{i,m}^-) / \tau\big)}

Trong đó :math:`\text{sim}(u, v) = \langle \hat{u}, \hat{v} \rangle` là độ tương đồng cosine
và :math:`\tau > 0` là siêu tham số nhiệt độ (`temperature`, mặc định `0.05`).

Chiều các tensor trong bước tính loss (`compute_infonce_loss`):
---------------------------------------------------------------
- `query_emb`: `(B, D)` — vector câu hỏi đã chuẩn hóa L2.
- `pos_emb`: `(B, D)` — vector đoạn dương tính tương ứng đã chuẩn hóa L2.
- `hard_neg_emb`: `(B, M, D)` (tùy chọn) — :math:`M` vector đoạn BM25 hard negatives cho từng câu.
- `in_batch_logits = (query_emb @ pos_emb.T) / tau`: `(B, B)` — đường chéo chính `i == j` là dương tính.
- `false_neg_mask`: `(B, B)` boolean — `True` tại `(i, j)` với `j != i` và `pos_ids[j] ∈ R_i`,
  được gán `-inf` trong `in_batch_logits` để không phạt nhầm đoạn đồng-positive.
- `hard_neg_logits = einsum("bd,bmd->bm", query_emb, hard_neg_emb) / tau`: `(B, M)`.
- `logits = cat([in_batch_logits, hard_neg_logits], dim=1)`: `(B, B + M)`.
- `labels = arange(B)`: `(B,)` — nhãn đúng của hàng `i` luôn nằm tại cột `i` (vị trí `p_i^+`).

Tích lũy gradient chuẩn hóa theo số mẫu thực tế (T072):
- Mỗi cửa sổ tích lũy gồm tối đa `gradient_accumulation_steps` microbatch có tổng số mẫu
  :math:`N_{\text{win}} = \sum_k b_k`. Mỗi microbatch :math:`k` được nhân trọng số
  :math:`b_k / N_{\text{win}}` trước `.backward()` nên gradient tích lũy bằng chính xác trung bình
  theo từng mẫu, kể cả ở cửa sổ cuối thiếu bước hoặc microbatch cuối thiếu mẫu.
- Dưới AMP `fp16`, chỉ gọi `scheduler.step()` và tăng `global_opt_step` khi `GradScaler` không bỏ qua
  bước cập nhật (`scaler.get_scale() >= scale_before`).
"""

from __future__ import annotations

import json
import math
import random
import shutil
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.tokenizers import SegmenterBackend, normalize_nfc, segment_vietnamese_words


@dataclass(frozen=True)
class DPRTrainingExample:
    """Một mẫu huấn luyện Bi-encoder gồm câu hỏi, đoạn dương tính, toàn bộ `positive_ids` và `M` BM25 hard negatives."""

    qid: str
    query_text: str
    positive_id: str
    positive_text: str
    positive_ids: tuple[str, ...]
    hard_negative_texts: list[str]
    domain: str
    hard_negative_ids: list[str] = field(default_factory=list)


def _format_chunk_for_dpr(chunk: Mapping[str, Any]) -> str:
    """Ghép tiêu đề và nội dung đoạn văn đã chuẩn hóa NFC cho passage encoder."""
    title = normalize_nfc(str(chunk.get("title", "")))
    text = normalize_nfc(str(chunk.get("text", "")))
    return f"{title}\n{text}".strip() if title else text


def filter_training_corpus_for_negatives(
    corpus: Mapping[str, Mapping[str, Any]],
    *,
    excluded_wiki_titles: Iterable[str] | None = None,
    excluded_chunk_ids: Iterable[str] | None = None,
    keep_chunk_ids: Iterable[str] | None = None,
    train_wiki_positive_ids: Iterable[str] | None = None,
    allowed_viquad_train_titles: Iterable[str] | None = None,
    viquad_source_name: str = "taidng/UIT-ViQuAD2.0",
) -> dict[str, dict[str, Any]]:
    """Tách kho dùng để lấy BM25 hard negatives và mẫu âm dự phòng khỏi dữ liệu val/test (T069, T073).

    Quy tắc nghiêm ngặt:
        1. Nếu truyền `train_wiki_positive_ids`, kiểm tra KHÔNG có bất kỳ `positive_id` nào của
           Wiki train trùng với `excluded_chunk_ids` hoặc mang tiêu đề thuộc `excluded_wiki_titles`;
           nếu xung đột, ném `ValueError` ngay trước khi huấn luyện.
        2. Loại mọi đoạn nằm trong `excluded_chunk_ids` (trừ đoạn `keep_chunk_ids` thuộc chính
           tập train miền phi-Wiki như Law có thể dùng chung điều luật).
        3. Loại mọi đoạn miền `"wiki"` có tiêu đề chuẩn hóa NFC nằm trong `excluded_wiki_titles`.
        4. Nếu truyền `allowed_viquad_train_titles` (hữu ích khi chạy chỉ từ dữ liệu đã xử lý không có
           `data/raw/`): mọi đoạn có `source == viquad_source_name` nhưng tiêu đề KHÔNG thuộc
           `allowed_viquad_train_titles` cũng bị loại (chặn cả bài Wiki val/test chỉ có câu
           `is_impossible=True` không xuất hiện trong `positive_ids`).

    Kho gốc `corpus.jsonl` và các tệp `data/splits/*.txt` không bị thay đổi.
    """
    norm_excluded_titles = {
        normalize_nfc(str(t)).lower()
        for t in (excluded_wiki_titles or ())
        if normalize_nfc(str(t))
    }
    excluded_ids_set = {str(cid) for cid in (excluded_chunk_ids or ())}
    keep_ids_set = {str(cid) for cid in (keep_chunk_ids or ())}
    norm_allowed_vq_titles = (
        {
            normalize_nfc(str(t)).lower()
            for t in allowed_viquad_train_titles
            if normalize_nfc(str(t))
        }
        if allowed_viquad_train_titles is not None
        else None
    )

    # T073: Báo lỗi ngay trước huấn luyện nếu Wiki train positive xung đột với Wiki val/test
    if train_wiki_positive_ids is not None:
        for pid in train_wiki_positive_ids:
            pid_str = str(pid)
            if pid_str in excluded_ids_set:
                raise ValueError(
                    f"Xung đột dữ liệu: Wiki train positive_id {pid_str!r} trùng với tập val/test loại trừ"
                )
            chunk = corpus.get(pid_str)
            if chunk is not None and str(chunk.get("domain", "")) == "wiki":
                title_key = normalize_nfc(str(chunk.get("title", ""))).lower()
                if title_key in norm_excluded_titles:
                    raise ValueError(
                        f"Xung đột dữ liệu: Wiki train positive_id {pid_str!r} "
                        f"(tiêu đề {chunk.get('title')!r}) thuộc tập Wiki val/test bị loại trừ"
                    )

    filtered: dict[str, dict[str, Any]] = {}
    for cid, chunk in corpus.items():
        cid_str = str(cid)
        domain = str(chunk.get("domain", ""))
        title_key = normalize_nfc(str(chunk.get("title", ""))).lower()

        if domain == "wiki":
            if cid_str in excluded_ids_set:
                continue
            if norm_excluded_titles and title_key in norm_excluded_titles:
                continue
            if (
                norm_allowed_vq_titles is not None
                and str(chunk.get("source", "")) == viquad_source_name
                and title_key not in norm_allowed_vq_titles
            ):
                continue
            filtered[cid_str] = dict(chunk)
            continue

        if cid_str in keep_ids_set:
            filtered[cid_str] = dict(chunk)
            continue
        if cid_str in excluded_ids_set:
            continue
        filtered[cid_str] = dict(chunk)

    return filtered


def mine_bm25_hard_negatives(
    samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    bm25_retriever: BM25Retriever,
    *,
    num_hard_negatives: int = 2,
    pool_k: int = 30,
    seed: int = 42,
    negative_corpus: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[DPRTrainingExample]:
    """Khai thác `M` đoạn BM25 hard negatives cho từng mẫu huấn luyện sạch có `positive_ids`.

    Quy tắc chống rò rỉ (T069):
        - `corpus` dùng để tra cứu đoạn dương tính `positive_ids` của câu hỏi train.
        - `negative_corpus` (mặc định là `corpus`) là kho sạch đã loại bỏ toàn bộ đoạn `val`/`test`;
          cả ứng viên từ `bm25_retriever` lẫn nguồn dự phòng ngẫu nhiên ĐỀU chỉ được phép lấy từ
          `negative_corpus` và không bao giờ trùng với bất kỳ `positive_id` nào của câu hỏi.
    """
    if num_hard_negatives < 0:
        raise ValueError(f"num_hard_negatives phải >= 0, nhận được {num_hard_negatives!r}")

    neg_pool_corpus = negative_corpus if negative_corpus is not None else corpus
    rng = random.Random(seed)
    all_neg_ids = sorted(neg_pool_corpus.keys())
    ids_by_domain: dict[str, list[str]] = {}
    for cid in all_neg_ids:
        dom = str(neg_pool_corpus[cid].get("domain", "wiki"))
        ids_by_domain.setdefault(dom, []).append(cid)

    examples: list[DPRTrainingExample] = []
    for sample in samples:
        if bool(sample.get("is_impossible", False)):
            continue
        pos_ids = [str(pid) for pid in sample.get("positive_ids", []) if str(pid) in corpus]
        if not pos_ids:
            continue

        question = normalize_nfc(str(sample.get("question", "")))
        if not question:
            continue

        pos_set = set(pos_ids)
        domain = str(sample.get("domain", corpus[pos_ids[0]].get("domain", "wiki")))
        chosen_pos_id = pos_ids[0]

        hard_neg_ids: list[str] = []
        if num_hard_negatives > 0:
            bm25_hits = bm25_retriever.retrieve(
                question, k=max(pool_k, num_hard_negatives + len(pos_set) + 5)
            )
            same_domain_negs: list[str] = []
            other_domain_negs: list[str] = []
            for cid, _ in bm25_hits:
                if cid in pos_set or cid not in neg_pool_corpus:
                    continue
                if str(neg_pool_corpus[cid].get("domain", "")) == domain:
                    same_domain_negs.append(cid)
                else:
                    other_domain_negs.append(cid)

            for cid in same_domain_negs + other_domain_negs:
                if cid not in hard_neg_ids:
                    hard_neg_ids.append(cid)
                if len(hard_neg_ids) >= num_hard_negatives:
                    break

            # Bổ sung fallback tất định chỉ từ kho âm sạch `neg_pool_corpus`
            if len(hard_neg_ids) < num_hard_negatives:
                pool = ids_by_domain.get(domain, all_neg_ids)
                fallback_candidates = [
                    cid for cid in pool if cid not in pos_set and cid not in hard_neg_ids
                ]
                if len(fallback_candidates) < (num_hard_negatives - len(hard_neg_ids)):
                    fallback_candidates = [
                        cid for cid in all_neg_ids if cid not in pos_set and cid not in hard_neg_ids
                    ]
                rng.shuffle(fallback_candidates)
                need = num_hard_negatives - len(hard_neg_ids)
                hard_neg_ids.extend(fallback_candidates[:need])

        examples.append(
            DPRTrainingExample(
                qid=str(sample.get("qid", "")),
                query_text=question,
                positive_id=chosen_pos_id,
                positive_text=_format_chunk_for_dpr(corpus[chosen_pos_id]),
                positive_ids=tuple(pos_ids),
                hard_negative_texts=[
                    _format_chunk_for_dpr(neg_pool_corpus[cid]) for cid in hard_neg_ids
                ],
                domain=domain,
                hard_negative_ids=list(hard_neg_ids),
            )
        )

    return examples


def compute_infonce_loss(
    query_emb: Any,
    pos_emb: Any,
    hard_neg_emb: Any | None = None,
    *,
    temperature: float = 0.05,
    pos_ids: Sequence[str] | None = None,
    query_positive_id_sets: Sequence[set[str] | frozenset[str] | Sequence[str]] | None = None,
) -> Any:
    r"""Tính hàm mất mát InfoNCE Contrastive Loss với lọc đồng-positive trong lô và BM25 hard negatives (T070).

    Chiều tensor:
        - `query_emb`: `(B, D)` — vector câu hỏi (chuẩn hóa L2 nội bộ).
        - `pos_emb`: `(B, D)` — vector đoạn dương tính (chuẩn hóa L2 nội bộ).
        - `hard_neg_emb`: `(B, M, D)` hoặc `None` — `M` đoạn âm tính khó của từng câu hỏi.
        - `in_batch_logits`: `(B, B)` với `logits[i, j] = <q_i, p_j^+> / tau`.
        - `false_neg_mask`: `(B, B)` boolean — `True` nếu `j != i` và `pos_ids[j]` nằm trong tập
          `positive_ids` đã biết của câu `i` (hoặc trùng `pos_ids[i]`); các vị trí này được đặt `-inf`
          để loại khỏi mẫu số in-batch negatives.
        - `hard_neg_logits`: `(B, M)` với `logits[i, B + m] = <q_i, p_{i,m}^-> / tau`.
        - `labels`: `(B,)` nhận giá trị `0, 1, ..., B - 1`.

    Args:
        query_emb: Tensor `(B, D)`.
        pos_emb: Tensor `(B, D)`.
        hard_neg_emb: Tensor `(B, M, D)` tùy chọn.
        temperature: Hằng số nhiệt độ :math:`\tau > 0` (mặc định `0.05`).
        pos_ids: Danh sách độ dài `B` chứa mã đoạn `p_j^+` của từng hàng trong lô.
        query_positive_id_sets: Danh sách độ dài `B` chứa tập toàn bộ `positive_ids` của từng câu hỏi `i`.

    Returns:
        Scalar loss tensor (trung bình cross-entropy trên lô `B`).
    """
    import torch
    import torch.nn.functional as F

    if temperature <= 0.0:
        raise ValueError(f"temperature phải > 0, nhận được {temperature!r}")
    if query_emb.ndim != 2 or pos_emb.ndim != 2:
        raise ValueError(
            f"query_emb và pos_emb phải là tensor 2D (B, D); "
            f"nhận được {tuple(query_emb.shape)} và {tuple(pos_emb.shape)}"
        )
    if query_emb.shape != pos_emb.shape:
        raise ValueError(
            f"query_emb {tuple(query_emb.shape)} và pos_emb {tuple(pos_emb.shape)} phải cùng kích thước"
        )

    batch_size = int(query_emb.shape[0])
    q_norm = F.normalize(query_emb.float(), p=2, dim=-1)  # (B, D)
    p_norm = F.normalize(pos_emb.float(), p=2, dim=-1)    # (B, D)

    # Điểm tương đồng in-batch: (B, B)
    in_batch_logits = torch.matmul(q_norm, p_norm.transpose(0, 1)) / float(temperature)

    # T070: Loại các đoạn đồng-positive (j != i nhưng p_j^+ ∈ R_i) khỏi tập in-batch negatives
    if pos_ids is not None:
        if len(pos_ids) != batch_size:
            raise ValueError(
                f"pos_ids có độ dài {len(pos_ids)} không khớp batch_size={batch_size}"
            )
        if query_positive_id_sets is not None and len(query_positive_id_sets) != batch_size:
            raise ValueError(
                f"query_positive_id_sets có độ dài {len(query_positive_id_sets)} không khớp batch_size={batch_size}"
            )

        mask_rows: list[list[bool]] = []
        for i in range(batch_size):
            known_pos_i = (
                set(query_positive_id_sets[i])
                if query_positive_id_sets is not None
                else set()
            )
            known_pos_i.add(pos_ids[i])
            row_mask = [(j != i and pos_ids[j] in known_pos_i) for j in range(batch_size)]
            mask_rows.append(row_mask)

        false_neg_mask = torch.tensor(mask_rows, dtype=torch.bool, device=in_batch_logits.device)
        if bool(false_neg_mask.any()):
            in_batch_logits = in_batch_logits.masked_fill(false_neg_mask, float("-inf"))

    if hard_neg_emb is not None and hard_neg_emb.numel() > 0:
        if hard_neg_emb.ndim != 3:
            raise ValueError(
                f"hard_neg_emb phải là tensor 3D (B, M, D), nhận được {tuple(hard_neg_emb.shape)}"
            )
        if hard_neg_emb.shape[0] != batch_size or hard_neg_emb.shape[2] != q_norm.shape[1]:
            raise ValueError(
                f"hard_neg_emb {tuple(hard_neg_emb.shape)} không khớp (B={batch_size}, D={q_norm.shape[1]})"
            )
        hn_norm = F.normalize(hard_neg_emb.float(), p=2, dim=-1)  # (B, M, D)
        # Tích vô hướng theo từng mẫu i với M đoạn khó của chính nó: (B, M)
        hard_neg_logits = torch.einsum("bd,bmd->bm", q_norm, hn_norm) / float(temperature)
        logits = torch.cat([in_batch_logits, hard_neg_logits], dim=1)  # (B, B + M)
    else:
        logits = in_batch_logits  # (B, B)

    labels = torch.arange(batch_size, device=logits.device, dtype=torch.long)  # (B,)
    return F.cross_entropy(logits, labels)


def _pool_hidden_states(last_hidden_state: Any, attention_mask: Any, pooling: str = "mean") -> Any:
    """Gộp chuỗi biểu diễn ẩn `(B, L, D)` về `(B, D)` theo `mean` (masked) hoặc `cls`."""
    if pooling == "cls":
        return last_hidden_state[:, 0]
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # (B, L, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                   # (B, D)
    denom = mask.sum(dim=1).clamp(min=1e-9)                          # (B, 1)
    return summed / denom


def build_accumulation_windows(
    indices: Sequence[int],
    *,
    batch_size: int,
    grad_accum: int,
) -> list[list[list[int]]]:
    """Chia danh sách chỉ số mẫu thành các cửa sổ tích lũy gradient gồm tối đa `grad_accum` microbatch."""
    if batch_size < 1:
        raise ValueError(f"batch_size phải >= 1, nhận được {batch_size!r}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum phải >= 1, nhận được {grad_accum!r}")

    microbatches = [
        list(indices[start : start + batch_size])
        for start in range(0, len(indices), batch_size)
    ]
    return [
        microbatches[start : start + grad_accum]
        for start in range(0, len(microbatches), grad_accum)
    ]


def step_optimizer_and_scheduler_amp(
    *,
    optimizer: Any,
    scheduler: Any | None,
    scaler: Any,
    params: Sequence[Any],
    max_grad_norm: float,
    use_amp: bool,
) -> bool:
    """Thực hiện bước cập nhật optimizer dưới AMP và chỉ tăng scheduler khi optimizer thực sự cập nhật (T072).

    Returns:
        `True` nếu optimizer đã cập nhật trọng số (không bị `GradScaler` bỏ qua do tràn `inf`/`nan`).
    """
    import torch

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)

    scale_before = float(scaler.get_scale()) if use_amp else 1.0
    scaler.step(optimizer)
    scaler.update()

    optimizer_stepped = (not use_amp) or (float(scaler.get_scale()) >= scale_before)
    if optimizer_stepped and scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return optimizer_stepped


def save_dpr_checkpoint(
    checkpoint_dir: str | Path,
    *,
    query_encoder: Any,
    passage_encoder: Any,
    tokenizer: Any,
    shared_encoder: bool,
    meta: Mapping[str, Any],
) -> Path:
    """Lưu checkpoint Bi-encoder DPR an toàn (staging + kiểm định trước khi thay bản cũ) (T071, T074).

    Ghi toàn bộ cấu trúc mới vào thư mục tạm cùng thư mục cha, kiểm định đầy đủ cấu hình, trọng số
    và tokenizer bằng `resolve_dpr_checkpoint_layout`; CHỈ khi bản mới hợp lệ mới hoán đổi thay
    `checkpoint_dir` cũ. Nếu xảy ra lỗi ghi giữa chừng, checkpoint cũ vẫn được bảo toàn nguyên vẹn.
    """
    from src.retrieval.dense import resolve_dpr_checkpoint_layout

    ckpt_root = Path(checkpoint_dir).resolve()
    ckpt_root.parent.mkdir(parents=True, exist_ok=True)
    suffix = uuid.uuid4().hex[:8]
    staging_dir = ckpt_root.parent / f".{ckpt_root.name}.staging_{suffix}"
    backup_dir = ckpt_root.parent / f".{ckpt_root.name}.backup_{suffix}"

    try:
        staging_dir.mkdir(parents=True, exist_ok=False)
        if shared_encoder:
            enc_dir = staging_dir / "encoder"
            query_encoder.save_pretrained(enc_dir)
            tokenizer.save_pretrained(enc_dir)
        else:
            q_dir = staging_dir / "query_encoder"
            p_dir = staging_dir / "passage_encoder"
            query_encoder.save_pretrained(q_dir)
            tokenizer.save_pretrained(q_dir)
            passage_encoder.save_pretrained(p_dir)
            tokenizer.save_pretrained(p_dir)

        meta_payload = dict(meta)
        meta_payload["shared_encoder"] = bool(shared_encoder)
        (staging_dir / "dpr_meta.json").write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Kiểm định bản mới trước khi chạm vào checkpoint cũ
        resolve_dpr_checkpoint_layout(staging_dir)

        had_existing = ckpt_root.exists()
        if had_existing:
            shutil.move(str(ckpt_root), str(backup_dir))
        try:
            shutil.move(str(staging_dir), str(ckpt_root))
        except Exception:
            if had_existing and backup_dir.exists() and not ckpt_root.exists():
                shutil.move(str(backup_dir), str(ckpt_root))
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return ckpt_root


def train_dpr_biencoder(
    config: Mapping[str, Any],
    *,
    train_samples: Sequence[Mapping[str, Any]],
    corpus: Mapping[str, Mapping[str, Any]],
    negative_corpus: Mapping[str, Mapping[str, Any]] | None = None,
    excluded_wiki_titles: Iterable[str] | None = None,
    excluded_chunk_ids: Iterable[str] | None = None,
    wandb_run: Any | None = None,
    mock_mode: bool = False,
) -> dict[str, Any]:
    """Huấn luyện Bi-encoder DPR (`vinai/phobert-base-v2`) bằng vòng lặp PyTorch tự cài đặt.

    Args:
        config: Cấu hình nạp từ `configs/retrieval.yaml` (đọc khối `dpr`, `bm25`, `experiment`).
        train_samples: Tập mẫu huấn luyện sạch (không chứa `wiki_test`/`law_test`).
        corpus: Kho tài liệu chuẩn hóa `{chunk_id: CorpusChunk}` để tra cứu `positive_ids` của train.
        negative_corpus: Kho âm sạch đã loại bỏ mọi đoạn `val`/`test` (nếu truyền trực tiếp).
        excluded_wiki_titles: Tập tiêu đề Wiki `val`/`test` cần loại khỏi kho âm khi `negative_corpus=None`.
        excluded_chunk_ids: Tập `chunk_id` `val`/`test` cần loại khỏi kho âm khi `negative_corpus=None`.
        wandb_run: Đối tượng `wandb.Run` tùy chọn để ghi nhật ký loss/lr.
        mock_mode: Nếu `True`, chạy kiểm tra nhanh quy trình mining BM25 + InfoNCE loss không tải mô hình lớn.

    Returns:
        Từ điển thống kê quá trình huấn luyện và đường dẫn checkpoint đã lưu.
    """
    exp_cfg = config.get("experiment", {})
    bm25_cfg = config.get("bm25", {})
    dpr_cfg = config.get("dpr", {})

    seed = int(exp_cfg.get("seed", 42))
    base_model = str(dpr_cfg.get("base_model", "vinai/phobert-base-v2"))
    shared_encoder = bool(dpr_cfg.get("shared_encoder", False))
    word_segment = bool(dpr_cfg.get("word_segment", True))
    word_segmenter: SegmenterBackend = dpr_cfg.get("word_segmenter", "auto")
    max_len = int(dpr_cfg.get("max_len", 256))
    pooling = str(dpr_cfg.get("pooling", "mean"))
    temperature = float(dpr_cfg.get("temperature", 0.05))
    num_hard_negatives = int(dpr_cfg.get("hard_negatives", 2))
    hard_negative_pool_k = int(dpr_cfg.get("hard_negative_pool_k", 30))
    batch_size = int(dpr_cfg.get("batch_size", 16))
    grad_accum = max(1, int(dpr_cfg.get("gradient_accumulation_steps", 4)))
    learning_rate = float(dpr_cfg.get("learning_rate", 2.0e-5))
    weight_decay = float(dpr_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(dpr_cfg.get("warmup_ratio", 0.1))
    num_epochs = int(dpr_cfg.get("num_epochs", 3))
    fp16 = bool(dpr_cfg.get("fp16", True))
    max_grad_norm = float(dpr_cfg.get("max_grad_norm", 1.0))
    logging_steps = max(1, int(dpr_cfg.get("logging_steps", 20)))
    checkpoint_dir = Path(dpr_cfg.get("checkpoint_dir", "checkpoints/dpr"))

    # T069 & T073: Xây dựng kho âm sạch (loại bỏ toàn bộ đoạn ViQuAD val/test & kiểm tra xung đột ID)
    train_positive_ids = {
        str(pid)
        for s in train_samples
        if not bool(s.get("is_impossible", False))
        for pid in s.get("positive_ids", [])
    }
    train_wiki_positive_ids = {
        str(pid)
        for s in train_samples
        if str(s.get("domain", "")) == "wiki" and not bool(s.get("is_impossible", False))
        for pid in s.get("positive_ids", [])
    }
    if negative_corpus is not None:
        mining_corpus = dict(negative_corpus)
    elif excluded_wiki_titles is not None or excluded_chunk_ids is not None:
        mining_corpus = filter_training_corpus_for_negatives(
            corpus,
            excluded_wiki_titles=excluded_wiki_titles,
            excluded_chunk_ids=excluded_chunk_ids,
            keep_chunk_ids=train_positive_ids,
            train_wiki_positive_ids=train_wiki_positive_ids,
        )
    else:
        mining_corpus = dict(corpus)

    # 1. Dựng BM25 CHỈ trên kho âm sạch `mining_corpus` để khai thác BM25 hard negatives
    if not mock_mode:
        print(
            f"[DPR] Bước 1/3: Đang lập chỉ mục BM25 trên {len(mining_corpus)} đoạn sạch...",
            flush=True,
        )
    bm25 = BM25Retriever(
        list(mining_corpus.values()),
        k1=float(bm25_cfg.get("k1", 1.5)),
        b=float(bm25_cfg.get("b", 0.75)),
        tokenizer_mode=bm25_cfg.get("tokenizer", "syllable"),
        word_segmenter=bm25_cfg.get("word_segmenter", "auto"),
        include_title=bool(bm25_cfg.get("include_title", True)),
    )
    if not mock_mode:
        print(
            f"[DPR] Bước 2/3: Đang khai thác BM25 hard negatives cho {len(train_samples)} mẫu...",
            flush=True,
        )
    examples = mine_bm25_hard_negatives(
        train_samples,
        corpus,
        bm25,
        num_hard_negatives=num_hard_negatives,
        pool_k=hard_negative_pool_k,
        seed=seed,
        negative_corpus=mining_corpus,
    )
    if not examples:
        raise ValueError("Không có mẫu huấn luyện DPR hợp lệ nào (thiếu positive_ids trong corpus)")
    if not mock_mode:
        print(
            f"[DPR] Bước 3/3: Đã khai thác {len(examples)} mẫu huấn luyện; bắt đầu huấn luyện PyTorch...",
            flush=True,
        )

    if mock_mode:
        try:
            import torch

            torch.manual_seed(seed)
            b_size = min(4, len(examples))
            m_negs = len(examples[0].hard_negative_texts)
            q_emb = torch.randn(b_size, 16, requires_grad=True)
            p_emb = torch.randn(b_size, 16, requires_grad=True)
            hn_emb = torch.randn(b_size, m_negs, 16, requires_grad=True) if m_negs > 0 else None
            loss = compute_infonce_loss(
                q_emb,
                p_emb,
                hn_emb,
                temperature=temperature,
                pos_ids=[ex.positive_id for ex in examples[:b_size]],
                query_positive_id_sets=[set(ex.positive_ids) for ex in examples[:b_size]],
            )
            loss.backward()
            mock_loss = float(loss.item())
        except ImportError:
            mock_loss = 0.0

        return {
            "mode": "mock",
            "base_model": base_model,
            "num_examples": len(examples),
            "num_mining_corpus_chunks": len(mining_corpus),
            "hard_negatives_per_example": len(examples[0].hard_negative_texts),
            "mock_infonce_loss": round(mock_loss, 6),
        }

    # 2. Huấn luyện đầy đủ trên PyTorch + Transformers (vừa 1 GPU T4 15 GB VRAM)
    import torch
    from torch.optim import AdamW
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(fp16 and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    query_encoder = AutoModel.from_pretrained(base_model).to(device)
    passage_encoder = (
        query_encoder if shared_encoder else AutoModel.from_pretrained(base_model).to(device)
    )

    def _prepare_text(text: str) -> str:
        return (
            segment_vietnamese_words(text, backend=word_segmenter)
            if word_segment
            else normalize_nfc(text)
        )

    def _encode_batch(model: Any, texts: list[str]) -> Any:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**encoded)
        return _pool_hidden_states(
            outputs.last_hidden_state, encoded["attention_mask"], pooling=pooling
        )

    params = (
        list(query_encoder.parameters())
        if shared_encoder
        else list(query_encoder.parameters()) + list(passage_encoder.parameters())
    )
    optimizer = AdamW(params, lr=learning_rate, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(examples) / batch_size))
    total_opt_steps = max(1, math.ceil(steps_per_epoch / grad_accum) * num_epochs)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(seed)
    global_opt_step = 0
    skipped_amp_steps = 0
    last_epoch_avg_loss = 0.0

    for epoch in range(1, num_epochs + 1):
        query_encoder.train()
        passage_encoder.train()

        order = list(range(len(examples)))
        rng.shuffle(order)

        # T072: Chia thành các cửa sổ tích lũy để chuẩn hóa gradient theo đúng số mẫu thực tế
        windows = build_accumulation_windows(order, batch_size=batch_size, grad_accum=grad_accum)
        optimizer.zero_grad(set_to_none=True)

        epoch_weighted_loss_sum = 0.0
        epoch_sample_count = 0

        for window in windows:
            window_total_samples = sum(len(mb) for mb in window)
            if window_total_samples <= 0:
                continue

            window_loss_value = 0.0
            for mb_indices in window:
                batch_examples = [examples[i] for i in mb_indices]
                b_curr = len(batch_examples)

                q_texts = [_prepare_text(ex.query_text) for ex in batch_examples]
                p_texts = [_prepare_text(ex.positive_text) for ex in batch_examples]
                batch_pos_ids = [ex.positive_id for ex in batch_examples]
                batch_pos_sets = [set(ex.positive_ids) for ex in batch_examples]

                min_negs = min(len(ex.hard_negative_texts) for ex in batch_examples)
                hn_flat: list[str] = []
                if min_negs > 0:
                    for ex in batch_examples:
                        for neg_t in ex.hard_negative_texts[:min_negs]:
                            hn_flat.append(_prepare_text(neg_t))

                with torch.amp.autocast("cuda", enabled=use_amp):
                    q_emb = _encode_batch(query_encoder, q_texts)           # (B, D)
                    p_emb = _encode_batch(passage_encoder, p_texts)         # (B, D)
                    if min_negs > 0:
                        hn_emb_flat = _encode_batch(passage_encoder, hn_flat)  # (B * M, D)
                        hn_emb = hn_emb_flat.view(b_curr, min_negs, -1)        # (B, M, D)
                    else:
                        hn_emb = None

                    raw_loss = compute_infonce_loss(
                        q_emb,
                        p_emb,
                        hn_emb,
                        temperature=temperature,
                        pos_ids=batch_pos_ids,
                        query_positive_id_sets=batch_pos_sets,
                    )
                    # Chuẩn hóa theo tỷ lệ số mẫu thực tế trong cửa sổ tích lũy hiện tại
                    sample_weight = float(b_curr) / float(window_total_samples)
                    scaled_loss = raw_loss * sample_weight

                scaler.scale(scaled_loss).backward()
                raw_loss_val = float(raw_loss.item())
                window_loss_value += raw_loss_val * sample_weight
                epoch_weighted_loss_sum += raw_loss_val * b_curr
                epoch_sample_count += b_curr

            stepped = step_optimizer_and_scheduler_amp(
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                params=params,
                max_grad_norm=max_grad_norm,
                use_amp=use_amp,
            )
            if stepped:
                global_opt_step += 1
                if wandb_run is not None and global_opt_step % logging_steps == 0:
                    wandb_run.log(
                        {
                            "train/loss": window_loss_value,
                            "train/lr": float(scheduler.get_last_lr()[0]),
                            "train/epoch": epoch,
                            "train/step": global_opt_step,
                        }
                    )
            else:
                skipped_amp_steps += 1

        last_epoch_avg_loss = epoch_weighted_loss_sum / float(max(1, epoch_sample_count))
        print(
            f"[DPR] Epoch {epoch}/{num_epochs} xong | avg_loss={last_epoch_avg_loss:.4f} "
            f"| opt_steps={global_opt_step} | skipped_amp={skipped_amp_steps}",
            flush=True,
        )
        if wandb_run is not None:
            wandb_run.log({"train/epoch_loss": last_epoch_avg_loss, "train/epoch": epoch})

    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    # 3. Lưu checkpoint sạch layout & đủ metadata (gồm word_segmenter) tương thích DenseRetriever (T071)
    meta = {
        "base_model": base_model,
        "shared_encoder": shared_encoder,
        "word_segment": word_segment,
        "word_segmenter": word_segmenter,
        "max_len": max_len,
        "pooling": pooling,
        "temperature": temperature,
        "hard_negatives": num_hard_negatives,
        "num_examples": len(examples),
        "num_mining_corpus_chunks": len(mining_corpus),
        "num_epochs": num_epochs,
        "global_opt_steps": global_opt_step,
        "skipped_amp_steps": skipped_amp_steps,
        "final_epoch_avg_loss": round(last_epoch_avg_loss, 6),
        "peak_vram_gb": peak_vram_gb,
    }
    save_dpr_checkpoint(
        checkpoint_dir,
        query_encoder=query_encoder,
        passage_encoder=passage_encoder,
        tokenizer=tokenizer,
        shared_encoder=shared_encoder,
        meta=meta,
    )

    return {
        "mode": "full",
        "checkpoint_dir": str(checkpoint_dir),
        **meta,
    }
