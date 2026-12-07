"""Kiểm thử đơn vị cho phân hệ truy hồi và độ đo đánh giá truy hồi (T011).

Người sở hữu: Nguyễn Bảo Duy

Bao phủ kiểm thử:
1. Cấu hình YAML `configs/corpus.yaml` và `configs/retrieval.yaml` (T012, T013).
2. Chuẩn hóa Unicode NFC và tách đơn vị từ tiếng Việt `syllable` / `word` (T014).
3. Các hàm đánh giá truy hồi tự cài đặt `recall_at_k`, `reciprocal_rank_at_k`,
   `evaluate_retrieval` báo cáo tách biệt theo miền (T015).
4. Bảo toàn tiêu đề gốc khi cắt đoạn văn bản dài (T016).
5. Tách tập tất định và kiểm định chống rò rỉ dữ liệu đa miền (T017).
6. Chỉ mục ngược, công thức Robertson-Zaragoza IDF và điểm BM25 tự cài đặt (T018).
7. Hợp nhất thứ hạng nghịch đảo có trọng số Hybrid RRF tự cài đặt (T021).
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import pytest

from src.runtime import load_config, validate_corpus_chunk

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_CONFIG_PATH = REPO_ROOT / "configs" / "corpus.yaml"
RETRIEVAL_CONFIG_PATH = REPO_ROOT / "configs" / "retrieval.yaml"


# ---------------------------------------------------------------------------
# 1. Cấu hình YAML (T012, T013)
# ---------------------------------------------------------------------------


def test_corpus_yaml_config_has_required_keys() -> None:
    cfg = load_config(CORPUS_CONFIG_PATH)
    assert "experiment" in cfg and "seed" in cfg["experiment"]
    assert "wandb" in cfg and "project" in cfg["wandb"]

    for key in ("raw_dir", "processed_dir", "wiki_distractors", "chunk_size", "chunk_overlap", "val_ratio"):
        assert key in cfg, f"configs/corpus.yaml thiếu khóa bắt buộc {key!r}"

    assert cfg["chunk_size"] > cfg["chunk_overlap"] >= 0
    assert 0.0 < cfg["val_ratio"] < 0.5


def test_retrieval_yaml_config_has_required_keys() -> None:
    cfg = load_config(RETRIEVAL_CONFIG_PATH)
    assert "experiment" in cfg and "seed" in cfg["experiment"]
    assert "wandb" in cfg and "project" in cfg["wandb"]

    assert cfg["bm25"]["k1"] > 0
    assert 0.0 <= cfg["bm25"]["b"] <= 1.0
    assert cfg["bm25"]["tokenizer"] in {"syllable", "word"}

    assert cfg["dense"]["model_name"] == "BAAI/bge-m3"
    assert cfg["dpr"]["base_model"] == "vinai/phobert-base-v2"
    assert cfg["dpr"]["temperature"] > 0
    assert cfg["dpr"]["hard_negatives"] >= 1

    assert cfg["hybrid"]["k_rrf"] > 0
    assert cfg["hybrid"]["w_bm25"] >= 0 and cfg["hybrid"]["w_dense"] >= 0
    assert cfg["reranker"]["model_name"] == "BAAI/bge-reranker-v2-m3"
    assert list(cfg["eval"]["ks"]) == [1, 5, 10, 20]


# ---------------------------------------------------------------------------
# 2. Chuẩn hóa Unicode NFC & tách đơn vị từ tiếng Việt (T014)
# ---------------------------------------------------------------------------


def test_tokenizer_nfc_and_syllable_mode() -> None:
    from src.retrieval.tokenizers import normalize_nfc, tokenize_syllable

    # Chuỗi NFD phân tách dấu phải được đưa về NFC chuẩn
    decomposed = unicodedata.normalize("NFD", "Đại học Quốc gia Hà Nội — Nghị định 97/CP!")
    normalized = normalize_nfc(decomposed)
    assert normalized == unicodedata.normalize("NFC", normalized)

    tokens = tokenize_syllable(decomposed)
    assert tokens == ["đại", "học", "quốc", "gia", "hà", "nội", "nghị", "định", "97", "cp"]
    assert tokenize_syllable("   !!! ??? ... ") == []


def test_tokenizer_word_mode_preserves_compound_words() -> None:
    from src.retrieval.tokenizers import VietnameseTokenizer, tokenize_word

    def _fake_segmenter(text: str) -> str:
        return "Đại_học Quốc_gia Hà_Nội thành_lập năm 1993 ."

    tokens = tokenize_word("Đại học Quốc gia Hà Nội thành lập năm 1993.", segmenter=_fake_segmenter)
    assert tokens == ["đại_học", "quốc_gia", "hà_nội", "thành_lập", "năm", "1993"]

    tok = VietnameseTokenizer(mode="syllable")
    assert tok.tokenize("Sông Hồng, Việt Nam.") == ["sông", "hồng", "việt", "nam"]

    with pytest.raises(ValueError):
        VietnameseTokenizer(mode="unknown_mode")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Độ đo đánh giá truy hồi Recall@1/5/10/20 và MRR@10 (T015)
# ---------------------------------------------------------------------------


def test_recall_at_k_math_exact() -> None:
    from src.evaluation.retrieval_metrics import recall_at_k

    ranked = ["d1", "d2", "d3", "d4", "d5", "d6"]
    # 1 đoạn dương tính ở vị trí thứ 3
    assert recall_at_k(ranked, {"d3"}, k=1) == pytest.approx(0.0)
    assert recall_at_k(ranked, {"d3"}, k=5) == pytest.approx(1.0)

    # 2 đoạn dương tính ở vị trí 2 và 6
    assert recall_at_k(ranked, {"d2", "d6"}, k=1) == pytest.approx(0.0)
    assert recall_at_k(ranked, {"d2", "d6"}, k=5) == pytest.approx(0.5)
    assert recall_at_k(ranked, {"d2", "d6"}, k=10) == pytest.approx(1.0)

    # Trùng lặp trong ranked không được làm Recall vượt quá 1.0
    assert recall_at_k(["d2", "d2", "d2"], {"d2", "d6"}, k=3) == pytest.approx(0.5)

    with pytest.raises(ValueError):
        recall_at_k(ranked, {"d1"}, k=0)


def test_reciprocal_rank_at_k_math_exact() -> None:
    from src.evaluation.retrieval_metrics import reciprocal_rank_at_k

    ranked = [f"d{i}" for i in range(1, 15)]
    assert reciprocal_rank_at_k(ranked, {"d1"}, k=10) == pytest.approx(1.0)
    assert reciprocal_rank_at_k(ranked, {"d4", "d8"}, k=10) == pytest.approx(0.25)
    # Đoạn đúng đứng hạng 11 nằm ngoài k=10 -> RR@10 = 0.0
    assert reciprocal_rank_at_k(ranked, {"d11"}, k=10) == pytest.approx(0.0)
    assert reciprocal_rank_at_k([], {"d1"}, k=10) == pytest.approx(0.0)


def test_evaluate_retrieval_separates_domains_and_skips_empty_positives() -> None:
    from src.evaluation.retrieval_metrics import evaluate_retrieval

    predictions = {
        "q_wiki_1": ["w1", "w2", "w3"],
        "q_wiki_2": ["w9", "w8", "w7", "w6", "w5", "w2"],
        "q_wiki_imp": ["w1", "w2"],  # positive_ids rỗng -> phải bỏ qua khi tính truy hồi
        "q_law_1": ["l2", "l1", "l3"],
    }
    ground_truth = {
        "q_wiki_1": {"w1"},       # R@1=1, R@5=1, R@10=1, R@20=1, RR@10=1.0
        "q_wiki_2": {"w2"},       # R@1=0, R@5=0, R@10=1, R@20=1, RR@10=1/6
        "q_wiki_imp": set(),      # bỏ qua
        "q_law_1": {"l1"},        # R@1=0, R@5=1, R@10=1, R@20=1, RR@10=0.5
    }
    domains = {
        "q_wiki_1": "wiki",
        "q_wiki_2": "wiki",
        "q_wiki_imp": "wiki",
        "q_law_1": "law",
    }

    report = evaluate_retrieval(
        predictions=predictions,
        ground_truth=ground_truth,
        domains=domains,
        ks=(1, 5, 10, 20),
        mrr_k=10,
    )

    assert set(report.keys()) == {"overall", "wiki", "law"}

    # Wiki (2 mẫu hợp lệ)
    assert report["wiki"]["Recall@1"] == pytest.approx(0.5)
    assert report["wiki"]["Recall@5"] == pytest.approx(0.5)
    assert report["wiki"]["Recall@10"] == pytest.approx(1.0)
    assert report["wiki"]["Recall@20"] == pytest.approx(1.0)
    assert report["wiki"]["MRR@10"] == pytest.approx((1.0 + 1.0 / 6.0) / 2.0)

    # Law (1 mẫu hợp lệ)
    assert report["law"]["Recall@1"] == pytest.approx(0.0)
    assert report["law"]["Recall@5"] == pytest.approx(1.0)
    assert report["law"]["Recall@10"] == pytest.approx(1.0)
    assert report["law"]["MRR@10"] == pytest.approx(0.5)

    # Overall (3 mẫu hợp lệ)
    assert report["overall"]["Recall@1"] == pytest.approx(1.0 / 3.0)
    assert report["overall"]["Recall@5"] == pytest.approx(2.0 / 3.0)
    assert report["overall"]["Recall@10"] == pytest.approx(1.0)
    assert report["overall"]["MRR@10"] == pytest.approx((1.0 + 1.0 / 6.0 + 0.5) / 3.0)


# ---------------------------------------------------------------------------
# 4. Chỉ mục ngược & công thức điểm BM25 tự cài đặt (Wave 3 - T018)
# ---------------------------------------------------------------------------


def test_bm25_inverted_index_and_exact_score() -> None:
    """Kiểm định inverted index, Robertson-Zaragoza IDF và điểm Okapi BM25 tính tay."""
    from src.retrieval.bm25 import BM25Retriever

    chunks = [
        {
            "id": "wiki_1_0",
            "title": "A",
            "text": "hà nội hà nội việt nam",
            "domain": "wiki",
            "source": "test",
        },
        {
            "id": "wiki_2_0",
            "title": "B",
            "text": "sài gòn việt nam",
            "domain": "wiki",
            "source": "test",
        },
        {
            "id": "wiki_3_0",
            "title": "C",
            "text": "đà nẵng miền trung",
            "domain": "wiki",
            "source": "test",
        },
    ]
    k1, b = 1.5, 0.75
    retriever = BM25Retriever(chunks, k1=k1, b=b, tokenizer_mode="syllable", include_title=False)

    # Kiểm tra inverted index cho từ "hà" (chỉ xuất hiện 2 lần ở tài liệu đầu tiên)
    assert "hà" in retriever.inverted_index
    postings_ha = dict(retriever.inverted_index["hà"])
    assert postings_ha == {0: 2}

    # Kiểm tra Robertson-Zaragoza IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
    n_docs = 3
    df_ha = 1
    expected_idf_ha = math.log(1.0 + (n_docs - df_ha + 0.5) / (df_ha + 0.5))
    assert retriever.idf["hà"] == pytest.approx(expected_idf_ha)

    # Kiểm tra điểm BM25 tính tay cho truy vấn đơn "hà"
    # Độ dài 3 tài liệu lần lượt là 6, 4, 4 -> avgdl = 14 / 3
    avgdl = 14.0 / 3.0
    dl_0 = 6.0
    tf_0 = 2.0
    expected_score = expected_idf_ha * (tf_0 * (k1 + 1.0)) / (
        tf_0 + k1 * (1.0 - b + b * dl_0 / avgdl)
    )

    results = retriever.retrieve("hà", k=3)
    assert len(results) == 1
    assert results[0][0] == "wiki_1_0"
    assert results[0][1] == pytest.approx(expected_score, rel=1e-6)


# ---------------------------------------------------------------------------
# 5. Hợp nhất thứ hạng Hybrid RRF có trọng số (Wave 3 - T021)
# ---------------------------------------------------------------------------


def test_hybrid_rrf_weighted_fusion_exact_score() -> None:
    """Kiểm định công thức Score_RRF(d) = w_bm25/(k_rrf + r_bm25) + w_dense/(k_rrf + r_dense)."""
    from src.retrieval.hybrid import HybridRRFRetriever

    class _StubRetriever:
        def __init__(self, ranked: list[tuple[str, float]]) -> None:
            self._ranked = ranked

        def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
            if not query.strip():
                return []
            return self._ranked[:k]

    bm25_stub = _StubRetriever([("d1", 10.0), ("d2", 5.0)])
    dense_stub = _StubRetriever([("d2", 0.9), ("d3", 0.8)])

    k_rrf = 60
    w_bm25, w_dense = 0.4, 0.6
    hybrid = HybridRRFRetriever(
        bm25_retriever=bm25_stub,
        dense_retriever=dense_stub,
        k_rrf=k_rrf,
        w_bm25=w_bm25,
        w_dense=w_dense,
    )

    results = dict(hybrid.retrieve("câu hỏi thử nghiệm", k=3))
    expected_d2 = w_bm25 / (k_rrf + 2) + w_dense / (k_rrf + 1)
    expected_d1 = w_bm25 / (k_rrf + 1)
    expected_d3 = w_dense / (k_rrf + 2)

    assert results["d2"] == pytest.approx(expected_d2, rel=1e-6)
    assert results["d1"] == pytest.approx(expected_d1, rel=1e-6)
    assert results["d3"] == pytest.approx(expected_d3, rel=1e-6)

    # d2 xuất hiện ở cả hai bộ truy hồi nên phải đứng hạng 1
    ordered_ids = [cid for cid, _ in hybrid.retrieve("câu hỏi thử nghiệm", k=3)]
    assert ordered_ids[0] == "d2"


# ---------------------------------------------------------------------------
# 6. Bảo toàn tiêu đề khi cắt đoạn văn bản dài (Wave 2 - T016)
# ---------------------------------------------------------------------------


def test_chunker_preserves_title_across_long_document() -> None:
    """Văn bản dài bị cắt thành nhiều đoạn con nhưng mọi đoạn đều giữ nguyên tiêu đề gốc."""
    from src.retrieval.chunker import chunk_document

    long_text = " ".join(f"từ_{i}" for i in range(650))
    title = "Luật Giáo dục đại học - Điều 38"
    chunks = chunk_document(
        doc_id="01824",
        title=title,
        text=long_text,
        domain="law",
        source="GreenNode/zalo-ai-legal-text-retrieval-vn",
        chunk_size=256,
        chunk_overlap=50,
    )

    assert len(chunks) >= 3
    seen_ids: set[str] = set()
    for idx, chunk in enumerate(chunks):
        validated = validate_corpus_chunk(chunk)
        assert validated["title"] == title
        assert validated["domain"] == "law"
        assert validated["id"] == f"law_01824_{idx}"
        assert validated["id"] not in seen_ids
        seen_ids.add(validated["id"])

    # Kiểm tra có phần chồng lấp giữa đoạn 0 và đoạn 1
    words_0 = chunks[0]["text"].split()
    words_1 = chunks[1]["text"].split()
    assert words_0[-1] in words_1


# ---------------------------------------------------------------------------
# 7. Chia tập tất định & kiểm định chống rò rỉ dữ liệu (Wave 2 - T017)
# ---------------------------------------------------------------------------


def test_deterministic_wiki_split_and_anti_leakage_assertions() -> None:
    """Thuật toán tách wiki_val theo title tất định và phát hiện rò rỉ train/val/test."""
    from src.retrieval.corpus_builder import assert_no_data_leakage, split_wiki_titles

    titles = [f"Bài viết {i:02d}" for i in range(20)]
    train_a, val_a = split_wiki_titles(titles, val_ratio=0.10, seed=42)
    train_b, val_b = split_wiki_titles(list(reversed(titles)), val_ratio=0.10, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    assert len(val_a) == 2
    assert set(train_a).isdisjoint(set(val_a))

    # Trường hợp sạch -> không ném lỗi
    assert_no_data_leakage(
        wiki_train_titles=train_a,
        wiki_val_titles=val_a,
        law_train_questions=["Học phí là gì?"],
        law_val_questions=["Thời giờ làm việc tối đa?"],
        law_test_questions=["Biển báo tạm thời ưu tiên thế nào?"],
        eval_positive_ids=["wiki_0_0", "law_1_0"],
        corpus_ids={"wiki_0_0", "law_1_0"},
    )

    # Rò rỉ tiêu đề wiki giữa train và val -> bắt buộc lỗi
    with pytest.raises((AssertionError, ValueError)):
        assert_no_data_leakage(
            wiki_train_titles=["Bài A", "Bài B"],
            wiki_val_titles=["Bài B"],
            law_train_questions=[],
            law_val_questions=[],
            law_test_questions=[],
            eval_positive_ids=[],
            corpus_ids=set(),
        )

    # Rò rỉ câu hỏi law giữa train và test -> bắt buộc lỗi
    with pytest.raises((AssertionError, ValueError)):
        assert_no_data_leakage(
            wiki_train_titles=["Bài A"],
            wiki_val_titles=["Bài B"],
            law_train_questions=["Học phí là gì?"],
            law_val_questions=[],
            law_test_questions=["  học phí là gì?  "],
            eval_positive_ids=[],
            corpus_ids=set(),
        )

    # positive_ids không tồn tại trong corpus -> bắt buộc lỗi
    with pytest.raises((AssertionError, ValueError)):
        assert_no_data_leakage(
            wiki_train_titles=["Bài A"],
            wiki_val_titles=["Bài B"],
            law_train_questions=[],
            law_val_questions=[],
            law_test_questions=[],
            eval_positive_ids=["wiki_missing_0"],
            corpus_ids={"wiki_0_0"},
        )


# ---------------------------------------------------------------------------
# 8. Ca hồi quy Phase 7 Convergence (T062, T063, T064, T065)
# ---------------------------------------------------------------------------


def _make_mini_pipeline_dirs(
    tmp_path: Path,
    *,
    wiki_train_rows: list[dict],
    wiki_val_rows: list[dict],
    edu_enabled: bool = False,
    edu_text: str | None = None,
    edu_eval_rows: list[dict] | None = None,
) -> dict:
    """Tạo bộ thư mục thô nhỏ trong tmp_path để kiểm định end-to-end build_corpus_pipeline."""
    from src.runtime import save_jsonl

    viquad_dir = tmp_path / "raw" / "viquad"
    zalo_dir = tmp_path / "raw" / "zalo_legal"
    out_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"

    save_jsonl(viquad_dir / "train.jsonl", wiki_train_rows)
    save_jsonl(viquad_dir / "validation.jsonl", wiki_val_rows)

    save_jsonl(
        zalo_dir / "corpus.jsonl",
        [
            {"_id": "d1", "title": "Luật A - Điều 1", "text": "Điều 1 quy định về học phí đại học."},
            {"_id": "d2", "title": "Luật B - Điều 2", "text": "Điều 2 quy định về thời giờ làm việc."},
            {"_id": "d3", "title": "Luật C - Điều 3", "text": "Điều 3 quy định về báo hiệu đường bộ."},
        ],
    )
    save_jsonl(
        zalo_dir / "queries.jsonl",
        [
            {"_id": "zq1", "text": "Học phí đại học quy định ở đâu?"},
            {"_id": "zq2", "text": "Thời giờ làm việc quy định ở đâu?"},
            {"_id": "zq3", "text": "Báo hiệu đường bộ quy định ở đâu?"},
        ],
    )
    save_jsonl(
        zalo_dir / "qrels_train.jsonl",
        [
            {"query-id": "zq1", "corpus-id": "d1", "score": 1},
            {"query-id": "zq2", "corpus-id": "d2", "score": 1},
        ],
    )
    save_jsonl(
        zalo_dir / "qrels_test.jsonl",
        [{"query-id": "zq3", "corpus-id": "d3", "score": 1}],
    )

    edu_input_path = tmp_path / "raw" / "edu" / "qd3626.txt"
    if edu_text is not None:
        edu_input_path.parent.mkdir(parents=True, exist_ok=True)
        edu_input_path.write_text(edu_text, encoding="utf-8")

    edu_eval_input_path: str | None = None
    if edu_eval_rows is not None:
        eval_file = tmp_path / "raw" / "edu" / "edu_eval.jsonl"
        save_jsonl(eval_file, edu_eval_rows)
        edu_eval_input_path = str(eval_file)

    return {
        "experiment": {"name": "test-build", "seed": 42, "output_dir": str(tmp_path / "out")},
        "chunk_size": 384,
        "chunk_overlap": 50,
        "wiki_distractors": 0,
        "val_ratio": 0.5,
        "sources": {
            "wiki": {"viquad_dir": str(viquad_dir), "viquad_source_name": "taidng/UIT-ViQuAD2.0"},
            "law": {"zalo_dir": str(zalo_dir), "source_name": "GreenNode/zalo-ai-legal-text-retrieval-vn"},
            "edu": {
                "enabled": edu_enabled,
                "input_path": str(edu_input_path),
                "eval_input_path": edu_eval_input_path,
                "source_name": "QĐ 3626/QĐ-ĐHQGHN",
                "title_prefix": "Quy chế đào tạo ĐHQGHN (QĐ 3626)",
            },
        },
        "outputs": {
            "corpus_path": str(out_dir / "corpus.jsonl"),
            "wiki_train_qa_path": str(out_dir / "wiki_train_qa.jsonl"),
            "wiki_val_path": str(out_dir / "wiki_val.jsonl"),
            "wiki_test_path": str(out_dir / "wiki_test.jsonl"),
            "law_train_path": str(out_dir / "law_train.jsonl"),
            "law_val_path": str(out_dir / "law_val.jsonl"),
            "law_test_path": str(out_dir / "law_test.jsonl"),
            "edu_eval_path": str(out_dir / "edu_eval.jsonl"),
            "wiki_val_titles_path": str(splits_dir / "wiki_val_titles.txt"),
            "wiki_test_qids_path": str(splits_dir / "wiki_test_qids.txt"),
            "law_val_qids_path": str(splits_dir / "law_val_qids.txt"),
            "law_test_qids_path": str(splits_dir / "law_test_qids.txt"),
        },
    }


def test_t062_pipeline_blocks_wiki_train_test_title_overlap(tmp_path: Path) -> None:
    """T062: build_corpus_pipeline chặn xuất dữ liệu khi Wiki train và test giao tiêu đề."""
    from src.retrieval.corpus_builder import build_corpus_pipeline

    cfg = _make_mini_pipeline_dirs(
        tmp_path,
        wiki_train_rows=[
            {
                "id": "tr_1",
                "title": "Bài Trùng",
                "context": "Nội dung bài trùng chứa đáp án X.",
                "question": "Đáp án là gì?",
                "answers": {"text": ["đáp án X"]},
                "is_impossible": False,
            },
            {
                "id": "tr_2",
                "title": "Bài Riêng Train",
                "context": "Nội dung bài riêng chứa đáp án Y.",
                "question": "Đáp án bài riêng là gì?",
                "answers": {"text": ["đáp án Y"]},
                "is_impossible": False,
            },
        ],
        wiki_val_rows=[
            {
                "id": "te_1",
                "title": "Bài Trùng",
                "context": "Nội dung bài trùng chứa đáp án X.",
                "question": "Câu hỏi kiểm thử?",
                "answers": {"text": ["đáp án X"]},
                "is_impossible": False,
            }
        ],
    )

    with pytest.raises(AssertionError, match="wiki_train và wiki_test|wiki_val và wiki_test"):
        build_corpus_pipeline(cfg, mock_mode=False)

    assert not Path(cfg["outputs"]["corpus_path"]).exists()


def test_t063_boundary_spanning_answer_and_missing_answer_evidence(tmp_path: Path) -> None:
    """T063: Đáp án vắt ranh giới được tạo đoạn bảo toàn; đáp án không tồn tại hoặc thiếu nhãn báo lỗi."""
    from src.retrieval.corpus_builder import build_viquad_domain
    from src.runtime import save_jsonl

    # Ngữ cảnh dài 18 từ; với chunk_size=10, chunk_overlap=2 -> chunk 0 = [0..9], chunk 1 = [8..17]
    # Đáp án 5 từ nằm ở vị trí 7..11 bị cắt ngang ở cả hai chunk!
    words = [f"w{i}" for i in range(18)]
    spanning_answer = " ".join(words[7:12])
    context = " ".join(words)

    viquad_dir = tmp_path / "vq_span"
    save_jsonl(
        viquad_dir / "train.jsonl",
        [
            {
                "id": "q_span",
                "title": "Bài Vắt Ranh Giới",
                "context": context,
                "question": "Đáp án vắt ranh giới là gì?",
                "answers": {"text": [spanning_answer]},
                "is_impossible": False,
            },
            {
                "id": "q_ok",
                "title": "Bài Bình Thường",
                "context": "Hà Nội là thủ đô của Việt Nam.",
                "question": "Thủ đô Việt Nam là đâu?",
                "answers": {"text": ["Hà Nội"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(
        viquad_dir / "validation.jsonl",
        [
            {
                "id": "q_test",
                "title": "Bài Test Riêng",
                "context": "Vịnh Hạ Long thuộc tỉnh Quảng Ninh.",
                "question": "Vịnh Hạ Long ở tỉnh nào?",
                "answers": {"text": ["Quảng Ninh"]},
                "is_impossible": False,
            }
        ],
    )

    res = build_viquad_domain(viquad_dir, chunk_size=10, chunk_overlap=2, val_ratio=0.5, seed=42)
    chunk_map = {c["id"]: c for c in res["chunks"]}
    all_samples = {s["qid"]: s for s in (res["wiki_train_qa"] + res["wiki_val"])}
    span_sample = all_samples["q_span"]

    # Phải có đúng 1 positive chunk bảo toàn nguyên vẹn đáp án vắt ranh giới (không gán toàn bộ chunk)
    assert len(span_sample["positive_ids"]) == 1
    pos_chunk = chunk_map[span_sample["positive_ids"][0]]
    assert spanning_answer in pos_chunk["text"]
    assert pos_chunk["title"] == "Bài Vắt Ranh Giới"

    # Trường hợp đáp án hoàn toàn không tồn tại trong ngữ cảnh -> phải báo ValueError
    bad_dir = tmp_path / "vq_missing_ans"
    save_jsonl(
        bad_dir / "train.jsonl",
        [
            {
                "id": "q_bad",
                "title": "Bài 1",
                "context": "Nội dung chỉ nói về sông Hồng.",
                "question": "Câu hỏi?",
                "answers": {"text": ["đáp án không hề có trong văn bản"]},
                "is_impossible": False,
            },
            {
                "id": "q_other",
                "title": "Bài 2",
                "context": "Nội dung khác có đáp án A.",
                "question": "Câu hỏi 2?",
                "answers": {"text": ["đáp án A"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(bad_dir / "validation.jsonl", [])
    with pytest.raises(ValueError, match="Không tìm thấy bằng chứng"):
        build_viquad_domain(bad_dir, chunk_size=10, chunk_overlap=2, val_ratio=0.5, seed=42)

    # Trường hợp is_impossible=False nhưng answers rỗng -> báo ValueError (không âm thầm đổi nhãn)
    flip_dir = tmp_path / "vq_empty_ans"
    save_jsonl(
        flip_dir / "train.jsonl",
        [
            {
                "id": "q_flip",
                "title": "Bài 1",
                "context": "Nội dung mẫu.",
                "question": "Câu hỏi?",
                "answers": {"text": []},
                "is_impossible": False,
            },
            {
                "id": "q_ok2",
                "title": "Bài 2",
                "context": "Nội dung mẫu có đáp án B.",
                "question": "Câu hỏi 2?",
                "answers": {"text": ["đáp án B"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(flip_dir / "validation.jsonl", [])
    with pytest.raises(ValueError, match="không tự ý đổi nhãn"):
        build_viquad_domain(flip_dir, chunk_size=10, chunk_overlap=2, val_ratio=0.5, seed=42)


def test_t064_duplicate_qid_dedup_exact_and_reject_conflict(tmp_path: Path) -> None:
    """T064: Khử bản ghi trùng qid hoàn toàn giống nhau và báo lỗi khi trùng qid nhưng khác nội dung."""
    from src.retrieval.corpus_builder import build_viquad_domain
    from src.runtime import save_jsonl

    # Trùng hoàn toàn -> khử còn 1 bản ghi duy nhất
    dup_ok_dir = tmp_path / "vq_dup_exact"
    row_same = {
        "id": "q_same",
        "title": "Bài A",
        "context": "Đại học Quốc gia Hà Nội thành lập năm 1993.",
        "question": "Thành lập năm nào?",
        "answers": {"text": ["1993"]},
        "is_impossible": False,
    }
    save_jsonl(
        dup_ok_dir / "train.jsonl",
        [
            row_same,
            row_same,
            {
                "id": "q_b",
                "title": "Bài B",
                "context": "Sông Hồng chảy qua Hà Nội.",
                "question": "Sông Hồng chảy qua đâu?",
                "answers": {"text": ["Hà Nội"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(dup_ok_dir / "validation.jsonl", [])
    res = build_viquad_domain(dup_ok_dir, val_ratio=0.5, seed=42)
    qids = [s["qid"] for s in (res["wiki_train_qa"] + res["wiki_val"])]
    assert qids.count("q_same") == 1

    # Trùng qid nhưng khác nội dung -> báo ValueError
    dup_bad_dir = tmp_path / "vq_dup_conflict"
    save_jsonl(
        dup_bad_dir / "train.jsonl",
        [
            row_same,
            {**row_same, "question": "Câu hỏi khác nhưng dùng chung qid?"},
            {
                "id": "q_b",
                "title": "Bài B",
                "context": "Sông Hồng chảy qua Hà Nội.",
                "question": "Sông Hồng chảy qua đâu?",
                "answers": {"text": ["Hà Nội"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(dup_bad_dir / "validation.jsonl", [])
    with pytest.raises(ValueError, match="qid trùng lặp"):
        build_viquad_domain(dup_bad_dir, val_ratio=0.5, seed=42)


def test_t065_optional_edu_eval_branch_and_invalid_reference(tmp_path: Path) -> None:
    """T065: Nhánh edu_eval chỉ xuất khi bật và có bộ câu hỏi hợp lệ; từ chối tham chiếu điều khoản sai."""
    from src.retrieval.corpus_builder import build_corpus_pipeline
    from src.runtime import load_jsonl

    base_train = [
        {
            "id": "tr_1",
            "title": "Bài Train 1",
            "context": "Nội dung bài 1 có đáp án một.",
            "question": "Câu 1?",
            "answers": {"text": ["đáp án một"]},
            "is_impossible": False,
        },
        {
            "id": "tr_2",
            "title": "Bài Train 2",
            "context": "Nội dung bài 2 có đáp án hai.",
            "question": "Câu 2?",
            "answers": {"text": ["đáp án hai"]},
            "is_impossible": False,
        },
    ]
    base_test = [
        {
            "id": "te_1",
            "title": "Bài Test Riêng",
            "context": "Nội dung bài test có đáp án ba.",
            "question": "Câu test?",
            "answers": {"text": ["đáp án ba"]},
            "is_impossible": False,
        }
    ]
    edu_raw = (
        "Chương I. QUY ĐỊNH CHUNG\n"
        "Điều 5. Khối lượng học tập\n"
        "Khối lượng học tập tối thiểu trong một học kỳ chính không ít hơn 14 tín chỉ.\n"
    )

    # 1. Tắt edu hoặc bật edu nhưng không có eval_input_path -> không xuất edu_eval.jsonl giả
    cfg_no_eval = _make_mini_pipeline_dirs(
        tmp_path / "case_no_eval",
        wiki_train_rows=base_train,
        wiki_val_rows=base_test,
        edu_enabled=True,
        edu_text=edu_raw,
        edu_eval_rows=None,
    )
    stats_no_eval = build_corpus_pipeline(cfg_no_eval, mock_mode=False)
    assert stats_no_eval["num_chunks_edu"] == 1
    assert stats_no_eval["num_edu_eval"] == 0
    assert not Path(cfg_no_eval["outputs"]["edu_eval_path"]).exists()

    # 2. Bật edu + có bộ câu hỏi hợp lệ -> xuất edu_eval.jsonl đúng schema
    cfg_with_eval = _make_mini_pipeline_dirs(
        tmp_path / "case_with_eval",
        wiki_train_rows=base_train,
        wiki_val_rows=base_test,
        edu_enabled=True,
        edu_text=edu_raw,
        edu_eval_rows=[
            {
                "qid": "edu_q1",
                "question": "Khối lượng học tập tối thiểu mỗi học kỳ là bao nhiêu tín chỉ?",
                "answers": ["14 tín chỉ"],
                "positive_ids": ["edu_qd3626_d5_0"],
                "is_impossible": False,
                "domain": "edu",
            }
        ],
    )
    stats_with_eval = build_corpus_pipeline(cfg_with_eval, mock_mode=False)
    assert stats_with_eval["num_edu_eval"] == 1
    edu_out = load_jsonl(cfg_with_eval["outputs"]["edu_eval_path"])
    assert len(edu_out) == 1 and edu_out[0]["qid"] == "edu_q1"

    # 3. Bộ câu hỏi edu tham chiếu mã điều khoản không tồn tại -> phải báo ValueError
    cfg_bad_ref = _make_mini_pipeline_dirs(
        tmp_path / "case_bad_ref",
        wiki_train_rows=base_train,
        wiki_val_rows=base_test,
        edu_enabled=True,
        edu_text=edu_raw,
        edu_eval_rows=[
            {
                "qid": "edu_bad",
                "question": "Điều 99 quy định gì?",
                "answers": ["không có"],
                "positive_ids": ["edu_qd3626_d99_0"],
                "is_impossible": False,
                "domain": "edu",
            }
        ],
    )
    with pytest.raises(ValueError, match="không tồn tại trong corpus"):
        build_corpus_pipeline(cfg_bad_ref, mock_mode=False)


# ---------------------------------------------------------------------------
# 9. Ca hồi quy Phase 8 Convergence (T066, T067)
# ---------------------------------------------------------------------------


def test_t066_pipeline_blocks_wiki_same_context_different_title(tmp_path: Path) -> None:
    """T066: Cùng ngữ cảnh chứa đáp án giữa train và test dù khác tiêu đề vẫn phải bị chặn trước khi ghi."""
    from src.retrieval.corpus_builder import build_corpus_pipeline

    shared_context = "Đại học Quốc gia Hà Nội được thành lập theo Nghị định 97/CP ngày 10 tháng 12 năm 1993."
    cfg = _make_mini_pipeline_dirs(
        tmp_path,
        wiki_train_rows=[
            {
                "id": "tr_ctx_1",
                "title": "Tiêu Đề Train A",
                "context": shared_context,
                "question": "Thành lập theo nghị định nào?",
                "answers": {"text": ["Nghị định 97/CP"]},
                "is_impossible": False,
            },
            {
                "id": "tr_ctx_2",
                "title": "Tiêu Đề Train B",
                "context": "Sông Hồng là dòng sông lớn nhất miền Bắc Việt Nam.",
                "question": "Sông nào lớn nhất miền Bắc?",
                "answers": {"text": ["Sông Hồng"]},
                "is_impossible": False,
            },
        ],
        wiki_val_rows=[
            {
                "id": "te_ctx_1",
                "title": "Tiêu Đề Test Khác Hẳn",
                "context": shared_context,
                "question": "Nghị định thành lập ĐHQGHN là gì?",
                "answers": {"text": ["Nghị định 97/CP"]},
                "is_impossible": False,
            }
        ],
    )

    with pytest.raises(AssertionError, match="ngữ cảnh trùng"):
        build_corpus_pipeline(cfg, mock_mode=False)

    assert not Path(cfg["outputs"]["corpus_path"]).exists()
    assert not Path(cfg["outputs"]["wiki_val_titles_path"]).exists()


def test_t067_duplicate_qid_impossible_different_context_rejected(tmp_path: Path) -> None:
    """T067: Hai câu is_impossible=True trùng qid và câu hỏi nhưng khác context phải bị báo lỗi."""
    from src.retrieval.corpus_builder import build_viquad_domain
    from src.runtime import save_jsonl

    viquad_dir = tmp_path / "vq_imp_conflict"
    save_jsonl(
        viquad_dir / "train.jsonl",
        [
            {
                "id": "q_imp_dup",
                "title": "Bài A",
                "context": "Ngữ cảnh số một nói về Đại học Quốc gia Hà Nội.",
                "question": "Ai là hiệu trưởng năm 1900?",
                "answers": {"text": []},
                "is_impossible": True,
            },
            {
                "id": "q_imp_dup",
                "title": "Bài A",
                "context": "Ngữ cảnh số hai hoàn toàn khác nói về Vịnh Hạ Long.",
                "question": "Ai là hiệu trưởng năm 1900?",
                "answers": {"text": []},
                "is_impossible": True,
            },
            {
                "id": "q_other",
                "title": "Bài B",
                "context": "Sông Hồng bắt nguồn từ tỉnh Vân Nam.",
                "question": "Sông Hồng bắt nguồn từ đâu?",
                "answers": {"text": ["Vân Nam"]},
                "is_impossible": False,
            },
        ],
    )
    save_jsonl(viquad_dir / "validation.jsonl", [])

    with pytest.raises(ValueError, match="qid trùng lặp"):
        build_viquad_domain(viquad_dir, val_ratio=0.5, seed=42)
