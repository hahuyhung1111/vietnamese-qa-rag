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


# ---------------------------------------------------------------------------
# 10. Kiểm thử đơn vị Wave 3: BM25 save/load, BM25 hard negative mining & InfoNCE (T018, T020)
# ---------------------------------------------------------------------------


def test_bm25_save_and_load_roundtrip(tmp_path: Path) -> None:
    """T018: BM25Retriever lưu và nạp lại từ đĩa cho kết quả truy hồi giống hệt nhau."""
    from src.retrieval.bm25 import BM25Retriever
    from tests.mocks import load_mock_corpus

    chunks = list(load_mock_corpus().values())
    bm25 = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_mode="syllable")
    idx_path = tmp_path / "bm25.pkl"
    bm25.save(idx_path)

    reloaded = BM25Retriever.load(idx_path)
    q = "Đại học Quốc gia Hà Nội thành lập theo nghị định nào?"
    assert reloaded.retrieve(q, k=5) == bm25.retrieve(q, k=5)


def test_dpr_mine_bm25_hard_negatives_excludes_positives() -> None:
    """T020: BM25 hard negative mining luôn loại bỏ 100% positive_ids và trả đúng M đoạn khó."""
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dpr_trainer import mine_bm25_hard_negatives
    from src.runtime import load_jsonl
    from tests.mocks import load_mock_corpus

    corpus = load_mock_corpus()
    bm25 = BM25Retriever(list(corpus.values()), tokenizer_mode="syllable")
    samples = load_jsonl(REPO_ROOT / "tests" / "fixtures" / "mock_wiki_eval.jsonl")

    examples = mine_bm25_hard_negatives(samples, corpus, bm25, num_hard_negatives=2, seed=42)
    # mock_wiki_eval có 4 câu is_impossible=False và 2 câu is_impossible=True
    assert len(examples) == 4
    for ex in examples:
        assert len(ex.hard_negative_texts) == 2
        assert ex.positive_text not in ex.hard_negative_texts


def test_dpr_infonce_loss_exact_formula() -> None:
    """T020: Kiểm định công thức InfoNCE với in-batch negatives và hard negatives."""
    torch = pytest.importorskip("torch")
    from src.retrieval.dpr_trainer import compute_infonce_loss

    # B = 2, D = 2, M = 1, tau = 0.5
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    hn = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]], dtype=torch.float32)

    tau = 0.5
    loss = compute_infonce_loss(q, p, hn, temperature=tau)

    # Với mỗi hàng i: sim(q_i, p_i^+) = 1.0, sim(q_i, p_{j!=i}^+) = 0.0, sim(q_i, hn_i) = 0.0
    # -> logits mỗi hàng = [2.0, 0.0, 0.0] (hoặc [0.0, 2.0, 0.0]), nhãn đúng ở vị trí điểm 2.0
    expected = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0) + math.exp(0.0)))
    assert float(loss.item()) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 11. Ca hồi quy Phase 9 Convergence (T069, T070, T071, T072)
# ---------------------------------------------------------------------------


def test_t069_negative_mining_excludes_wiki_val_test_both_bm25_and_fallback() -> None:
    """T069: Loại mọi đoạn ViQuAD thuộc val/test (kể cả không có positive_ids) khỏi cả BM25 lẫn fallback."""
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dpr_trainer import (
        filter_training_corpus_for_negatives,
        mine_bm25_hard_negatives,
    )

    corpus = {
        "wiki_vq000007_0": {
            "id": "wiki_vq000007_0",
            "title": "Thực vật có hoa",
            "text": "Angiospermae được nhà bác học Paul Hermann định nghĩa vào năm 1690.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        # Đoạn test có từ khóa khớp rất cao với câu train 0002-0001-0002 nhưng thuộc bài wiki_test
        "wiki_vq004480_0": {
            "id": "wiki_vq004480_0",
            "title": "Đế quốc La Mã Thần thánh",
            "text": "Angiospermae 1690 định nghĩa nhà bác học trong bài kiểm thử không có positive_ids.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        "wiki_train_neg_0": {
            "id": "wiki_train_neg_0",
            "title": "Thực vật học cổ đại",
            "text": "Phân loại thực vật học hiện đại kế thừa hệ thống thực vật có hoa.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        "wiki_distractor_0": {
            "id": "wiki_distractor_0",
            "title": "Địa lý Việt Nam",
            "text": "Việt Nam nằm ở bán đảo Đông Dương thuộc khu vực Đông Nam Á.",
            "domain": "wiki",
            "source": "wikimedia/wikipedia:20231101.vi",
        },
    }
    train_samples = [
        {
            "qid": "0002-0001-0002",
            "question": "Angiospermae được nhà bác nào định nghĩa vào năm 1690?",
            "answers": ["Paul Hermann"],
            "positive_ids": ["wiki_vq000007_0"],
            "is_impossible": False,
            "domain": "wiki",
        }
    ]

    # Loại bài viết thuộc wiki_test theo tiêu đề (kể cả khi wiki_vq004480_0 không nằm trong positive_ids)
    negative_corpus = filter_training_corpus_for_negatives(
        corpus,
        excluded_wiki_titles={"Đế quốc La Mã Thần thánh"},
        keep_chunk_ids={"wiki_vq000007_0"},
    )
    assert "wiki_vq004480_0" not in negative_corpus

    # Kiểm định đường BM25 lẫn đường fallback (yêu cầu 2 hard negatives khi BM25 chỉ khớp 1 đoạn sạch)
    bm25 = BM25Retriever(list(negative_corpus.values()), tokenizer_mode="syllable")
    examples = mine_bm25_hard_negatives(
        train_samples,
        corpus,
        bm25,
        num_hard_negatives=2,
        seed=42,
        negative_corpus=negative_corpus,
    )
    assert len(examples) == 1
    ex = examples[0]
    assert ex.positive_id == "wiki_vq000007_0"
    assert ex.positive_ids == ("wiki_vq000007_0",)
    assert len(ex.hard_negative_ids) == 2
    assert "wiki_vq004480_0" not in ex.hard_negative_ids
    assert set(ex.hard_negative_ids) == {"wiki_train_neg_0", "wiki_distractor_0"}


def test_t070_infonce_masks_shared_positive_and_multi_positive_in_batch() -> None:
    """T070: InfoNCE loại đoạn đồng-positive khỏi in-batch negatives nhưng vẫn giữ BM25 hard negatives."""
    torch = pytest.importorskip("torch")
    from src.retrieval.dpr_trainer import compute_infonce_loss

    tau = 0.5
    # Ca 1: Hai câu hỏi dùng chung đúng 1 đoạn positive ("p_shared")
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    p = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    hn = torch.tensor([[[0.0, 1.0]], [[0.0, 1.0]]], dtype=torch.float32)

    loss_shared = compute_infonce_loss(
        q,
        p,
        hn,
        temperature=tau,
        pos_ids=["p_shared", "p_shared"],
        query_positive_id_sets=[{"p_shared"}, {"p_shared"}],
    )
    # Cột đồng-positive j != i bị che (-inf) -> mỗi hàng chỉ còn [2.0 (pos), 0.0 (hard_neg)]
    expected_shared = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0)))
    assert float(loss_shared.item()) == pytest.approx(expected_shared, rel=1e-6)

    # Ca 2: Câu 0 có nhiều đoạn đúng {"p1", "p2"}, câu 1 chọn "p2" làm positive
    q2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    p2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    hn2 = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]], dtype=torch.float32)

    loss_multi = compute_infonce_loss(
        q2,
        p2,
        hn2,
        temperature=tau,
        pos_ids=["p1", "p2"],
        query_positive_id_sets=[{"p1", "p2"}, {"p2"}],
    )
    # Hàng 0: p2 thuộc positive_ids của câu 0 -> che cột 1 (-inf), còn [2.0 (p1), 0.0 (hn0)]
    loss_row0 = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0)))
    # Hàng 1: p1 KHÔNG thuộc positive_ids của câu 1 -> giữ cả in-batch neg [0.0 (p1), 2.0 (p2), 0.0 (hn1)]
    loss_row1 = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0) + math.exp(0.0)))
    assert float(loss_multi.item()) == pytest.approx(0.5 * (loss_row0 + loss_row1), rel=1e-6)


def test_t071_dpr_checkpoint_layout_overwrite_incomplete_and_segmenter(tmp_path: Path) -> None:
    """T071: Ghi đè dual <-> shared sạch layout cũ, phát hiện checkpoint lỗi và khôi phục word_segmenter."""
    from src.retrieval.dense import resolve_dpr_checkpoint_layout
    from src.retrieval.dpr_trainer import save_dpr_checkpoint

    class _DummyModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_pretrained(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(f'{{"tag": "{self.tag}"}}', encoding="utf-8")
            (out_dir / "model.safetensors").write_bytes(b"weights")
            (out_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    ckpt = tmp_path / "dpr_ckpt"
    tok = _DummyModel("tok")

    # 1. Lưu dual encoder với word_segmenter="underthesea"
    save_dpr_checkpoint(
        ckpt,
        query_encoder=_DummyModel("q"),
        passage_encoder=_DummyModel("p"),
        tokenizer=tok,
        shared_encoder=False,
        meta={"max_len": 256, "pooling": "mean", "word_segment": True, "word_segmenter": "underthesea"},
    )
    layout_dual = resolve_dpr_checkpoint_layout(ckpt)
    assert layout_dual["shared_encoder"] is False
    assert layout_dual["query_dir"] == ckpt / "query_encoder"
    assert layout_dual["passage_dir"] == ckpt / "passage_encoder"
    assert layout_dual["word_segmenter"] == "underthesea"

    # 2. Ghi đè cùng thư mục sang shared encoder -> phải dọn query_encoder/ và passage_encoder/ cũ
    save_dpr_checkpoint(
        ckpt,
        query_encoder=_DummyModel("shared"),
        passage_encoder=_DummyModel("shared"),
        tokenizer=tok,
        shared_encoder=True,
        meta={"max_len": 256, "pooling": "cls", "word_segment": True, "word_segmenter": "py_vncorenlp"},
    )
    assert not (ckpt / "query_encoder").exists()
    assert not (ckpt / "passage_encoder").exists()
    layout_shared = resolve_dpr_checkpoint_layout(ckpt)
    assert layout_shared["shared_encoder"] is True
    assert layout_shared["query_dir"] == ckpt / "encoder"
    assert layout_shared["passage_dir"] == ckpt / "encoder"
    assert layout_shared["word_segmenter"] == "py_vncorenlp"
    assert layout_shared["pooling"] == "cls"

    # 3. Ghi đè ngược lại shared -> dual -> phải dọn encoder/ cũ
    save_dpr_checkpoint(
        ckpt,
        query_encoder=_DummyModel("q2"),
        passage_encoder=_DummyModel("p2"),
        tokenizer=tok,
        shared_encoder=False,
        meta={"max_len": 256, "pooling": "mean", "word_segment": True, "word_segmenter": "underthesea"},
    )
    assert not (ckpt / "encoder").exists()
    assert resolve_dpr_checkpoint_layout(ckpt)["shared_encoder"] is False

    # 4. Checkpoint không đầy đủ (thiếu passage_encoder/) -> bắt buộc báo FileNotFoundError
    import shutil

    shutil.rmtree(ckpt / "passage_encoder")
    with pytest.raises(FileNotFoundError):
        resolve_dpr_checkpoint_layout(ckpt)

    # 5. Checkpoint cũ không có dpr_meta.json vẫn nạp hợp lệ
    legacy_ckpt = tmp_path / "legacy_ckpt"
    _DummyModel("legacy_enc").save_pretrained(legacy_ckpt / "encoder")
    legacy_layout = resolve_dpr_checkpoint_layout(legacy_ckpt)
    assert legacy_layout["shared_encoder"] is True
    assert legacy_layout["query_dir"] == legacy_ckpt / "encoder"


def test_t072_grad_accum_sample_normalization_and_amp_skipped_step() -> None:
    """T072: Gradient tích lũy chuẩn theo số mẫu trên nhóm cuối ngắn; AMP bỏ qua bước không tăng scheduler."""
    torch = pytest.importorskip("torch")
    from src.retrieval.dpr_trainer import (
        build_accumulation_windows,
        step_optimizer_and_scheduler_amp,
    )

    # Kiểm tra chia cửa sổ tích lũy: 5 mẫu, batch_size=2, grad_accum=2 -> [[0,1],[2,3]] và [[4]]
    windows = build_accumulation_windows([0, 1, 2, 3, 4], batch_size=2, grad_accum=2)
    assert windows == [[[0, 1], [2, 3]], [[4]]]

    # Đối chiếu gradient tích lũy cửa sổ có microbatch cuối ngắn ([2, 1] = 3 mẫu) với full-batch 3 mẫu
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    y = torch.randn(3, 1)

    w_full = torch.nn.Linear(4, 1)
    w_accum = torch.nn.Linear(4, 1)
    w_accum.load_state_dict(w_full.state_dict())

    # Full batch 3 mẫu
    loss_full = torch.nn.functional.mse_loss(w_full(x), y, reduction="mean")
    loss_full.backward()

    # Tích lũy 2 microbatch kích thước 2 và 1 chuẩn hóa theo tổng số mẫu cửa sổ = 3
    win = [[0, 1], [2]]
    total_n = sum(len(mb) for mb in win)
    for mb in win:
        mb_loss = torch.nn.functional.mse_loss(w_accum(x[mb]), y[mb], reduction="mean")
        (mb_loss * (len(mb) / float(total_n))).backward()

    assert torch.allclose(w_full.weight.grad, w_accum.weight.grad, atol=1e-6)
    assert torch.allclose(w_full.bias.grad, w_accum.bias.grad, atol=1e-6)

    # Kiểm tra AMP bỏ qua bước (scale giảm) -> scheduler KHÔNG được gọi
    class _FakeScaler:
        def __init__(self, drop_scale: bool) -> None:
            self._scale = 1024.0
            self._drop_scale = drop_scale

        def unscale_(self, optimizer) -> None:
            pass

        def get_scale(self) -> float:
            return self._scale

        def step(self, optimizer) -> None:
            if not self._drop_scale:
                optimizer.step()

        def update(self) -> None:
            if self._drop_scale:
                self._scale /= 2.0

    class _CountingScheduler:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    opt = torch.optim.SGD(w_accum.parameters(), lr=0.01)
    sched = _CountingScheduler()

    stepped_overflow = step_optimizer_and_scheduler_amp(
        optimizer=opt,
        scheduler=sched,
        scaler=_FakeScaler(drop_scale=True),
        params=list(w_accum.parameters()),
        max_grad_norm=1.0,
        use_amp=True,
    )
    assert stepped_overflow is False
    assert sched.steps == 0

    stepped_ok = step_optimizer_and_scheduler_amp(
        optimizer=opt,
        scheduler=sched,
        scaler=_FakeScaler(drop_scale=False),
        params=list(w_accum.parameters()),
        max_grad_norm=1.0,
        use_amp=True,
    )
    assert stepped_ok is True
    assert sched.steps == 1


# ---------------------------------------------------------------------------
# 12. Ca hồi quy Phase 10 Convergence (T073, T074)
# ---------------------------------------------------------------------------


def test_t073_processed_only_cli_protection_and_id_conflict(tmp_path: Path) -> None:
    """T073: Đường CLI chỉ có data/processed/ vẫn chặn bài test không đáp án, báo lỗi thiếu holdout & xung đột ID."""
    from scripts.train_dpr import _load_training_inputs
    from src.runtime import save_jsonl

    proc = tmp_path / "processed"
    splits = tmp_path / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "wiki_val_titles.txt").write_text("Bài Val\n", encoding="utf-8")

    corpus_rows = [
        {
            "id": "wiki_tr_0",
            "title": "Bài Train",
            "text": "Nội dung bài train.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        {
            "id": "wiki_val_0",
            "title": "Bài Val",
            "text": "Nội dung bài val.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        # Bài test chỉ có câu is_impossible=True (không có positive_ids trong wiki_test.jsonl)
        {
            "id": "wiki_test_imp_only_0",
            "title": "Bài Test Chỉ Impossible",
            "text": "Nội dung bài test không có positive_ids.",
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        {
            "id": "wiki_wp_0",
            "title": "Bài Nhiễu Wikipedia",
            "text": "Nội dung bài nhiễu Wikipedia hợp lệ.",
            "domain": "wiki",
            "source": "wikimedia/wikipedia:20231101.vi",
        },
    ]
    save_jsonl(proc / "corpus.jsonl", corpus_rows)
    save_jsonl(
        proc / "wiki_train_qa.jsonl",
        [
            {
                "qid": "q_tr",
                "question": "Câu train?",
                "answers": ["train"],
                "positive_ids": ["wiki_tr_0"],
                "is_impossible": False,
                "domain": "wiki",
            }
        ],
    )
    save_jsonl(
        proc / "wiki_val.jsonl",
        [
            {
                "qid": "q_val",
                "question": "Câu val?",
                "answers": ["val"],
                "positive_ids": ["wiki_val_0"],
                "is_impossible": False,
                "domain": "wiki",
            }
        ],
    )
    save_jsonl(
        proc / "wiki_test.jsonl",
        [
            {
                "qid": "q_test_imp",
                "question": "Câu test không đáp án?",
                "answers": [],
                "positive_ids": [],
                "is_impossible": True,
                "domain": "wiki",
            }
        ],
    )

    cfg = {
        "data": {
            "corpus_path": str(proc / "corpus.jsonl"),
            "train_paths": {"wiki": str(proc / "wiki_train_qa.jsonl")},
            "val_paths": {"wiki": str(proc / "wiki_val.jsonl")},
            "eval_paths": {"wiki": str(proc / "wiki_test.jsonl")},
            "splits_dir": str(splits),
            "raw_viquad_val_path": str(tmp_path / "nonexistent_raw_val.jsonl"),
        }
    }

    # 1. Đường CLI chỉ có data/processed/ (không có data/raw/) vẫn loại được bài test chỉ impossible
    _, neg_corpus, _ = _load_training_inputs(cfg, mock_mode=False)
    assert "wiki_tr_0" in neg_corpus
    assert "wiki_wp_0" in neg_corpus
    assert "wiki_val_0" not in neg_corpus
    assert "wiki_test_imp_only_0" not in neg_corpus

    # 2. Thiếu thông tin tập giữ lại (không có wiki_test.jsonl và không có raw_viquad_val) -> báo ValueError
    cfg_missing = {
        "data": {
            **cfg["data"],
            "eval_paths": {"wiki": str(tmp_path / "missing_wiki_test.jsonl")},
        }
    }
    with pytest.raises(ValueError, match="Thiếu thông tin tập giữ lại"):
        _load_training_inputs(cfg_missing, mock_mode=False)

    # 3. Xung đột ID: wiki_train positive trùng với wiki_val positive -> báo ValueError trước khi train
    save_jsonl(
        proc / "wiki_train_conflict.jsonl",
        [
            {
                "qid": "q_conflict",
                "question": "Câu xung đột?",
                "answers": ["val"],
                "positive_ids": ["wiki_val_0"],
                "is_impossible": False,
                "domain": "wiki",
            }
        ],
    )
    cfg_conflict = {
        "data": {
            **cfg["data"],
            "train_paths": {"wiki": str(proc / "wiki_train_conflict.jsonl")},
        }
    }
    with pytest.raises(ValueError, match="Xung đột dữ liệu"):
        _load_training_inputs(cfg_conflict, mock_mode=False)


def test_t074_checkpoint_integrity_and_atomic_overwrite_on_write_error(tmp_path: Path) -> None:
    """T074: Từ chối encoder thiếu trọng số/tokenizer và bảo toàn checkpoint cũ khi lỗi ghi giữa chừng."""
    from src.retrieval.dense import resolve_dpr_checkpoint_layout
    from src.retrieval.dpr_trainer import save_dpr_checkpoint

    # 1. Thư mục chỉ có config.json (thiếu trọng số và tokenizer) -> báo FileNotFoundError
    only_cfg = tmp_path / "only_cfg"
    (only_cfg / "encoder").mkdir(parents=True)
    (only_cfg / "encoder" / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resolve_dpr_checkpoint_layout(only_cfg)

    # 2. Có config.json + tokenizer nhưng thiếu trọng số -> báo FileNotFoundError
    no_weights = tmp_path / "no_weights"
    (no_weights / "encoder").mkdir(parents=True)
    (no_weights / "encoder" / "config.json").write_text("{}", encoding="utf-8")
    (no_weights / "encoder" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resolve_dpr_checkpoint_layout(no_weights)

    # 3. Ghi checkpoint dual hợp lệ trước, sau đó giả lập lỗi khi đổi sang shared -> bản dual cũ còn nguyên vẹn
    class _GoodModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_pretrained(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(f'{{"tag": "{self.tag}"}}', encoding="utf-8")
            (out_dir / "model.safetensors").write_bytes(b"ok")
            (out_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class _FailingModel:
        def save_pretrained(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text("{}", encoding="utf-8")
            raise OSError("Giả lập lỗi đĩa giữa chừng khi lưu checkpoint")

    ckpt = tmp_path / "atomic_ckpt"
    save_dpr_checkpoint(
        ckpt,
        query_encoder=_GoodModel("q_old"),
        passage_encoder=_GoodModel("p_old"),
        tokenizer=_GoodModel("tok_old"),
        shared_encoder=False,
        meta={"max_len": 256, "pooling": "mean", "word_segment": True, "word_segmenter": "underthesea"},
    )

    with pytest.raises(OSError, match="Giả lập lỗi đĩa"):
        save_dpr_checkpoint(
            ckpt,
            query_encoder=_FailingModel(),
            passage_encoder=_FailingModel(),
            tokenizer=_GoodModel("tok_new"),
            shared_encoder=True,
            meta={"max_len": 256, "pooling": "cls", "word_segment": True, "word_segmenter": "py_vncorenlp"},
        )

    # Checkpoint dual cũ phải còn nguyên vẹn hoàn toàn và nạp được đúng metadata cũ
    preserved = resolve_dpr_checkpoint_layout(ckpt)
    assert preserved["shared_encoder"] is False
    assert preserved["query_dir"] == ckpt / "query_encoder"
    assert preserved["passage_dir"] == ckpt / "passage_encoder"
    assert preserved["word_segmenter"] == "underthesea"
    assert not (ckpt / "encoder").exists()


# ---------------------------------------------------------------------------
# 13. Kiểm thử đơn vị Wave 4: CLI eval_retrieval.py & khảo sát ablation (T025)
# ---------------------------------------------------------------------------


def test_t025_eval_retrieval_cli_mock_all_levels_and_ablations(tmp_path: Path) -> None:
    """T025: eval_retrieval.py --mock --ablation all đánh giá 4 cấp độ tách biệt theo miền và xuất JSON/CSV/MD."""
    import json

    from scripts.eval_retrieval import main as eval_retrieval_main

    out_dir = tmp_path / "ret_eval_out"
    exit_code = eval_retrieval_main(
        [
            "--config",
            str(RETRIEVAL_CONFIG_PATH),
            "--mock",
            "--ablation",
            "all",
            "--override",
            f"experiment.output_dir={out_dir.as_posix()}",
        ]
    )
    assert exit_code == 0

    mock_out = out_dir / "mock"
    json_file = mock_out / "retrieval_results.json"
    csv_file = mock_out / "retrieval_table.csv"
    md_file = mock_out / "retrieval_table.md"
    assert json_file.is_file()
    assert csv_file.is_file()
    assert md_file.is_file()

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    # Đủ 4 cấp độ truy hồi (gồm bm25_syllable, bm25_word, dense_zero_shot, dense_dpr, hybrid_rrf, reranker)
    assert set(payload["systems"].keys()) == {
        "bm25_syllable",
        "bm25_word",
        "dense_zero_shot",
        "dense_dpr",
        "hybrid_rrf",
        "reranker",
    }
    for sys_payload in payload["systems"].values():
        metrics = sys_payload["metrics"]
        assert {"overall", "wiki", "law"}.issubset(metrics.keys())
        for key in ("Recall@1", "Recall@5", "Recall@10", "Recall@20", "MRR@10"):
            assert 0.0 <= metrics["overall"][key] <= 1.0

    # Đủ 4 trục ablation: tokenizer, rrf_weights, pool_k, chunk_size
    assert set(payload["ablations"].keys()) == {"tokenizer", "rrf_weights", "pool_k", "chunk_size"}
    assert len(payload["ablations"]["tokenizer"]) == 2
    assert len(payload["ablations"]["rrf_weights"]) == 3
    assert len(payload["ablations"]["pool_k"]) == 3
    assert len(payload["ablations"]["chunk_size"]) == 3

    md_text = md_file.read_text(encoding="utf-8")
    assert "Recall@10" in md_text and "MRR@10" in md_text and "Trục ablation" in md_text


# ---------------------------------------------------------------------------
# 14. Ca hồi quy Phase 11 Convergence (T075, T076, T077, T078, T079)
# ---------------------------------------------------------------------------


def test_t075_eval_split_protection_and_fixed_test_qid_verification(tmp_path: Path) -> None:
    """T075: Mặc định ablation vào val, chặn ablation trên test, kiểm tra thiếu miền và lệch qid test."""
    from scripts.eval_retrieval import _load_eval_data, resolve_eval_split
    from src.runtime import save_jsonl

    assert resolve_eval_split(None, ["tokenizer"]) == "val"
    assert resolve_eval_split(None, []) == "test"
    with pytest.raises(ValueError, match="Không được chạy khảo sát --ablation"):
        resolve_eval_split("test", ["tokenizer"])

    proc = tmp_path / "proc"
    splits = tmp_path / "splits"
    splits.mkdir(parents=True)
    save_jsonl(
        proc / "corpus.jsonl",
        [
            {"id": "wiki_1_0", "title": "A", "text": "Nội dung wiki A.", "domain": "wiki", "source": "s"},
            {"id": "law_1_0", "title": "B", "text": "Nội dung law B.", "domain": "law", "source": "s"},
        ],
    )
    save_jsonl(
        proc / "wiki_test.jsonl",
        [{"qid": "wq1", "question": "Q1?", "answers": ["A"], "positive_ids": ["wiki_1_0"], "is_impossible": False, "domain": "wiki"}],
    )
    save_jsonl(
        proc / "law_test.jsonl",
        [{"qid": "lq1", "question": "Q2?", "answers": [], "positive_ids": ["law_1_0"], "is_impossible": False, "domain": "law"}],
    )
    (splits / "wiki_test_qids.txt").write_text("wq1\n", encoding="utf-8")
    (splits / "law_test_qids.txt").write_text("lq1\n", encoding="utf-8")

    base_cfg = {
        "data": {
            "corpus_path": str(proc / "corpus.jsonl"),
            "eval_paths": {"wiki": str(proc / "wiki_test.jsonl"), "law": str(proc / "law_test.jsonl")},
            "splits_dir": str(splits),
            "required_test_domains": ["wiki", "law"],
        }
    }
    # Đủ miền và đúng qid cố định -> hợp lệ
    _, _, loaded = _load_eval_data(base_cfg, split="test", mock_mode=False)
    assert len(loaded) == 2

    # Thiếu miền bắt buộc law -> báo lỗi
    cfg_missing_law = {
        "data": {**base_cfg["data"], "eval_paths": {"wiki": str(proc / "wiki_test.jsonl")}}
    }
    with pytest.raises(ValueError, match="Thiếu dữ liệu tập test"):
        _load_eval_data(cfg_missing_law, split="test", mock_mode=False)

    # Thay đổi 1 qid trong wiki_test so với danh sách cố định -> báo lỗi
    (splits / "wiki_test_qids.txt").write_text("wq_khac\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không khớp danh sách cố định"):
        _load_eval_data(base_cfg, split="test", mock_mode=False)


def test_t076_eval_logs_ablation_metrics_and_wandb_run_id(tmp_path: Path) -> None:
    """T076: Ghi metric theo miền & từng biến thể ablation lên W&B và lưu run ID vào JSON/Markdown."""
    import json

    from scripts.eval_retrieval import ALL_ABLATIONS, run_evaluation

    class _FakeWandbConfig(dict):
        def update(self, mapping, allow_val_change: bool = False) -> None:
            super().update(mapping)

    class _FakeWandbRun:
        def __init__(self) -> None:
            self.id = "run_test_t076"
            self.config = _FakeWandbConfig()
            self.logged: list[dict] = []

        def log(self, payload: dict) -> None:
            self.logged.append(dict(payload))

    cfg = load_config(RETRIEVAL_CONFIG_PATH)
    cfg["experiment"]["output_dir"] = str(tmp_path / "out_t076")
    fake_run = _FakeWandbRun()

    summary = run_evaluation(
        cfg,
        split="val",
        requested_systems={"bm25_syllable"},
        requested_ablations=list(ALL_ABLATIONS),
        mock_mode=True,
        wandb_run=fake_run,
    )

    assert summary["wandb_run_id"] == "run_test_t076"
    assert fake_run.config["eval_split"] == "val"
    all_logged_keys = {k for entry in fake_run.logged for k in entry}
    for axis in ALL_ABLATIONS:
        assert any(k.startswith(f"ablation/{axis}/") for k in all_logged_keys), f"Thiếu log W&B cho trục {axis}"

    saved_json = json.loads(Path(summary["saved_paths"]["json_path"]).read_text(encoding="utf-8"))
    assert saved_json["metadata"]["wandb_run_id"] == "run_test_t076"
    saved_md = Path(summary["saved_paths"]["md_path"]).read_text(encoding="utf-8")
    assert "run_test_t076" in saved_md


def test_t077_pool_k_ablation_passes_exact_10_20_50_to_reranker_scorer() -> None:
    """T077: Scorer của CrossEncoderReranker nhận đúng 10, 20, 50 đoạn trên corpus đủ lớn (>= 60 đoạn)."""
    from scripts.eval_retrieval import run_ablations

    chunks = [
        {
            "id": f"wiki_{i:03d}_0",
            "title": f"Bài viết số {i}",
            "text": f"Việt Nam lịch sử địa lý kinh tế văn hóa đoạn mẫu số {i}.",
            "domain": "wiki",
            "source": "test",
        }
        for i in range(60)
    ]
    corpus_map = {c["id"]: c for c in chunks}
    samples = [
        {
            "qid": "q_pool",
            "question": "Việt Nam lịch sử địa lý đoạn mẫu số 5?",
            "answers": ["số 5"],
            "positive_ids": ["wiki_005_0"],
            "is_impossible": False,
            "domain": "wiki",
        }
    ]

    observed_sizes: list[int] = []

    def _recording_scorer(query: str, passages: list[str]) -> list[float]:
        observed_sizes.append(len(passages))
        return [float(len(passages) - idx) for idx in range(len(passages))]

    cfg = load_config(RETRIEVAL_CONFIG_PATH)
    cfg["ablation"]["candidate_pool_ks"] = [10, 20, 50]

    abl = run_ablations(
        cfg,
        chunks,
        corpus_map,
        samples,
        ["pool_k"],
        ks=(1, 5, 10, 20),
        mrr_k=10,
        top_k_retrieve=50,
        mock_mode=True,
        reranker_scorer_override=_recording_scorer,
    )

    assert observed_sizes == [10, 20, 50]
    assert [row["effective_pool_k"] for row in abl["pool_k"]] == [10, 20, 50]
    assert "pool_k=10 < max(ks)=20" in abl["pool_k"][0]["cutoff_rule"]


def test_t078_chunk_size_ablation_merges_across_old_boundary_and_filters_answer_evidence() -> None:
    """T078: Tái phân đoạn ghép nội dung qua ranh giới cũ khi chunk_size lớn và không chấm đúng đoạn thiếu đáp án."""
    from scripts.eval_retrieval import build_rechunked_corpus_and_samples

    # 18 từ ban đầu bị cắt thành 2 chunk cũ (chunk_size=10, overlap=2): [0..9] và [8..17]
    words = [f"w{i}" for i in range(18)]
    old_chunks = [
        {
            "id": "wiki_doc1_0",
            "title": "Bài Mẫu",
            "text": " ".join(words[0:10]),
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
        {
            "id": "wiki_doc1_1",
            "title": "Bài Mẫu",
            "text": " ".join(words[8:18]),
            "domain": "wiki",
            "source": "taidng/UIT-ViQuAD2.0",
        },
    ]
    samples = [
        {
            "qid": "q_ans",
            "question": "Đáp án nằm ở đầu văn bản là gì?",
            "answers": ["w1 w2"],
            "positive_ids": ["wiki_doc1_0"],
            "is_impossible": False,
            "domain": "wiki",
        }
    ]

    # 1. Với chunk_size=20 -> phải ghép 2 chunk cũ qua ranh giới thành đúng 1 chunk 18 từ không trùng overlap
    merged_chunks, merged_samples = build_rechunked_corpus_and_samples(
        old_chunks, samples, chunk_size=20, chunk_overlap=2
    )
    assert len(merged_chunks) == 1
    assert merged_chunks[0]["text"] == " ".join(words)
    assert merged_samples[0]["positive_ids"] == ["wiki_doc1_0"]

    # 2. Với chunk_size=10 -> tạo 2 đoạn con; đáp án "w1 w2" CHỈ nằm ở đoạn 0 nên đoạn 1 KHÔNG được là positive
    split_chunks, split_samples = build_rechunked_corpus_and_samples(
        old_chunks, samples, chunk_size=10, chunk_overlap=2
    )
    assert len(split_chunks) == 2
    assert split_samples[0]["positive_ids"] == ["wiki_doc1_0"]
    assert "wiki_doc1_1" not in split_samples[0]["positive_ids"]


def test_t079_cross_domain_same_qid_preserved_and_same_domain_dup_rejected() -> None:
    """T079: Hai miền khác nhau dùng chung qid được giữ đủ cả hai; trùng qid cùng miền hoặc positive sai báo lỗi."""
    from scripts.eval_retrieval import evaluate_single_retriever
    from src.retrieval.bm25 import BM25Retriever

    chunks = [
        {"id": "wiki_1_0", "title": "Hà Nội", "text": "Hà Nội là thủ đô Việt Nam.", "domain": "wiki", "source": "s"},
        {"id": "law_1_0", "title": "Điều 38", "text": "Điều 38 quy định về học phí.", "domain": "law", "source": "s"},
    ]
    corpus_ids = {c["id"] for c in chunks}
    bm25 = BM25Retriever(chunks, tokenizer_mode="syllable")

    # Hai câu khác miền dùng chung qid="shared_001"
    samples = [
        {"qid": "shared_001", "question": "Thủ đô Việt Nam?", "answers": ["Hà Nội"], "positive_ids": ["wiki_1_0"], "is_impossible": False, "domain": "wiki"},
        {"qid": "shared_001", "question": "Học phí điều nào?", "answers": [], "positive_ids": ["law_1_0"], "is_impossible": False, "domain": "law"},
    ]
    res = evaluate_single_retriever(
        bm25, samples, ks=(1, 5), mrr_k=10, top_k_retrieve=5, corpus_ids=corpus_ids
    )
    assert res["metrics"]["overall"]["count"] == 2.0
    assert res["metrics"]["wiki"]["count"] == 1.0
    assert res["metrics"]["law"]["count"] == 1.0
    assert res["metrics"]["wiki"]["Recall@1"] == pytest.approx(1.0)
    assert res["metrics"]["law"]["Recall@1"] == pytest.approx(1.0)

    # Trùng qid trong CÙNG miền -> báo ValueError
    with pytest.raises(ValueError, match="qid trùng lặp"):
        evaluate_single_retriever(
            bm25, [samples[0], samples[0]], ks=(1, 5), mrr_k=10, top_k_retrieve=5, corpus_ids=corpus_ids
        )

    # positive_ids không tồn tại trong corpus -> báo ValueError
    bad_sample = {**samples[0], "positive_ids": ["wiki_khong_ton_tai_0"]}
    with pytest.raises(ValueError, match="không tồn tại trong corpus"):
        evaluate_single_retriever(
            bm25, [bad_sample], ks=(1, 5), mrr_k=10, top_k_retrieve=5, corpus_ids=corpus_ids
        )
