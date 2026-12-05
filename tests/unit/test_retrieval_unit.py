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
