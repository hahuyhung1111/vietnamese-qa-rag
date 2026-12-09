# Contract: Giao diện Python Liên phân hệ & Chữ ký Hàm

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02

Tài liệu này quy định chữ ký hàm Python 3.11+, kiểu dữ liệu đầu vào/đầu ra và bất biến hành vi cho 5 phân hệ dưới `src/` cùng bộ giả lập kiểm thử tại `tests/mocks.py`.

---

## 1. Hợp đồng Truy hồi (`src/retrieval/base.py`)

Mọi bộ truy hồi (`BM25Retriever`, `DenseRetriever`, `HybridRRFRetriever`, `CrossEncoderReranker`, và `MockRetriever`) PHẢI kế thừa lớp cơ sở hoặc tuân thủ Protocol `Retriever`:

```python
from typing import Protocol


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Truy hồi tối đa k đoạn tài liệu liên quan nhất cho câu hỏi đầu vào.

        Args:
            query: Chuỗi câu hỏi tiếng Việt.
            k: Số lượng kết quả tối đa cần trả về (k >= 1).

        Returns:
            Danh sách tối đa k cặp (chunk_id, score) sắp xếp giảm dần theo score.
            Nếu query rỗng hoặc toàn khoảng trắng, trả về [].
        """
        ...
```

### Bất biến bắt buộc
- Độ dài danh sách trả về `0 <= len(result) <= k`.
- Không chứa `chunk_id` trùng lặp.
- Nếu `query.strip() == ""` thì trả về `[]` (không ném ngoại lệ).
- Điểm số là `float` hữu hạn và thỏa mãn `result[i][1] >= result[i + 1][1]`.

---

## 2. Hợp đồng Trả lời Hỏi đáp (`src/qa/reader.py` & `src/generation/generator.py`)

Cả Extractive Reader Baseline (`src/qa/reader.py`) và Generative RAG (`src/generation/generator.py`) lẫn `MockExtractiveReader` / `MockGenerativeReader` ĐỀU PHẢI cung cấp hàm/phương thức tuân thủ chữ ký cố định sau:

```python
def answer(question: str, contexts: list[dict]) -> dict:
    """Trích xuất hoặc tổng hợp câu trả lời từ danh sách đoạn ngữ cảnh chuẩn CorpusChunk.

    Args:
        question: Câu hỏi tiếng Việt đầu vào.
        contexts: Danh sách dict theo schema CorpusChunk (bắt buộc có 'id', 'title', 'text', 'domain', 'source').

    Returns:
        Dict có đúng cấu trúc:
        {
            "answer": str,          # Câu trả lời tiếng Việt (hoặc câu từ chối tường minh)
            "cited_ids": list[str], # Danh sách chunk_id hợp lệ trích dẫn, bằng [] khi từ chối
        }
    """
```

### Bất biến bắt buộc
- Đầu ra PHẢI là `dict` chứa hai khóa `"answer"` (`str`) và `"cited_ids"` (`list[str]`).
- Mọi phần tử trong `"cited_ids"` BẮT BUỘC nằm trong `{ctx["id"] for ctx in contexts}` và không trùng lặp.
- Khi `question.strip() == ""` hoặc `len(contexts) == 0`, trả về thông báo hướng dẫn/từ chối an toàn với `"cited_ids": []`.
- Khi mô hình quyết định từ chối trả lời (nhận diện theo ngưỡng `no-answer` ở `src/qa/` hoặc nhận diện cụm từ chối ngữ nghĩa ở `src/generation/`), `"cited_ids"` BẮT BUỘC bằng `[]`.
- Riêng với `src/generation/citation_parser.py`: mọi ký hiệu `[n]` nằm ngoài `[1, len(contexts)]` PHẢI bị loại bỏ khỏi `cited_ids` trước khi trả về.

### Khởi tạo `ExtractiveReader` (`src/qa/reader.py`)

```python
ExtractiveReader(
    span_predictor: Callable[[str, Sequence[str]], list[dict]],  # (question, texts) -> [{"text": str, "delta": float}] cho từng đoạn
    null_threshold: float,                                       # τ_null đã dò trên Val nội bộ
    refusal_text: str = "Không tìm thấy thông tin trong tài liệu.",
    empty_question_text: str = "Vui lòng nhập câu hỏi tiếng Việt hợp lệ.",
)
```

- `delta` là Δ = s_null − s_best của `src/qa/postprocess.py`. Reader chọn đoạn có Δ nhỏ nhất, trả lời khi Δ ≤ `null_threshold` và span khác rỗng, ngược lại trả `refusal_text` với `cited_ids = []`.
- Không gọi `span_predictor` khi câu hỏi rỗng hoặc `contexts` rỗng; số phần tử trả về khác số đoạn thì báo `ValueError`.

### Checkpoint reader (`src/qa/trainer.py`, T035)

`train_extractive_qa` chỉ lưu checkpoint khi F1 overall trên Val nội bộ tăng, vào `reader.checkpoint_dir` của config. Thư mục gồm tệp mô hình và tokenizer của Transformers (nạp lại bằng `AutoModelForQuestionAnswering.from_pretrained`) cùng `qa_meta.json`:

```json
{"model_name": "...", "word_segment": false, "segmenter": null, "max_len": 384, "stride": 128,
 "n_best_size": 20, "max_answer_len": 40, "null_threshold": -1.5, "metric_for_best_model": "f1",
 "best_metric": 0.0, "global_step": 0, "epoch": 0, "seed": 42, "val": {"em": 0.0, "f1": 0.0, "...": 0.0}}
```

- `load_qa_meta(checkpoint_dir) -> dict` đọc tệp này và báo `ValueError` nếu thiếu một trong `model_name`, `word_segment`, `max_len`, `stride`, `n_best_size`, `max_answer_len`, `null_threshold`. `ExtractiveReader.from_pretrained` (T038) dùng nó để dựng lại cửa sổ trượt và τ_null giống lúc huấn luyện.

---

## 3. Hợp đồng Hàm Đánh giá Tách biệt (`src/evaluation/`)

Mỗi thành viên sở hữu riêng một tệp đánh giá dưới `src/evaluation/` nhằm loại bỏ xung đột Git:

### 3.1 `src/evaluation/retrieval_metrics.py` (Phụ trách: Nguyễn Bảo Duy)

```python
def recall_at_k(ranked_ids: list[str], positive_ids: set[str], k: int) -> float: ...
def reciprocal_rank_at_k(ranked_ids: list[str], positive_ids: set[str], k: int = 10) -> float: ...
def evaluate_retrieval(
    predictions: dict[str, list[str]],
    ground_truth: dict[str, set[str]],
    domains: dict[str, str] | None = None,
    ks: tuple[int, ...] = (1, 5, 10, 20),
    mrr_k: int = 10,
) -> dict[str, dict[str, float]]:
    """Trả về {"overall": {"Recall@1": ..., "MRR@10": ...}, "wiki": {...}, "law": {...}}."""
```

### 3.2 `src/evaluation/qa_metrics.py` (Phụ trách: Hà Huy Hưng)

```python
def normalize_vietnamese_answer(text: str) -> str: ...
def compute_exact_match(prediction: str, ground_truths: list[str]) -> float: ...
def compute_f1(prediction: str, ground_truths: list[str]) -> float: ...
def evaluate_qa(
    predictions: dict[str, str],
    samples: list[dict],
) -> dict[str, dict[str, float]]:
    """Trả về {"overall": {"em": ..., "f1": ..., "count": ...}, "has_ans": {...}, "no_ans": {...}}."""
```

### 3.3 `src/evaluation/hallucination_metrics.py` (Phụ trách: Hà Huy Hưng)

```python
def detect_semantic_abstention(text: str, cited_ids: list[str] | None = None) -> bool:
    """Trả về True nếu câu trả lời thể hiện từ chối/nhắc nhập lại câu hỏi hợp lệ kèm cited_ids == []
    (bao gồm các cụm từ chối tiếng Việt chuẩn hóa NFC và thông điệp câu hỏi rỗng 'vui lòng nhập câu hỏi')."""
    ...
def compute_citation_precision_recall(
    predicted_cited_ids: list[str],
    positive_ids: set[str],
) -> tuple[float, float]: ...
def compute_answer_containment(prediction: str, ground_truths: list[str]) -> float:
    """Bỏ ký hiệu [n], chuẩn hóa tiếng Việt và kiểm tra đáp án chuẩn có nằm nguyên trong câu trả lời không."""
    ...
def compute_nli_faithfulness(
    answer_text: str,
    cited_contexts: list[dict],
    nli_scorer: object,
) -> float: ...
def evaluate_rag_and_hallucination(
    records: list[dict],
    nli_scorer: object | None = None,
    audit_sample_size: int = 100,
    double_annotated_size: int = 30,
    seed: int = 42,
) -> tuple[dict[str, float], list[dict]]:
    """Đánh giá độc lập theo từng hệ thống (records mang khóa 'system': 'zero_shot' | 'qlora')
    với EM/F1/Answer Containment (fallback nội bộ nếu chưa có src.evaluation.qa_metrics),
    Citation P/R, False Answer/Abstention, NLI Faithfulness; xuất 100 mẫu ghép cặp
    (cùng 50 qid phân tầng × 2 hệ thống, đánh dấu 30 mẫu double_annotated=True).
    Trả về (summary_metrics, stratified_audit_samples_100)."""
```

---

## 4. Hợp đồng Thành phần Giả lập Độc lập (`tests/mocks.py`)

Cung cấp tối thiểu các lớp/hàm sau cho phép mỗi thành viên phát triển và kiểm thử song song khi phần của thành viên khác chưa hoàn thành:
- `load_mock_corpus(path: Path | None = None) -> dict[str, dict]`
- `MockRetriever(corpus: dict[str, dict])` — cài đặt `retrieve(query, k)` dựa trên khớp từ khóa đơn giản từ `mock_corpus.jsonl`.
- `MockExtractiveReader()` — cài đặt `answer(question, contexts)` trả về đoạn trích hoặc từ chối cố định đúng hợp đồng `GroundedAnswer`.
- `MockGenerativeReader()` — cài đặt `answer(question, contexts)` trả về câu trả lời có `[1]` + `cited_ids` hoặc từ chối tường minh.
