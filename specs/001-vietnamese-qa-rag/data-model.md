# Phase 1 Data Model: Hệ thống Hỏi đáp Tiếng Việt Đa miền (Extractive QA & RAG)

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02 | **Spec**: [spec.md](./spec.md)

Tài liệu này đặc tả toàn bộ 6 thực thể dữ liệu chuẩn hóa của hệ thống, các ràng buộc kiểu dữ liệu, quy tắc kiểm định tính toàn vẹn và vòng đời luân chuyển giữa các phân hệ.

---

## 1. Tổng quan Quan hệ Thực thể

```text
Raw Datasets (UIT-ViQuAD 2.0, Wikipedia, Zalo Legal, VNU Edu)
   │
   ▼ [src/retrieval/corpus_builder.py + chunker.py]
CorpusChunk (data/processed/corpus.jsonl)
   ├──► EvaluationSample (data/processed/<domain>_eval.jsonl)  ──[positive_ids]──► CorpusChunk.id
   ├──► RetrievalCandidate (Retriever.retrieve -> [(chunk_id, score)])
   │       │
   │       ▼
   ├──► ContextualTrainingRecord (data/processed/qlora_train.jsonl)
   │
   └──► GroundedAnswer (answer(question, contexts) -> {"answer", "cited_ids"})
           │
           ▼ [src/evaluation/hallucination_metrics.py]
        HallucinationAuditSample (outputs/hallucination_audit_100.jsonl / .csv)
```

---

## 2. Chi tiết Thực thể & Ràng buộc Trường dữ liệu

### 2.1 `CorpusChunk`
Đơn vị đoạn văn bản chuẩn hóa dùng chung cho lập chỉ mục truy hồi, nạp ngữ cảnh cho Reader/Generator và hiển thị nguồn gốc trên Demo.

- **Canonical Storage**: `data/processed/corpus.jsonl` (và `tests/fixtures/mock_corpus.jsonl` cho kiểm thử độc lập).
- **Fields**:
  - `id: str` — **Bắt buộc**, duy nhất trên toàn `corpus.jsonl`, không rỗng. Quy ước định danh: `<domain>_<doc_id>_<chunk_idx>` (ví dụ `wiki_00123_0`, `law_00451_2`, `edu_qd3626_d5_0`).
  - `title: str` — **Bắt buộc**, không rỗng; chứa tiêu đề bài viết Wikipedia hoặc tên văn bản + chương/điều luật. Khi một văn bản dài bị chia thành nhiều chunk, mọi chunk con ĐỀU PHẢI giữ nguyên `title` gốc.
  - `text: str` — **Bắt buộc**, không rỗng; nội dung đoạn văn đã chuẩn hóa Unicode NFC và khoảng trắng.
  - `domain: Literal["wiki", "law", "edu"]` — **Bắt buộc**, chỉ nhận một trong 3 giá trị `{"wiki", "law", "edu"}`.
  - `source: str` — **Bắt buộc**, không rỗng; định danh nguồn gốc hoặc URL (ví dụ `taidng/UIT-ViQuAD2.0`, `wikimedia/wikipedia:20231101.vi`, `GreenNode/zalo-ai-legal-text-retrieval-vn`, `QĐ 3626/QĐ-ĐHQGHN`).
- **Validation Rules**:
  - `len(id.strip()) > 0`, `len(title.strip()) > 0`, `len(text.strip()) > 0`, `len(source.strip()) > 0`.
  - Không có hai dòng trong cùng `corpus.jsonl` mang cùng `id`.

### 2.2 `EvaluationSample`
Mẫu câu hỏi chuẩn hóa dùng để đánh giá Truy hồi (`Recall@k`, `MRR@10`), Đọc hiểu trích xuất (`EM`, `F1`), RAG và Kiểm định ảo giác.

- **Canonical Storage**: `data/processed/{wiki_val,wiki_test,law_val,law_test,edu_eval}.jsonl` (và `tests/fixtures/mock_{wiki,law}_eval.jsonl`).
- **Fields**:
  - `qid: str` — **Bắt buộc**, duy nhất trong từng tệp đánh giá, không rỗng.
  - `question: str` — **Bắt buộc**, câu hỏi tiếng Việt đã chuẩn hóa NFC, không rỗng.
  - `answers: list[str]` — **Bắt buộc**; danh sách các đáp án chuẩn. Nếu `is_impossible == True` thì BẮT BUỘC `answers == []`; nếu `is_impossible == False` trên miền QA (`wiki`) thì `len(answers) >= 1` và mọi phần tử không rỗng. Trên miền chỉ đánh giá truy hồi (`law`), `answers` có thể để `[]` khi không có đáp án trích xuất ngắn.
  - `positive_ids: list[str]` — **Bắt buộc**; danh sách `CorpusChunk.id` chứa bằng chứng đúng. Mọi `pid` trong `positive_ids` PHẢI tồn tại trong `corpus.jsonl`. Khi `is_impossible == True`, `positive_ids` có thể rỗng `[]` (hoặc lưu mã đoạn gây nhiễu gốc tùy cấu hình, nhưng đánh giá truy hồi chỉ tính mẫu có `len(positive_ids) >= 1`).
  - `is_impossible: bool` — **Bắt buộc**; cờ xác định câu hỏi không có đáp án trong tài liệu.
  - `domain: Literal["wiki", "law", "edu"]` — **Bắt buộc**.
- **Zero-Leakage Invariants**:
  - Miền `wiki`: tập tiêu đề bài viết (`title`) của `wiki_val.jsonl` và tập huấn luyện `wiki_train` có giao bằng rỗng ($\text{Titles}_{\text{train}} \cap \text{Titles}_{\text{val}} = \emptyset$); `wiki_test.jsonl` giữ nguyên hoàn toàn `validation` gốc của `UIT-ViQuAD 2.0`.
  - Miền `law`: tập chuỗi câu hỏi chuẩn hóa giữa `law_train`, `law_val.jsonl` và `law_test.jsonl` đôi một rời nhau ($\text{Queries}_{\text{train}} \cap \text{Queries}_{\text{test}} = \emptyset$, $\text{Queries}_{\text{val}} \cap \text{Queries}_{\text{test}} = \emptyset$).

### 2.3 `RetrievalCandidate`
Cặp kết quả trả về từ giao diện thống nhất `Retriever.retrieve(query, k)` ở phân hệ `src/retrieval/`.

- **Representation**: `tuple[str, float]` với cấu trúc `(chunk_id, score)`.
- **Fields**:
  - `chunk_id: str` — **Bắt buộc**, tham chiếu tới `CorpusChunk.id` hợp lệ.
  - `score: float` — **Bắt buộc**, số thực hữu hạn (`math.isfinite(score)`).
- **Validation Rules**:
  - Danh sách kết quả trả về có độ dài `0 <= len(results) <= k`.
  - Không chứa `chunk_id` trùng lặp trong cùng một danh sách trả về.
  - Thứ tự phần tử PHẢI giảm dần đơn điệu theo `score` (`results[i][1] >= results[i + 1][1]`).

### 2.4 `GroundedAnswer`
Đầu ra thống nhất cho cả Extractive Reader (`src/qa/reader.py`) lẫn Generative RAG (`src/generation/generator.py`) thông qua hàm `answer(question: str, contexts: list[dict]) -> dict`.

- **Fields**:
  - `answer: str` — **Bắt buộc**; chuỗi câu trả lời tiếng Việt (có gắn ký hiệu `[1]`, `[2]` ở nhánh sinh ngôn ngữ hoặc trích nguyên văn ở nhánh đọc hiểu) hoặc câu từ chối tường minh khi không đủ căn cứ.
  - `cited_ids: list[str]` — **Bắt buộc**; danh sách các mã nguồn được trích dẫn, không trùng lặp và bảo toàn thứ tự xuất hiện.
- **Validation & Grounding Rules**:
  - Mọi `cid` trong `cited_ids` BẮT BUỘC thuộc tập `{ctx["id"] for ctx in contexts}` (tuyệt đối không phát sinh mã trích dẫn vượt ngoài phạm vi `contexts` đầu vào).
  - Nếu hệ thống quyết định từ chối trả lời (abstention), `cited_ids` BẮT BUỘC phải là `[]`.
  - Nếu `contexts` rỗng `[]`, hệ thống BẮT BUỘC trả về thông điệp từ chối (hoặc rỗng ở mức reader nội bộ) với `cited_ids == []`.

### 2.5 `ContextualTrainingRecord`
Bản ghi dữ liệu huấn luyện QLoRA tự kiến tạo từ tập huấn luyện sạch tại `src/generation/qlora_dataset.py`.

- **Canonical Storage**: `data/processed/qlora_train.jsonl` (và `data/processed/qlora_val.jsonl`).
- **Fields**:
  - `sample_id: str` — **Bắt buộc**, duy nhất.
  - `qid: str` — **Bắt buộc**, mã câu hỏi nguồn trong tập huấn luyện sạch.
  - `question: str` — **Bắt buộc**, không rỗng.
  - `contexts: list[CorpusChunk]` — **Bắt buộc**, chứa $|\text{contexts}| = k$ đoạn văn với $k$ chọn ngẫu nhiên đều trong $[k_{\min}, k_{\max}] = [1, 5]$ cho mỗi mẫu (có seed; gồm đoạn vàng và/hoặc đoạn nhiễu từ BM25, vị trí đoạn vàng xáo ngẫu nhiên). Nếu vượt `max_seq_len` thì rút bớt đoạn nhiễu nên $k$ thực tế có thể nhỏ hơn.
  - `target_response: str` — **Bắt buộc**, câu trả lời mẫu tiếng Việt kèm ký hiệu trích dẫn `[i]` khớp chính xác với vị trí đoạn nguồn trong `contexts`, hoặc câu từ chối chuẩn khi `is_refusal == True`.
  - `target_cited_ids: list[str]` — **Bắt buộc**, danh sách `id` tương ứng với các ký hiệu `[i]` trong `target_response`; bằng `[]` khi `is_refusal == True`.
  - `is_refusal: bool` — **Bắt buộc**, `True` nếu câu hỏi thuộc nhóm `is_impossible` hoặc đoạn vàng cố ý bị loại bỏ để rèn kỹ năng từ chối.
- **State / Length Constraint**:
  - Tổng độ dài sau khi áp dụng chat template (system + user contexts + assistant `target_response`) PHẢI nằm trong giới hạn `max_seq_len = 1536` token để chạy vừa 1 GPU 15 GB VRAM. Mẫu vượt giới hạn được rút bớt đoạn nhiễu (không bao giờ bỏ đoạn vàng của mẫu có đáp án, không cắt `target_response`) cho tới khi vừa.

### 2.6 `HallucinationAuditSample`
Bản ghi kiểm định ảo giác tự động và chấm điểm thủ công (100 mẫu) xuất bởi `src/evaluation/hallucination_metrics.py`.

- **Canonical Storage**: `outputs/hallucination_audit_100.jsonl` và `outputs/hallucination_audit_100.csv`.
- **Fields**:
  - `audit_id: str` — **Bắt buộc**, định dạng `audit_001` .. `audit_100`. Tập 100 mẫu là ghép cặp: cùng 50 `qid` (25 wiki có đáp án, 15 wiki không có đáp án, 10 law; chọn có seed) × 2 hệ thống.
  - `system: Literal["zero_shot", "qlora"]` — **Bắt buộc**, hệ thống sinh ra `predicted_answer`.
  - `double_annotated: bool` — **Bắt buộc**, `True` cho 30 mẫu được hai người chấm độc lập để tính độ đồng thuận.
  - `qid: str` — **Bắt buộc**.
  - `domain: Literal["wiki", "law", "edu"]` — **Bắt buộc**.
  - `is_impossible: bool` — **Bắt buộc**.
  - `question: str` — **Bắt buộc**.
  - `contexts: list[CorpusChunk]` — **Bắt buộc** (trên CSV được tuần tự hóa gọn kèm `title` và đoạn trích).
  - `predicted_answer: str` — **Bắt buộc**.
  - `raw_citations: list[int]` — **Bắt buộc**, danh sách chỉ số `[n]` trích từ văn bản sinh trước bước lọc hợp lệ.
  - `valid_cited_ids: list[str]` — **Bắt buộc**, danh sách `cited_ids` sau hậu kiểm.
  - `auto_is_abstained: bool` — **Bắt buộc**, kết quả nhận diện từ chối theo cụm ngữ nghĩa tiếng Việt + `cited_ids == []`.
  - `auto_faithfulness_score: float` — **Bắt buộc**, điểm số trong `[0.0, 1.0]` từ bộ chấm NLI hoặc LLM-as-judge (`1.0` nếu từ chối đúng trên mẫu không đáp án, hoặc điểm entailment trung bình trên câu có đáp án).
  - `human_grounding_label: Literal["grounded", "intrinsic_hallucination", "extrinsic_hallucination", "correct_abstention", "false_abstention"] | None` — Khởi tạo là `None` (hoặc chuỗi rỗng trên CSV) để người chấm điền thủ công.
  - `human_notes: str` — Tùy chọn, mặc định `""`.

---

## 3. Vòng đời Chuyển đổi Trạng thái Dữ liệu

1. **Chuẩn hóa Kho (`corpus_builder.py`)**: `Dữ liệu thô (data/raw/)` -> `Làm sạch NFC + Kiểm tra chống rò rỉ` -> `Chunking giữ tiêu đề` -> `CorpusChunk` + `EvaluationSample`.
2. **Truy hồi (`Retriever.retrieve`)**: `question: str` -> `Truy vấn chỉ mục (BM25 / Dense / Hybrid / Reranker)` -> `list[RetrievalCandidate]` -> `Ánh xạ tra cứu sang list[CorpusChunk]`.
3. **Trích xuất / Sinh (`answer`)**: `(question, list[CorpusChunk])` -> `Suy luận mô hình + Hậu xử lý ngưỡng / lọc chỉ số trích dẫn` -> `GroundedAnswer`.
4. **Kiểm định (`hallucination_metrics.py`)**: `(EvaluationSample, list[CorpusChunk], GroundedAnswer)` -> `Tính EM/F1, Citation Accuracy, Abstention, NLI Faithfulness` -> `HallucinationAuditSample` (xuất 100 mẫu phân tầng).
