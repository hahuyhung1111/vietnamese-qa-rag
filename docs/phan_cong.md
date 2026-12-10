# Phân công và kế hoạch 6 tuần

## Nguyên tắc chia việc

1. **Mỗi người có một phần huấn luyện mô hình riêng.** Cả ba đều có kết quả thí nghiệm của mình để viết báo cáo và trả lời vấn đáp.
2. **Ghép nối qua interface cố định** (mục cuối). Ba phần chạy song song, không chờ nhau.
3. **Review chéo code mỗi tuần.** Vấn đáp sẽ hỏi cả phần của bạn khác, và điểm vấn đáp dưới 4/10 sẽ chặn tổng điểm tối đa 5/10.
4. **Mỗi người tự commit phần của mình.** Lịch sử commit đều đặn được tính vào điểm quá trình.

## Vai trò

### TV1: Trần Trung Hiếu (Extractive QA, reader)
> Từ 2026-12-09, phần Extractive QA được chia lại cho TV2 (dữ liệu) và TV3 (mô hình, đánh giá); chi tiết ở `specs/001-vietnamese-qa-rag/tasks.md`, Phase 4. Các mục dưới đây giữ làm mô tả phạm vi.

- Xử lý UIT-ViQuAD 2.0: tách từ cho PhoBERT, **căn lại vị trí span** sau khi tách từ, chia train/val/test.
- Fine-tune **PhoBERT** và **XLM-R** cho extractive QA, có xử lý câu hỏi không có đáp án theo kiểu SQuAD 2.0.
- **Tự cài:** hậu xử lý chọn span (start/end logits, giới hạn độ dài), sliding window cho đoạn dài, hàm EM/F1.
- Ablation: PhoBERT và XLM-R, có hoặc không có tách từ, độ dài max_len/stride, ngưỡng no-answer.
- Ghép vào RAG làm **reader trích xuất** (retriever + PhoBERT), một baseline để so với LLM sinh.

### TV2: Nguyễn Bảo Duy (Kho tài liệu và retriever)
- Xây **kho hai miền**: Wikipedia (ViQuAD cùng bài nhiễu) và pháp luật (Zalo Legal). Gồm làm sạch, chunking, metadata.
- **Tự cài BM25** (so tokenize theo âm tiết và theo từ) và **hybrid bằng RRF**.
- Dense: chạy zero-shot với embedding đa ngôn ngữ có sẵn, sau đó **tự huấn luyện bi-encoder** bằng contrastive loss với in-batch negatives (kiểu DPR) trên ViQuAD train.
- Thêm reranker cross-encoder (mở rộng).
- Đánh giá Recall@k, MRR **theo từng miền**. Ablation: kích thước chunk, k, trọng số hybrid.
- **Extractive QA, phần dữ liệu (nhận từ TV1):** tự cài căn lại vị trí span sau khi tách từ (`src/qa/span_alignment.py`), sliding window cho đoạn dài (`src/qa/sliding_window.py`), cầu nối tokenizer nhanh/chậm PhoBERT và segmenter (`src/qa/encoding.py`), nạp và chia ViQuAD train/val/test (`src/qa/data_utils.py`), kiểm thử tại `tests/unit/test_qa_data_unit.py`.

### TV3: Hà Huy Hưng (LLM, LoRA, ảo giác, demo)
- Chọn LLM mã nguồn mở cỡ 1.5B–7B hỗ trợ tiếng Việt. Thiết kế prompt có trích dẫn nguồn [1], [2] và cho phép từ chối khi không có thông tin.
- **QLoRA fine-tune** trên dữ liệu dạng (ngữ cảnh truy hồi, câu hỏi, câu trả lời) sinh từ ViQuAD train, gồm cả mẫu cần từ chối.
- **Đánh giá ảo giác:** tỉ lệ trả lời bừa câu không có đáp án, độ trung thực so với ngữ cảnh (LLM-as-judge hoặc NLI), kèm chấm tay 100 mẫu.
- Chatbot demo bằng Chainlit, hiển thị câu trả lời kèm đoạn nguồn.
- **Extractive QA, phần mô hình và đánh giá (nhận từ TV1):** fine-tune PhoBERT và XLM-R (`src/qa/trainer.py`), tự cài hậu xử lý chọn span và ngưỡng no-answer (`src/qa/postprocess.py`), hàm EM/F1 (`src/evaluation/qa_metrics.py`), reader trích xuất `answer` (`src/qa/reader.py`) làm baseline so với LLM sinh, ablation QA.

### Việc chung
- **(Mở rộng, nếu kịp) Kho quy chế đào tạo ĐHQGHN cho demo:** nếu dùng để đánh giá thì mỗi người soạn khoảng 30 câu hỏi kèm điều khoản nguồn.
- Mỗi người viết phần báo cáo của mình. TV1 phụ trách ghép báo cáo LaTeX, TV3 phụ trách slide.

## Kế hoạch theo tuần

| Tuần | TV1 (QA) | TV2 (Retriever) | TV3 (LLM) | Nộp |
|---|---|---|---|---|
| 1 | Đọc PhoBERT, SQuAD 2.0; tải ViQuAD | Đọc BM25, DPR; thu thập kho | Đọc RAG, LoRA; chạy thử LLM trên Kaggle | **Proposal** |
| 2 | Baseline XLM-R QA | BM25 tự cài cùng dense zero-shot | RAG baseline: BM25 + LLM zero-shot | |
| 3 | PhoBERT QA, tách từ, căn span | Hybrid RRF; bắt đầu huấn luyện bi-encoder | Pipeline đánh giá câu trả lời | **Milestone** |
| 4 | Ablation QA; ghép reader vào RAG | Fine-tune bi-encoder; ablation chunk | QLoRA fine-tune LLM | |
| 5 | Phân tích lỗi QA | Reranker; phân tích theo miền | Đánh giá ảo giác; demo | Bản nháp |
| 6 | Báo cáo | Báo cáo | Slide, demo | **Bản cuối** |

## Interface giữa các phần

**Kho tài liệu** `data/processed/corpus.jsonl`, mỗi dòng một chunk:
```json
{"id": "wiki_00123_3", "title": "...", "text": "...", "domain": "wiki|law|edu", "source": "url hoặc tên văn bản"}
```

**Bộ câu hỏi đánh giá** `data/processed/<domain>_eval.jsonl`:
```json
{"qid": "...", "question": "...", "answers": ["..."], "positive_ids": ["wiki_00123_3"], "is_impossible": false, "domain": "wiki"}
```

**Retriever** (`src/retrieval/`):
```python
class Retriever:
    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:  # [(chunk_id, score), ...]
        ...
```

**Reader / Generator** (`src/qa/`, `src/generation/`):
```python
def answer(question: str, contexts: list[dict]) -> dict:  # {"answer": str, "cited_ids": [...]}
    ...
```
