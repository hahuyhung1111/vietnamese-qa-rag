# Quickstart Validation Guide: Hệ thống Hỏi đáp Tiếng Việt Đa miền

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02 | **Plan**: [plan.md](./plan.md)

Tài liệu này mô tả các bước cài đặt môi trường, kiểm thử hợp đồng độc lập theo từng thành viên bằng dữ liệu giả lập và quy trình chạy thực nghiệm đầu-cuối trong giới hạn 1 GPU 15–16 GB VRAM.

---

## 1. Điều kiện Tiên quyết & Cài đặt Môi trường

- **Hệ thống**: Python 3.11+, Git; đối với huấn luyện Dense DPR / QA / QLoRA cần 1 GPU CUDA tối thiểu 15 GB VRAM (như Kaggle Tesla T4).
- **Java Runtime (cho `py_vncorenlp`)**: Yêu cầu JDK/JRE 8+ nếu dùng tách từ VnCoreNLP; trên môi trường không có Java có thể cấu hình fallback `underthesea` trong YAML.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / Kaggle:
# source .venv/bin/activate

pip install -r requirements.txt
```

Đối với môi trường ngoại tuyến hoặc chưa đăng nhập Weights & Biases:
```bash
export WANDB_MODE=offline   # PowerShell: $env:WANDB_MODE = "offline"
```

---

## 2. Kiểm định Độc lập Bằng Bộ Giả lập Hợp đồng (Chạy Trước Khi Ghép Nối)

Mỗi thành viên có thể chạy kiểm thử đơn vị và kiểm thử hợp đồng cho phân hệ của mình mà không cần chờ dữ liệu thật hay checkpoint của thành viên khác (sử dụng `tests/fixtures/` và `tests/mocks.py`):

```bash
# TV2 - Kho tài liệu, BM25, Hybrid RRF, chỉ số Recall@k / MRR@10
pytest tests/contract/test_retrieval_contract.py tests/unit/test_retrieval_unit.py

# TV1 - Căn chỉnh span, Sliding window, hậu xử lý SQuAD 2.0, EM/F1 & Reader contract
pytest tests/contract/test_qa_contract.py tests/unit/test_qa_unit.py

# TV3 - Lọc cited_ids, nhận diện từ chối ngữ nghĩa, Hallucination audit & Demo smoke
pytest tests/contract/test_generation_contract.py tests/unit/test_generation_unit.py
```

**Kết quả kỳ vọng**: Toàn bộ test hợp đồng xác nhận chữ ký `Retriever.retrieve(query, k)` và `answer(question, contexts)` khớp schema [data-schemas.md](./contracts/data-schemas.md) và [python-interfaces.md](./contracts/python-interfaces.md), không có ngoại lệ trên câu hỏi rỗng, văn bản dài hoặc trích dẫn vượt phạm vi.

---

## 3. Tải Dữ liệu & Xây Kho Đa miền Chống Rò rỉ (TV2)

```bash
# Bước 1: Tải UIT-ViQuAD 2.0 và Zalo Legal vào data/raw/
python scripts/download_data.py

# Bước 2: Chuẩn hóa corpus.jsonl, tách tập val/test và kiểm định chống rò rỉ tự động
python scripts/build_corpus.py --config configs/corpus.yaml
```

**Kết quả kỳ vọng**:
- Sinh ra `data/processed/corpus.jsonl`, các tệp `wiki_{train_qa,val,test}.jsonl`, `law_{train,val,test}.jsonl` và danh sách ID chia tập cố định `data/splits/{wiki_val_titles,wiki_test_qids,law_val_qids,law_test_qids}.txt`.
- Bộ kiểm định tự động khẳng định 0% trùng `title` giữa `wiki_train` và `wiki_val`, và 0% trùng câu hỏi giữa `law_train`/`law_val` với `law_test`.
- Kiểm tra `git status --short` không thấy tệp nào dưới `data/raw/` hoặc `data/processed/` xuất hiện trong vùng theo dõi của Git (chỉ cho phép `data/splits/*.txt`).

---

## 4. Quy trình Thực nghiệm Song song theo 3 User Stories

### User Story 1 — Truy hồi Đa miền (TV2: Nguyễn Bảo Duy)
```bash
# Huấn luyện Bi-encoder DPR (PhoBERT-base-v2 + InfoNCE + BM25 hard negatives)
python scripts/train_dpr.py --config configs/retrieval.yaml

# Đánh giá 4 cấp độ truy hồi (BM25, Dense zero-shot/DPR, Hybrid RRF, Reranker) theo từng miền
python scripts/eval_retrieval.py --config configs/retrieval.yaml
```
**Kết quả kỳ vọng**: Bảng kết quả `Recall@1, 5, 10, 20` và `MRR@10` tách biệt cho miền `wiki` và `law`, kèm log phiên chạy trên W&B.

### User Story 2 — Extractive QA & Reader Baseline (TV1: Trần Trung Hiếu)
```bash
# Huấn luyện Baseline XLM-RoBERTa-base (không tách từ) & PhoBERT-base-v2 (tách từ + căn span)
python scripts/train_qa.py --config configs/qa_xlmr.yaml
python scripts/train_qa.py --config configs/qa_phobert.yaml

# Đánh giá EM/F1 (HasAns, NoAns, Overall) và Extractive RAG baseline
python scripts/eval_qa.py --config configs/qa_phobert.yaml
```
**Kết quả kỳ vọng**: Bảng `EM` và `F1` phân tách 3 nhóm (`overall`, `has_ans`, `no_ans`), xác nhận ngưỡng `no-answer` chỉ dò trên `wiki_val.jsonl` trước khi báo cáo một lần trên `wiki_test.jsonl`.

### User Story 3 — QLoRA RAG, Kiểm định Ảo giác & Chatbot Demo (TV3: Hà Huy Hưng)
```bash
# Bước 1: Tạo tập dữ liệu huấn luyện QLoRA có ngữ cảnh truy hồi và mẫu từ chối
python scripts/build_qlora_data.py --config configs/generation_qlora.yaml

# Bước 2: Tinh chỉnh QLoRA 4-bit NF4 cho Qwen3-4B (trong giới hạn <= 15 GB VRAM)
python scripts/train_qlora.py --config configs/generation_qlora.yaml

# Bước 3: Đánh giá RAG, độ chính xác trích dẫn, Faithfulness NLI và xuất 100 mẫu chấm tay
# (trên Kaggle: notebooks/04_eval_rag.ipynb, 500 câu mỗi miền, khoảng 3 giờ trên T4)
python scripts/eval_rag.py --config configs/generation_qlora.yaml --systems zero_shot qlora --k 5 --limit 500
python scripts/summarize_audit.py prepare     # tạo tệp chấm cho hai người trong data/annotations/
python scripts/summarize_audit.py summarize   # sau khi chấm: tỉ lệ nhãn, Cohen's kappa, đối chiếu chỉ số tự động

# Bước 4: Khởi chạy giao diện web Chatbot Demo bằng Chainlit
python scripts/run_demo.py --config configs/demo.yaml
```
**Kết quả kỳ vọng**:
- Quá trình huấn luyện QLoRA hoàn tất trên 1 GPU T4 không gặp lỗi `CUDA out of memory`.
- Sinh ra `outputs/hallucination_audit_100.jsonl` và `.csv` gồm đúng 100 mẫu ghép cặp đối chứng (30 mẫu `double_annotated=True`), cùng bảng thời gian phản hồi trung bình (`< 15 giây`/câu hỏi).
- Ứng dụng Chainlit mở tại `http://127.0.0.1:7860`, hiển thị câu trả lời (hoặc từ chối), thời gian phản hồi (`latency_sec`) cùng đầy đủ tiêu đề và nguyên văn các đoạn nguồn trích dẫn.

---

## 5. Ghép nối Toàn Hệ thống & Tái tạo Bảng Kết quả Cuối

```bash
# Kiểm thử tích hợp toàn luồng US1 -> US2 & US3 -> Evaluation
pytest tests/contract/test_e2e_pipeline.py

# Tái tạo toàn bộ bảng kết quả thực nghiệm cuối vào outputs/final_tables/
python scripts/reproduce_all.py
```
