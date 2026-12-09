# Contract: Cấu hình YAML, CLI Scripts & Giao diện Chatbot Demo

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02

Tài liệu này quy định cấu trúc các tệp cấu hình dưới `configs/`, tham số dòng lệnh của `scripts/` và hợp đồng giao diện web Chatbot Demo: `Chainlit` tại `src/demo/chainlit_app.py` (T060) trên phần xử lý `DemoBackend` của `src/demo/app.py`.

---

## 1. Hợp đồng Cấu hình YAML (`configs/`)

Mọi tệp YAML dưới `configs/` BẮT BUỘC có khối dùng chung `experiment` và `wandb` để `src/runtime.py` nạp đồng nhất:

```yaml
experiment:
  name: "exp_name"
  seed: 42
  output_dir: "outputs/exp_name"

wandb:
  enabled: true
  project: "vietnamese-qa-rag"
  mode: "online"   # "online" | "offline" | "disabled"
```

### Danh sách 6 tệp cấu hình riêng theo phân hệ

| Tệp cấu hình | Phân hệ / Chủ sở hữu | Khóa cấu hình đặc thù chính |
|---|---|---|
| `configs/corpus.yaml` | TV2 (`retrieval`) | `raw_dir`, `processed_dir`, `wiki_distractors`, `chunk_size`, `chunk_overlap`, `val_ratio` |
| `configs/retrieval.yaml` | TV2 (`retrieval`) | `bm25.k1`, `bm25.b`, `bm25.tokenizer` (`syllable`\|`word`), `dense.model_name` (`BAAI/bge-m3` / checkpoint DPR), `dpr.base_model` (`vinai/phobert-base-v2`), `dpr.temperature`, `dpr.hard_negatives`, `hybrid.k_rrf`, `hybrid.w_bm25`, `hybrid.w_dense`, `reranker.model_name` (`BAAI/bge-reranker-v2-m3`), `eval.ks` |
| `configs/qa_xlmr.yaml` | TV3 (`qa`) | `model_name: "FacebookAI/xlm-roberta-base"`, `word_segment: false`, `max_len: 384`, `stride: 128`, `n_best_size: 20`, `max_answer_len: 40`, `null_threshold_grid` |
| `configs/qa_phobert.yaml` | TV3 (`qa`) | `model_name: "vinai/phobert-base-v2"`, `word_segment: true`, `segmenter: "auto"` (`auto`\|`py_vncorenlp`\|`underthesea`, như `src/retrieval/tokenizers.py`), `max_len: 256`, `stride: 64`, `n_best_size: 20`, `max_answer_len: 40`, `null_threshold_grid` |
| `configs/generation_qlora.yaml` | TV3 (`generation`) | `base_model: "Qwen/Qwen3-4B"`, `enable_thinking: false`, `quantization.load_in_4bit: true`, `quantization.bnb_4bit_quant_type: "nf4"`, `lora.r: 16`, `lora.lora_alpha: 32`, `training.max_seq_len: 1536`, `training.gradient_checkpointing: true`, `qlora_data.{k_min,k_max,refusal_natural_ratio,refusal_drop_gold_ratio}`, `retrieval_k: 5`, `nli_model: "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"`, `audit_sample_size: 100`, `audit.{n_questions,strata,double_annotated,qids_path}`, `prompt.{system,context_template,user_template,refusal_text,refusal_patterns}` |
| `configs/demo.yaml` | TV3 (`demo`) | `retriever_mode`, `reader_mode` (`generative`\|`extractive`), `top_k: 5`, `share: false`, `server_port: 7860`, `use_mock_fallback: false` |

---

## 2. Hợp đồng CLI Scripts (`scripts/`)

Mọi script huấn luyện và đánh giá nhận tối thiểu `--config <path>` (tùy chọn ghi đè `--mock` để chạy kiểm định nhanh bằng `tests/fixtures/` hoặc `--override key=value`):

- **TV2 (`retrieval`)**:
  - `python scripts/build_corpus.py --config configs/corpus.yaml` -> xuất `corpus.jsonl`, `*_val.jsonl`, `*_test.jsonl` và chạy tự động kiểm định chống rò rỉ.
  - `python scripts/train_dpr.py --config configs/retrieval.yaml` -> huấn luyện Bi-encoder DPR (`PhoBERT-base-v2`) với InfoNCE + in-batch negatives + BM25 hard negatives, lưu checkpoint vào `checkpoints/dpr/`.
  - `python scripts/eval_retrieval.py --config configs/retrieval.yaml` -> đánh giá BM25 (âm tiết/tách từ), Dense zero-shot (`bge-m3`), Dense DPR, Hybrid RRF và Reranker (`bge-reranker-v2-m3`) tách biệt theo miền, xuất bảng `Recall@1,5,10,20` và `MRR@10`.
- **TV2 + TV3 (`qa`)** (chia lại từ TV1 ngày 2026-12-09):
  - `python scripts/train_qa.py --config configs/qa_xlmr.yaml` (hoặc `configs/qa_phobert.yaml`) -> huấn luyện mô hình Reader, dò $\tau_{\text{null}}$ trên `wiki_val.jsonl`, lưu checkpoint vào `checkpoints/`.
  - `python scripts/eval_qa.py --config configs/qa_phobert.yaml` -> đánh giá `EM`/`F1` (HasAns, NoAns, Overall) trên `wiki_test.jsonl` và chạy chế độ Extractive RAG baseline qua `answer(question, contexts)`.
- **TV3 (`generation` & `demo`)**:
  - `python scripts/build_qlora_data.py --config configs/generation_qlora.yaml` -> sinh `data/processed/qlora_train.jsonl` và `qlora_val.jsonl` từ tập train sạch.
  - `python scripts/train_qlora.py --config configs/generation_qlora.yaml` -> tinh chỉnh QLoRA 4-bit NF4 trên 1 GPU 15 GB VRAM, lưu LoRA adapter vào `checkpoints/qlora/`.
  - `python scripts/eval_rag.py --config configs/generation_qlora.yaml` -> đánh giá zero-shot LLM, QLoRA LLM và Extractive RAG baseline; xuất bảng `EM`/`F1`, `Answer Containment` (`Chứa đáp án`), `Citation Precision/Recall`, `False Answer/Abstention`, `NLI Faithfulness`, thời gian phản hồi trung bình (`latency_sec`) và `outputs/hallucination_audit_100.{jsonl,csv}`.
  - `python scripts/summarize_audit.py prepare` -> tạo `data/annotations/audit_annotator{1,2}.csv` (100 và 30 mẫu, ẩn tên hệ thống) và `HUONG_DAN_CHAM.md` từ `audit.output_jsonl`; không ghi đè nếu thiếu `--force`.
  - `python scripts/summarize_audit.py summarize [--partial] [--mock] [--output-dir outputs/audit_summary]` -> kiểm tra nhãn (thiếu, sai, trùng: mã thoát 1, trừ khi `--partial`), ghi `summary.json` (tỉ lệ nhãn theo hệ thống và tầng, Cohen's kappa, đối chiếu chỉ số tự động) và `disagreements.csv`.
  - `python scripts/run_demo.py --config configs/demo.yaml` -> khởi chạy giao diện web Chainlit (`--override share=true`: link công khai qua Cloudflare khi chạy trên Kaggle).
- **Tích hợp toàn hệ thống (Phase 6)**:
  - `python scripts/reproduce_all.py` -> chạy tuần tự các kịch bản đánh giá và xuất toàn bộ bảng kết quả báo cáo cuối vào `outputs/final_tables/`.
    - Các bước, tham số và thư mục kết quả nằm trong `configs/reproduce.yaml`. Cờ: `--mock` (giả lập, ghi vào `outputs/final_tables_mock/`), `--steps <tên...>`, `--collect-only` (chỉ dựng bảng từ kết quả có sẵn, vd. chép từ Kaggle về), `--dry-run`. Mỗi bảng ghi ra `.csv`, `.md`, `.tex`; kèm `README.md` (trạng thái từng bước) và `manifest.json`. Mã thoát 1 nếu có bước lỗi.
    - Bảng truy hồi chép `retrieval_table.{csv,md}` của `scripts/eval_retrieval.py`; bảng RAG đọc `summary.json` của `scripts/eval_rag.py`; bảng chấm tay (`audit_*`) đọc `summary.json` của `scripts/summarize_audit.py summarize`.
    - `scripts/eval_qa.py` (T038) PHẢI nhận `--output-dir <thư mục>` (và `--mock`) rồi ghi `<thư mục>/summary.json` dạng `{"models": {"<tên run>": {"overall": {"em", "f1", "count"}, "has_ans": {...}, "no_ans": {...}, "null_threshold": τ}}}` (em/f1 trong [0, 1], cùng định dạng `evaluate_qa`).

---

## 3. Hợp đồng Giao diện Chatbot Demo (`src/demo/chainlit_app.py`, dự phòng `src/demo/app.py`)

- **Đầu vào người dùng**:
  - `question: str` — Câu hỏi tiếng Việt.
  - `domain_filter: Literal["all", "wiki", "law", "edu"]` — Lựa chọn lọc miền tài liệu (mặc định `"all"`).
  - `retriever_mode: Literal["bm25", "dense", "hybrid", "rerank"]` — Chế độ truy hồi (mặc định cấu hình từ `configs/demo.yaml`).
  - `reader_mode: Literal["generative", "extractive"]` — Lựa chọn bộ trả lời sinh (RAG) hoặc trích xuất (Reader Baseline).
  - `top_k: int` — Số đoạn tài liệu truy hồi (mặc định `5`, giới hạn `1..10`).
- **Đầu ra hiển thị trên UI**:
  1. **Khung Câu trả lời**: Văn bản trả lời kèm ký hiệu `[1]`, `[2]` hoặc thông báo từ chối rõ ràng khi thiếu căn cứ, kèm hiển thị thời gian phản hồi (`latency_sec`) để kiểm chứng ngưỡng `< 15s`; nếu câu hỏi rỗng, hiển thị nhắc nhở nhập câu hỏi hợp lệ.
  2. **Bảng / Thẻ Nguồn Trích dẫn**: Danh sách các đoạn `contexts` (tô sáng các đoạn nằm trong `cited_ids`), mỗi thẻ hiển thị đủ: chỉ số `[i]`, `chunk.id`, `chunk.domain`, `chunk.title`, điểm số truy hồi, `chunk.source`, và nguyên văn `chunk.text`.
