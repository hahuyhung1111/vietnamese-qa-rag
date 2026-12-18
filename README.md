# Vietnamese QA & RAG

> Vietnamese question answering over a multi-domain corpus: a fine-tuned extractive reader (PhoBERT / XLM-R) and a Retrieval-Augmented Generation system with BM25, dense and hybrid retrieval plus an open-source LLM (QLoRA-tuned), evaluated for retrieval quality, answer accuracy and hallucination.

Bài tập lớn môn Học sâu, **Đề tài 10: Hỏi đáp tiếng Việt, extractive QA và RAG**.

## Thành viên

| Thành viên | MSSV | Phụ trách chính |
|---|---|---|
| Hà Huy Hưng | 24022348 | LLM, LoRA, đánh giá ảo giác, demo  |
| Nguyễn Bảo Duy | 24022312 | Kho tài liệu và retriever |
| Trần Trung Hiếu | 24022330 | Extractive QA (reader) |

Chi tiết phân công: [docs/phan_cong.md](docs/phan_cong.md) · Bài báo cần đọc: [docs/bai_bao_can_doc.md](docs/bai_bao_can_doc.md)

## Cấu trúc thư mục

```
src/
  qa/           # fine-tune PhoBERT/XLM-R cho extractive QA, hậu xử lý span
  retrieval/    # chunking, BM25 (tự cài), dense bi-encoder, hybrid RRF, reranker
  generation/   # prompt, LLM inference, QLoRA fine-tune
  evaluation/   # EM/F1, Recall@k, MRR, đánh giá ảo giác
  demo/         # chatbot Chainlit
configs/        # file YAML cấu hình thí nghiệm
scripts/        # script tải dữ liệu, huấn luyện, đánh giá
notebooks/      # notebook khám phá dữ liệu, chạy trên Kaggle
data/           # (không commit) dữ liệu gốc và đã xử lý
reports/        # proposal, milestone, báo cáo cuối (LaTeX, template ACL)
```

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Kiểm thử (không cần GPU, dùng dữ liệu và mô hình giả lập trong `tests/`):

```bash
python -m pytest tests -q
```

## Tải dữ liệu

Dữ liệu và trọng số mô hình **không** được đưa vào repo. Tải về bằng:

```bash
python scripts/download_data.py            # tải cả hai bộ vào data/raw/
python scripts/download_data.py --only viquad
```

Kết quả: `data/raw/viquad/{train,validation,test}.jsonl` và `data/raw/zalo_legal/{corpus,queries,qrels_train,qrels_test}.jsonl` (tổng khoảng 165 MB).

Chuẩn hóa kho tài liệu đa miền và các tập đánh giá vào `data/processed/` (danh sách chia tập cố định đã commit trong `data/splits/`):

```bash
python scripts/build_corpus.py --config configs/corpus.yaml
```

| Miền | Nguồn | Vai trò |
|---|---|---|
| Bách khoa | UIT-ViQuAD 2.0 cùng các bài Wikipedia tiếng Việt làm nhiễu | QA, nhãn truy hồi tự động, câu hỏi không có đáp án |
| Pháp luật | Văn bản quy phạm pháp luật (Zalo AI Legal Text Retrieval) | Truy hồi theo miền chuyên ngành |
| Giáo dục (mở rộng, nếu kịp) | Quy chế đào tạo ĐHQGHN | Kho cho chatbot demo |

**Link tải** (các bản trên HuggingFace đều là bản sao lại, không phải bản phát hành chính thức; cần kiểm tra license và số lượng khi tải):

| Dữ liệu | Link | Ghi chú |
|---|---|---|
| UIT-ViQuAD 2.0 | [taidng/UIT-ViQuAD2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) | `load_dataset("taidng/UIT-ViQuAD2.0")`. Train 28.454 (9.216 câu không có đáp án), validation 3.814 (1.161). **Test 7.301 câu không có nhãn**, nên dùng validation làm test |
| Wikipedia tiếng Việt | [wikimedia/wikipedia, `20231101.vi`](https://huggingface.co/datasets/wikimedia/wikipedia) | `load_dataset("wikimedia/wikipedia", "20231101.vi")`. Khoảng 1,29 triệu bài (~730 MB parquet); chỉ lấy một phần làm nhiễu. License CC BY-SA |
| Zalo Legal | [GreenNode/zalo-ai-legal-text-retrieval-vn](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) | **Dùng bản này.** 61.425 điều luật, 3.196 câu hỏi khác nhau (2.432 train, 788 test; file `queries.jsonl` có 3.298 dòng do trùng id, và 24 câu nằm ở cả train lẫn test nên phải loại). Chưa có validation, phải tự tách. License MIT. Config `default` bị lỗi parquet, nên script tải thẳng file JSONL |
| Quy chế đào tạo ĐHQGHN (QĐ 3626/QĐ-ĐHQGHN, 2022) | [Trang văn bản trên USSH](https://ussh.vnu.edu.vn/eng/van-ban/detail/Quy-che-dao-tao-dai-hoc-tai-Dai-hoc-Quoc-gia-Ha-Noi-Ap-dung-tu-khoa-QH-2022-X-19452/) | 9 chương, 51 điều, áp dụng từ khóa QH-2022. Tải PDF từ trang này hoặc hỏi Phòng Đào tạo UET |
| Thông tư 08/2021/TT-BGDĐT (Quy chế đào tạo đại học) | [PDF trên vbpl.vn](https://vbpl.vn/FileData/TW/Lists/vbpq/Attachments/147704/VanBanGoc_08-2021-TT-BGDĐT%20full.pdf) | Quy chế cấp Bộ (mở rộng) |

## Huấn luyện

Mọi siêu tham số nằm trong `configs/*.yaml`; ghi đè từng giá trị bằng `--override a.b=value`. Huấn luyện chạy trên Kaggle hoặc Colab (GPU T4), log công khai trên [Weights & Biases (`vietnamese-qa-rag`)](https://wandb.ai/hahuyhung1111-vnu-university-of-engineering-and-technology/vietnamese-qa-rag).

**QLoRA cho Qwen3-4B** (cấu hình `configs/generation_qlora.yaml`; trên Kaggle dùng `notebooks/03_train_qlora.ipynb`):

```bash
# Tạo dữ liệu huấn luyện (chỉ cần CPU): 6.000 mẫu, 30% mẫu dạy từ chối
python scripts/build_qlora_data.py --override qlora_data.distractor_source=random
# Huấn luyện 1 epoch (khoảng 4 giờ trên 2 x T4); --resume để chạy tiếp khi phiên bị ngắt
python scripts/train_qlora.py
```

**Reader trích xuất** (PhoBERT có tách từ bằng underthesea và XLM-R; dò ngưỡng τ_null trên val nội bộ, ghi `qa_meta.json` cạnh checkpoint):

```bash
python scripts/train_qa.py --config configs/qa_phobert.yaml --override model.segmenter=underthesea
python scripts/train_qa.py --config configs/qa_xlmr.yaml
```

**Bi-encoder DPR** cho truy hồi dense (cấu hình `configs/retrieval.yaml`; trên Kaggle dùng `notebooks/05_us1_retrieval_dpr_eval.ipynb`):

```bash
python scripts/train_dpr.py
```

**Trọng số đã huấn luyện (công khai):**
- **Adapter QLoRA** (LoRA `r = 16` trên `q/k/v/o_proj`, 30% mẫu từ chối): [Kaggle: huyhung1110/qwen3-4b-qlora-adapter-30](https://www.kaggle.com/datasets/huyhung1110/qwen3-4b-qlora-adapter-30) (kèm `data/qlora_train.jsonl`). Trỏ `lora.adapter_dir` (hoặc `adapter_dir` của demo) tới thư mục `checkpoints/qlora` chứa `adapter_config.json`.
- **Bi-encoder DPR, reader PhoBERT và reader XLM-R**: cùng một thư mục [Google Drive](https://drive.google.com/drive/folders/1a7Jk2Ds8etztqkeNAqWE8FhJ3CuIj8cL), gồm 3 tệp:
  - `us1_dpr_checkpoint.zip`: Bi-encoder DPR (`vinai/phobert-base-v2`, 2 encoder độc lập). Giải nén rồi trỏ `dpr.checkpoint_dir` tới thư mục này.
  - `us2_qa_phobert_checkpoint.zip`: reader PhoBERT (có `qa_meta.json` chứa ngưỡng τ_null và cửa sổ trượt). Giải nén vào `checkpoints/qa-phobert` (`reader.checkpoint_dir` trong `configs/qa_phobert.yaml`), hoặc trỏ `extractive_checkpoint_dir` của demo tới thư mục này.
  - `us2_qa_xlmr_checkpoint.zip`: reader XLM-R, dùng tương tự với `configs/qa_xlmr.yaml`.

## Đánh giá

```bash
# Truy hồi: Recall@k, MRR@10 theo miền trên tập test; ablation trên val
python scripts/eval_retrieval.py --split test
python scripts/eval_retrieval.py --split val --ablation all

# Extractive QA trên đoạn cho sẵn (test ViQuAD 2.0): EM/F1, cửa sổ 192:48, đường cong theo τ_null
python scripts/eval_qa.py --config configs/qa_xlmr.yaml configs/qa_phobert.yaml --windows 192:48 --sweep-threshold

# Qwen3-4B zero-shot và QLoRA trên tập val nội bộ (300 câu): notebooks/02_zero_shot_val.ipynb, MODE = "zero_shot" | "qlora"

# Đánh giá RAG trên tập test: Extractive RAG, Qwen zero-shot, Qwen + QLoRA trên cùng ngữ cảnh truy hồi
# (trên Kaggle dùng notebooks/04_eval_rag.ipynb, RUN = "main" | "ksweep")
python scripts/eval_rag.py --mock                                  # thử toàn bộ luồng trên máy không có GPU
python scripts/eval_rag.py --k 5 --limit 500                       # bảng chính và 100 mẫu chấm tay
python scripts/eval_rag.py --k 1 3 5 10 --limit 300 --no-nli \
    --override eval.output_dir=outputs/eval_rag_ksweep audit_sample_size=0   # khảo sát số đoạn k

# Chấm tay 100 mẫu ảo giác (hướng dẫn trong data/annotations/HUONG_DAN_CHAM.md)
python scripts/summarize_audit.py summarize

# Dựng toàn bộ bảng của báo cáo từ các kết quả trên vào outputs/final_tables/
python scripts/reproduce_all.py --collect-only
```

**Chatbot Demo** (Chainlit, mở http://127.0.0.1:7860):

```bash
# Máy không có GPU (dùng kho mẫu + BM25 + bộ trả lời giả lập để test giao diện ngay)
python scripts/run_demo.py --override use_mock_fallback=true corpus_path=tests/fixtures/mock_corpus.jsonl retriever_mode=bm25
# Chạy thật cục bộ (cần kho, chỉ mục, adapter QLoRA và GPU CUDA)
python scripts/run_demo.py
```

Để chạy Demo live trên GPU Kaggle kèm link công khai (`ngrok` khi có `NGROK_AUTHTOKEN`, hoặc Cloudflare `trycloudflare`), dùng `notebooks/06_demo_chainlit.ipynb` (hỗ trợ chuyển trực tiếp 3 chế độ `generative`, `zero_shot`, `extractive`).

## Tái tạo kết quả

| Bảng kết quả | Script / notebook | Ghi chép |
|---|---|---|
| Thử LLM 4-bit trên Kaggle T4 | `notebooks/01_kaggle_llm_smoke_test.ipynb` | [docs/ket_qua_kaggle_llm.md](docs/ket_qua_kaggle_llm.md), lần chạy 1 |
| Qwen3-4B zero-shot trên val nội bộ | `notebooks/02_zero_shot_val.ipynb` (`MODE = "zero_shot"`) | lần chạy 2 |
| Huấn luyện QLoRA | `notebooks/03_train_qlora.ipynb`, `scripts/train_qlora.py` | lần chạy 3–5 |
| QLoRA so với zero-shot | `notebooks/02_zero_shot_val.ipynb` (`MODE = "qlora"`) | lần chạy 6 |
| Ablation tỉ lệ mẫu từ chối (20% so với 30%) | notebook 03 với `qlora_data.refusal_natural_ratio=0.15`, `qlora_data.refusal_drop_gold_ratio=0.05`, rồi notebook 02 | lần chạy 7 |
| Truy hồi đa miền và ablation | `scripts/eval_retrieval.py`, `notebooks/05_us1_retrieval_dpr_eval.ipynb` | [docs/ket_qua_retrieval_us1.md](docs/ket_qua_retrieval_us1.md) |
| Extractive QA (PhoBERT, XLM-R) và ablation reader | `scripts/train_qa.py`, `scripts/eval_qa.py` | `outputs/eval_qa/summary.json` |
| So sánh ba hệ thống RAG, kiểm định ảo giác | `notebooks/04_eval_rag.ipynb` (`RUN = "main"`), `scripts/eval_rag.py` | `outputs/eval_rag/summary_table.csv` |
| Khảo sát số đoạn k | `notebooks/04_eval_rag.ipynb` (`RUN = "ksweep"`) | `outputs/eval_rag_ksweep/summary_table.csv` |
| Chấm tay 100 mẫu | `scripts/summarize_audit.py` | `outputs/audit_summary/` |
| Mọi bảng của báo cáo cuối | `scripts/reproduce_all.py --collect-only` | `outputs/final_tables/` (`.csv`, `.md`, `.tex`) |
| Chatbot Demo live (GPU + Cloudflare) | `notebooks/06_demo_chainlit.ipynb`, `scripts/run_demo.py` | Giao diện Chainlit kèm nguồn trích dẫn `[n]` |

## Khai báo sử dụng công cụ AI

Nhóm dùng trợ lý AI lập trình để hỗ trợ viết mã, viết kiểm thử, rà soát và soạn tài liệu; mọi thay đổi được thành viên phụ trách rà soát và chạy kiểm thử trước khi commit. Phân định phần tự cài đặt và phần dùng thư viện, nguồn mô hình và dữ liệu: [docs/attribution.md](docs/attribution.md).
