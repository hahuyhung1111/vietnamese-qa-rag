# Ghi nguồn, Phân định Tự cài đặt và Tài nguyên Mở

Tài liệu này đáp ứng **Nguyên tắc IV (Nguyên bản và ghi nguồn)** của Hiến pháp dự án (`.specify/memory/constitution.md`) và yêu cầu báo cáo của Đề tài 10.

## 1. Phân định Phần tự cài đặt vs Thư viện / Mã có sẵn

| Thành phần | Phân hệ / Tệp | Nhóm tự cài đặt từ đầu | Thư viện / Mã nền tảng sử dụng |
|---|---|---|---|
| **Truy hồi thưa BM25** | `src/retrieval/bm25.py` | Chỉ mục ngược (`inverted index`), thống kê độ dài tài liệu, Robertson-Zaragoza IDF, công thức tính điểm Okapi BM25 ($k_1, b$), lưu/nạp chỉ mục | `py_vncorenlp`, `underthesea` (tách từ tiếng Việt) |
| **Hợp nhất thứ hạng Hybrid RRF** | `src/retrieval/hybrid.py` | Thuật toán Reciprocal Rank Fusion có trọng số ($k_{\text{rrf}}, w_{\text{bm25}}, w_{\text{dense}}$) và chuẩn hóa danh sách ứng viên | — |
| **Truy hồi ngữ nghĩa dày & DPR** | `src/retrieval/dense.py`, `src/retrieval/dpr_trainer.py` | Vòng lặp huấn luyện PyTorch Bi-encoder DPR, InfoNCE Contrastive Loss với in-batch negatives và BM25 hard negatives | `torch`, `transformers` (encoder nền), `faiss-cpu` (`IndexFlatIP`), `sentence-transformers` (chỉ chạy zero-shot / rerank theo config) |
| **Căn chỉnh vị trí đáp án & Tách từ** | `src/qa/span_alignment.py` | Thuật toán ánh xạ offset hai chiều `raw_char <-> segmented_char <-> BPE subword` cho `PhoBERT` | `py_vncorenlp`, `underthesea`, `PhobertTokenizer` |
| **Cửa sổ trượt & Hậu xử lý SQuAD 2.0** | `src/qa/sliding_window.py`, `src/qa/postprocess.py` | Chia cửa sổ trượt (`max_len`, `stride`), mặt nạ vùng ngữ cảnh, gán nhãn `(0, 0)`, tổ hợp `start/end logits`, tính $\Delta$ và dò ngưỡng $\tau_{\text{null}}$ | `torch`, `transformers` (mô hình nền `PhoBERT` / `XLM-R`) |
| **Dữ liệu & Hậu xử lý Sinh RAG** | `src/generation/qlora_dataset.py`, `src/generation/citation_parser.py` | Pipeline kiến tạo dữ liệu QLoRA có ngữ cảnh truy hồi & 30% mẫu từ chối, cắt nhiễu giữ `max_seq_len=1536`, parser lọc `[n]` hợp lệ & nhận diện từ chối theo cụm ngữ nghĩa | `transformers`, `peft`, `bitsandbytes`, `accelerate` |
| **Huấn luyện QLoRA & Sinh câu trả lời** | `src/generation/qlora_trainer.py`, `src/generation/generator.py`, `src/generation/prompts.py` | Mặt nạ nhãn chỉ tính loss trên token câu trả lời (`mask_prompt_labels`, `tokenize_record`), data collator đệm batch, tính số bước tích lũy gradient theo số GPU; dựng prompt RAG đánh số `[n]` từ YAML | `transformers.Trainer` (vòng lặp huấn luyện), `peft` (LoRA), `bitsandbytes` (NF4 4-bit, `paged_adamw_8bit`), `accelerate` |
| **Các hàm đo lường đánh giá** | `src/evaluation/{retrieval,qa,hallucination}_metrics.py` | `Recall@k`, `MRR@10`, `normalize_vietnamese_answer`, `EM`, `F1`, `Answer Containment`, `Citation Precision/Recall`, `detect_semantic_abstention`, lấy mẫu kiểm định 100 câu ghép cặp | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (chấm NLI Faithfulness) |
| **Khung chạy & Giao diện** | `src/runtime.py`, `src/demo/app.py`, `src/demo/chainlit_app.py`, `scripts/run_demo.py` | Nạp YAML, cố định seed, kiểm định schema hợp đồng; giao diện chat Chainlit, link công khai qua Cloudflare khi chạy trên Kaggle | `pyyaml`, `wandb`, `chainlit`, `pycloudflared`, `pytest` |

### Quy ước ghi chú tham khảo trong mã nguồn

Mọi đoạn code tham khảo ý tưởng hoặc đoạn cài đặt từ mã nguồn mở phải có comment ngay tại chỗ theo định dạng:

```python
# Tham khảo: <URL>, <đã thay đổi gì>
```

---

## 2. Danh mục Mô hình Pretrained

| Tên / ID mô hình | Vai trò trong dự án | Nguồn / Trích dẫn | License |
|---|---|---|---|
| `vinai/phobert-base-v2` | Backbone Extractive QA chính (`US2`) & khởi tạo Bi-encoder DPR (`US1`) | Nguyen & Nguyen (2020), *PhoBERT: Pre-trained language models for Vietnamese*, EMNLP Findings (`https://huggingface.co/vinai/phobert-base-v2`) | MIT |
| `FacebookAI/xlm-roberta-base` | Backbone baseline Extractive QA không tách từ (`US2`) | Conneau et al. (2020), *Unsupervised Cross-lingual Representation Learning at Scale*, ACL (`https://huggingface.co/FacebookAI/xlm-roberta-base`) | MIT |
| `BAAI/bge-m3` | Dense Retrieval zero-shot đa ngôn ngữ (`US1`) | Chen et al. (2024), *BGE M3-Embedding* (`https://huggingface.co/BAAI/bge-m3`) | MIT |
| `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker cho bước mở rộng (`US1`) | BAAI (`https://huggingface.co/BAAI/bge-reranker-v2-m3`) | Apache-2.0 |
| `Qwen/Qwen3-4B` | LLM chính cho RAG zero-shot & QLoRA 4-bit (`US3`, tắt thinking) | Qwen Team (`https://huggingface.co/Qwen/Qwen3-4B`) | Apache-2.0 |
| `Qwen/Qwen2.5-7B-Instruct` | LLM đối chiếu bổ sung trên 1 GPU T4 (`US3`) | Qwen Team (`https://huggingface.co/Qwen/Qwen2.5-7B-Instruct`) | Apache-2.0 |
| `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Mô hình NLI đa ngôn ngữ chấm Faithfulness tự động (`US3`) | Laurer et al. (`https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`) | MIT |

---

## 3. Danh mục Bộ dữ liệu

| Bộ dữ liệu | Vai trò | Nguồn tải | License |
|---|---|---|---|
| `UIT-ViQuAD 2.0` (`taidng/UIT-ViQuAD2.0`) | Huấn luyện & đánh giá Extractive QA, miền Bách khoa cho Retrieval & RAG | `https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0` (Nguyen et al., 2020 / 2022) | Kiểm tra theo trang phát hành trên HuggingFace / UIT-NLP (chỉ phục vụ nghiên cứu học thuật) |
| `Wikipedia tiếng Việt` (`wikimedia/wikipedia`, `20231101.vi`) | Kho văn bản nhiễu mở rộng cho miền Bách khoa | `https://huggingface.co/datasets/wikimedia/wikipedia` | CC BY-SA |
| `Zalo AI Legal Text Retrieval` (`GreenNode/zalo-ai-legal-text-retrieval-vn`) | Kho 61.425 điều luật & truy vấn đánh giá miền Pháp luật | `https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn` | MIT |
| `Quy chế đào tạo ĐHQGHN` (`QĐ 3626/QĐ-ĐHQGHN`, 2022) | Kho mở rộng miền Giáo dục cho Chatbot Demo | Trang văn bản USSH ĐHQGHN (`https://ussh.vnu.edu.vn/eng/van-ban/detail/Quy-che-dao-tao-dai-hoc-tai-Dai-hoc-Quoc-gia-Ha-Noi-Ap-dung-tu-khoa-QH-2022-X-19452/`) | Văn bản quy định nội bộ ĐHQGHN (sử dụng phục vụ demo học tập) |

---

## 4. Thư viện phần mềm chính

Danh sách phiên bản cố định được ghim trong [`requirements.txt`](../requirements.txt): `torch`, `transformers`, `datasets`, `accelerate`, `peft`, `bitsandbytes`, `sentence-transformers`, `sentencepiece`, `protobuf`, `faiss-cpu`, `underthesea`, `py_vncorenlp`, `pymupdf`, `beautifulsoup4`, `pytest`, `wandb`, `numpy`, `pandas`, `scikit-learn`, `tqdm`, `pyyaml`, `chainlit`, `opentelemetry-api`, `opentelemetry-sdk`, `pycloudflared`.

License của các thư viện chính (theo metadata trên PyPI):

| Thư viện | Vai trò | License |
|---|---|---|
| `torch` | Tensor, huấn luyện | BSD-3-Clause (kèm license của các thành phần đi kèm) |
| `transformers`, `datasets`, `accelerate`, `peft` | Mô hình pretrained, tải dữ liệu, `Trainer`, LoRA | Apache-2.0 |
| `bitsandbytes` | Lượng tử hóa 4-bit NF4, optimizer 8-bit | MIT |
| `sentence-transformers` | Dense retrieval zero-shot, reranker | Apache-2.0 |
| `faiss-cpu` | Chỉ mục vector `IndexFlatIP` | MIT |
| `underthesea`, `py_vncorenlp` | Tách từ tiếng Việt | Apache-2.0, MIT |
| `pymupdf` | Đọc PDF quy chế đào tạo | AGPL-3.0 (hoặc license thương mại) |
| `wandb` | Theo dõi thí nghiệm | MIT |
| `chainlit` | Giao diện Chatbot Demo | Apache-2.0 |
| `pycloudflared` | Link công khai tạm thời khi chạy demo trên Kaggle | MIT |

---

## 5. Phương pháp tham khảo

Các phương pháp nhóm cài đặt hoặc sử dụng, theo bài báo gốc (BibTeX trong `reports/proposal/references.bib`):

| Phương pháp | Dùng ở | Bài báo |
|---|---|---|
| Retrieval-Augmented Generation | Toàn hệ thống RAG | Lewis et al. (2020), NeurIPS (`lewis2020rag`) |
| Okapi BM25 | `src/retrieval/` | Robertson & Zaragoza (2009) (`robertson2009bm25`) |
| Dense Passage Retrieval, InfoNCE với in-batch negatives | `src/retrieval/` | Karpukhin et al. (2020), EMNLP (`karpukhin2020dpr`) |
| Reciprocal Rank Fusion | `src/retrieval/` | Cormack et al. (2009), SIGIR (`cormack2009rrf`) |
| Đọc hiểu có câu không trả lời được, ngưỡng no-answer | `src/qa/` | Rajpurkar et al. (2018), ACL (`rajpurkar2018squad2`) |
| LoRA | `src/generation/qlora_trainer.py` | Hu et al. (2022), ICLR (`hu2022lora`) |
| QLoRA: NF4, double quantization, paged optimizer | `src/generation/qlora_trainer.py` | Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS (`https://arxiv.org/abs/2305.14314`) |
