# Chỗ còn trống trong báo cáo cuối (`main.tex`)

Trong `main.tex`, `\cho{...}` in chữ đỏ `[CHỜ: ...]` và `\so` in `??` đỏ. Trước khi nộp phải còn 0 chỗ:
tìm `\cho{` và `\so` trong `main.tex`. Biên dịch trên Overleaf bằng XeLaTeX, kiểm tra không quá 8 trang nội dung.

## Nguyễn Bảo Duy (TV2)

| Mục | Cần điền | Nguồn số liệu |
|---|---|---|
| Abstract | Một câu kết quả truy hồi (Recall@10, MRR@10 của hybrid so với BM25) | `scripts/eval_retrieval.py` (T080) |
| Giới thiệu, đóng góp (2) | Kết luận chính về truy hồi | như trên |
| Công trình liên quan | Reranker nếu trích dẫn (Nogueira & Cho 2019 có trong danh sách đọc) | |
| 3.1 Kho tài liệu và truy hồi | Công thức BM25 ($k_1$, $b$), InfoNCE của DPR, hard negative, RRF (hằng số), mô hình reranker, siêu tham số DPR | code `src/retrieval/`, `configs/retrieval.yaml` |
| 3.2 Reader, đoạn "Tách từ và cửa sổ trượt" | Thuật toán căn vị trí, tỉ lệ căn thành công, cách chia ViQuAD | T031–T033 |
| 4.2 Thiết lập | Siêu tham số, thời gian, VRAM của DPR | log W&B |
| Bảng truy hồi | 30 ô `??` (2 miền × 5 phương pháp × 3 chỉ số), số câu mỗi miền | T080 |
| 4.3 | Nhận xét bảng truy hồi | |

## Hà Huy Hưng (TV3)

| Mục | Cần điền | Nguồn số liệu |
|---|---|---|
| Abstract, Giới thiệu (3) | Kết quả Extractive QA | `scripts/eval_qa.py` sau T037/T038 |
| 4.2 Thiết lập | Siêu tham số reader PhoBERT/XLM-R, thời gian, VRAM | `configs/qa_*.yaml`, log W&B |
| Bảng Extractive QA | 12 ô `??` và nhận xét | `outputs/eval_qa/summary.json` |
| Bảng RAG, dòng Extractive RAG | 11 ô `??` | notebook 04, `SYSTEMS = ["extractive"]`, `REUSE_FROM` lần chạy `main` |
| 5.2 Phân tích lỗi luật | Đọc 20–30 câu luật QLoRA từ chối dù có đoạn đúng, phân loại nguyên nhân, 1–2 ví dụ | `outputs/eval_rag/predictions_qlora_k5.jsonl` |
| 5.3 Số đoạn $k$ | Bảng hoặc hình khảo sát $k$ | notebook 04, `RUN = "ksweep"` |
| 5.4 Chấm tay | Tỉ lệ 5 nhãn, Cohen's kappa, khớp với NLI | `python scripts/summarize_audit.py summarize` |
| 5.5 Ablation reader | Tách từ, cửa sổ 192:48, đường cong τ, Extractive RAG so với đoạn đúng | `eval_qa.py --windows 192:48 --sweep-threshold --rag` |
| 5.6 Ví dụ đầu ra | 3 ví dụ | predictions và tệp chấm tay |
| Limitations | Bổ sung theo kết quả chấm tay và Extractive QA | |

## Cả nhóm

- Kết luận: thêm một câu về truy hồi và Extractive QA.
- Đóng góp thành viên: nội dung và tỉ lệ đóng góp của từng người, gồm cả Trần Trung Hiếu.
- Đối chiếu lại các mục bổ sung trong `references.bib` (QLoRA, survey ảo giác, RAGAs, Lost in the Middle, Qwen3,
  DeBERTaV3, VnCoreNLP, McNemar, Cohen) với trang hội nghị trước khi nộp.
- Đặt tên PDF theo mẫu `Nhom08_DeTai10.pdf`.
