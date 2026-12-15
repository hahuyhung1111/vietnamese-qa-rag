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
| 4.3 | Nhận xét bảng truy hồi (số đã điền, xem `outputs/final_tables/retrieval.md`) | |

## Hà Huy Hưng (TV3)

Đã điền xong. Nếu hai người chấm đổi nhãn khi thống nhất 3 mẫu lệch (`outputs/audit_summary/disagreements.csv`), sửa
nhãn trong `data/annotations/audit_annotator1.csv`, chạy lại `python scripts/summarize_audit.py summarize` và cập nhật
Bảng `tab:audit`.

## Cả nhóm

- Kết luận: thêm một câu về truy hồi (TV2).
- Đóng góp thành viên: nội dung và tỉ lệ đóng góp của từng người, gồm cả Trần Trung Hiếu.
- Đối chiếu lại các mục bổ sung trong `references.bib` (QLoRA, survey ảo giác, RAGAs, Lost in the Middle, Qwen3,
  DeBERTaV3, VnCoreNLP, McNemar, Cohen) với trang hội nghị trước khi nộp.
- Đặt tên PDF theo mẫu `Nhom08_DeTai10.pdf`.
