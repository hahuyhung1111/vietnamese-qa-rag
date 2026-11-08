# Vietnamese QA & RAG

> Vietnamese question answering over a multi-domain corpus: a fine-tuned extractive reader (PhoBERT / XLM-R) and a Retrieval-Augmented Generation system with BM25, dense and hybrid retrieval plus an open-source LLM (QLoRA-tuned), evaluated for retrieval quality, answer accuracy and hallucination.

Bài tập lớn môn Học sâu, **Đề tài 10: Hỏi đáp tiếng Việt, extractive QA và RAG**.

## Thành viên

| Thành viên | MSSV | Phụ trách chính |
|---|---|---|
| Hà Huy Hưng | _MSSV_ | Extractive QA (reader) |
| Nguyễn Bảo Duy | _MSSV_ | Kho tài liệu và retriever |
| Trần Trung Hiếu | _MSSV_ | LLM, LoRA, đánh giá ảo giác, demo |

Chi tiết phân công: [docs/phan_cong.md](docs/phan_cong.md) · Bài báo cần đọc: [docs/bai_bao_can_doc.md](docs/bai_bao_can_doc.md)

## Cấu trúc thư mục

```
src/
  qa/           # fine-tune PhoBERT/XLM-R cho extractive QA, hậu xử lý span
  retrieval/    # chunking, BM25 (tự cài), dense bi-encoder, hybrid RRF, reranker
  generation/   # prompt, LLM inference, QLoRA fine-tune
  evaluation/   # EM/F1, Recall@k, MRR, đánh giá ảo giác
  demo/         # chatbot Gradio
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

## Dữ liệu

Dữ liệu và trọng số mô hình **không** được đưa vào repo. Hướng dẫn tải sẽ được bổ sung trong `scripts/`.

| Miền | Nguồn | Vai trò |
|---|---|---|
| Bách khoa | UIT-ViQuAD 2.0 cùng các bài Wikipedia tiếng Việt làm nhiễu | QA, nhãn truy hồi tự động, câu hỏi không có đáp án |
| Pháp luật | Văn bản quy phạm pháp luật (Zalo AI Legal Text Retrieval) | Truy hồi theo miền chuyên ngành |
| Giáo dục | Quy chế đào tạo ĐHQGHN, Bộ GD&ĐT | Bộ test tự soạn, demo chatbot |

**Link tải** (các bản trên HuggingFace đều là bản sao lại, không phải bản phát hành chính thức; cần kiểm tra license và số lượng khi tải):

| Dữ liệu | Link | Ghi chú |
|---|---|---|
| UIT-ViQuAD 2.0 | [taidng/UIT-ViQuAD2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) | `load_dataset("taidng/UIT-ViQuAD2.0")`. Train khoảng 28,5k, validation 3,8k, test 7,3k; có cột `is_impossible` và `plausible_answers`. Cần kiểm tra tập test có đáp án không |
| Wikipedia tiếng Việt | [wikimedia/wikipedia, `20231101.vi`](https://huggingface.co/datasets/wikimedia/wikipedia) | `load_dataset("wikimedia/wikipedia", "20231101.vi")`. Khoảng 1,29 triệu bài (~730 MB parquet); chỉ lấy một phần làm nhiễu. License CC BY-SA |
| Zalo Legal (bản MTEB) | [GreenNode/zalo-ai-legal-text-retrieval-vn](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) | Khoảng 61,4k điều luật, 818 câu hỏi kèm nhãn (qrels), license MIT |
| Zalo Legal (nhiều câu hỏi hơn) | [another-symato/VMTEB-Zalo-legel-retrieval](https://huggingface.co/datasets/another-symato/VMTEB-Zalo-legel-retrieval) | Cùng kho 61,4k điều luật, khoảng 3,2k câu hỏi; không ghi license và README trống |
| Quy chế đào tạo ĐHQGHN (QĐ 3626/QĐ-ĐHQGHN, 2022) | [Trang văn bản trên USSH](https://ussh.vnu.edu.vn/eng/van-ban/detail/Quy-che-dao-tao-dai-hoc-tai-Dai-hoc-Quoc-gia-Ha-Noi-Ap-dung-tu-khoa-QH-2022-X-19452/) | 9 chương, 51 điều, áp dụng từ khóa QH-2022. Tải PDF từ trang này hoặc hỏi Phòng Đào tạo UET |
| Thông tư 08/2021/TT-BGDĐT (Quy chế đào tạo đại học) | [PDF trên vbpl.vn](https://vbpl.vn/FileData/TW/Lists/vbpq/Attachments/147704/VanBanGoc_08-2021-TT-BGDĐT%20full.pdf) | Quy chế cấp Bộ, mở rộng miền giáo dục |

## Tái tạo kết quả

_Sẽ cập nhật theo tiến độ._

## Khai báo sử dụng công cụ AI

_Ghi lại việc dùng công cụ AI vào việc gì, theo yêu cầu của môn học._
