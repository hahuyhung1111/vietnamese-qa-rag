# Vietnamese QA & RAG

> Vietnamese question answering over a multi-domain corpus: a fine-tuned extractive reader (PhoBERT / XLM-R) and a Retrieval-Augmented Generation system with BM25, dense and hybrid retrieval plus an open-source LLM (QLoRA-tuned), evaluated for retrieval quality, answer accuracy and hallucination.

Bài tập lớn môn Học sâu, **Đề tài 10: Hỏi đáp tiếng Việt, extractive QA và RAG**.

## Thành viên

| Thành viên | MSSV | Phụ trách chính |
|---|---|---|
| _Họ tên 1_ | _MSSV_ | Extractive QA (reader) |
| _Họ tên 2_ | _MSSV_ | Kho tài liệu và retriever |
| _Họ tên 3_ | _MSSV_ | LLM, LoRA, đánh giá ảo giác, demo |

Chi tiết phân công: [docs/phan_cong.md](docs/phan_cong.md)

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
| Pháp luật | Văn bản quy phạm pháp luật (Zalo AI 2021 Legal Text Retrieval) | Truy hồi theo miền chuyên ngành |
| Giáo dục | Quy chế đào tạo ĐHQGHN / UET | Bộ test tự soạn, demo chatbot |

## Tái tạo kết quả

_Sẽ cập nhật theo tiến độ._

## Khai báo sử dụng công cụ AI

_Ghi lại việc dùng công cụ AI vào việc gì, theo yêu cầu của môn học._
