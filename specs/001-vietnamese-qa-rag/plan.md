# Implementation Plan: Hệ thống Hỏi đáp Tiếng Việt Đa miền (Extractive QA & RAG)

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/001-vietnamese-qa-rag/spec.md`

## Summary

Xây dựng hoàn chỉnh hệ thống Hỏi đáp Tiếng Việt đa miền kết hợp **Extractive QA** và **Retrieval-Augmented Generation (RAG)** trên tối thiểu hai miền bắt buộc (Bách khoa từ UIT-ViQuAD 2.0 + Wikipedia nhiễu, Pháp luật từ Zalo AI Legal >61k điều luật) và hỗ trợ mở rộng miền Giáo dục (quy chế đào tạo ĐHQGHN), tổ chức song song theo 3 nhánh độc lập không xung đột Git giữa 3 thành viên:
1. **Phân hệ Kho tài liệu & Truy hồi (`src/retrieval/` + `src/evaluation/retrieval_metrics.py`)**: Chuẩn hóa `corpus.jsonl` và `<domain>_eval.jsonl` chống rò rỉ dữ liệu; triển khai 4 cấp độ truy hồi qua cùng giao diện `Retriever.retrieve(query, k)` gồm BM25 tự cài đặt (so sánh tách âm tiết và tách từ `underthesea`/`py_vncorenlp`), Dense zero-shot `BAAI/bge-m3` + `FAISS`, Bi-encoder DPR khởi tạo từ `vinai/phobert-base-v2` tự huấn luyện bằng InfoNCE contrastive loss (in-batch negatives + BM25 hard negatives), Hybrid RRF tự cài đặt và Cross-encoder Reranker `BAAI/bge-reranker-v2-m3`; đánh giá bằng `Recall@1/5/10/20` và `MRR@10` tự cài đặt tách biệt theo miền.
2. **Phân hệ Extractive QA & Reader Baseline (`src/qa/` + `src/evaluation/qa_metrics.py`)**: Chia tách UIT-ViQuAD 2.0 không rò rỉ bài viết (`validation` gốc làm Test cuối, 10% `train` theo `title` làm Val nội bộ); đối chiếu `FacebookAI/xlm-roberta-base` (không tách từ) và `vinai/phobert-base-v2` (tách từ + tự cài thuật toán căn chỉnh offset span), tự cài cửa sổ trượt (`max_len`/`stride`) và hậu xử lý start/end logits kèm ngưỡng `no-answer` kiểu SQuAD 2.0; tự cài `EM`/`F1` và cung cấp `answer(question, contexts)` làm Extractive RAG baseline.
3. **Phân hệ Sinh RAG, Kiểm định Ảo giác & Chatbot Demo (`src/generation/` + `src/demo/` + `src/evaluation/hallucination_metrics.py`)**: Sử dụng `Qwen/Qwen3-4B` (`enable_thinking=False`, lượng tử hóa 4-bit NF4 `bitsandbytes`, hỗ trợ đối chiếu `Qwen/Qwen2.5-7B-Instruct`), kiến tạo dữ liệu QLoRA từ tập huấn luyện sạch và tinh chỉnh `PEFT` (gradient checkpointing, chuỗi 1k–2k token) trong giới hạn 1 GPU Tesla T4 15 GB; hậu xử lý lọc `cited_ids` hợp lệ và nhận diện từ chối theo cụm ngữ nghĩa; đánh giá `EM`/`F1`, `Citation Precision/Recall`, ảo giác (`NLI`/`LLM-as-judge` + xuất 100 mẫu chấm tay) và phục vụ qua web UI `Gradio`.

## Technical Context

**Language/Version**: Python 3.11+

**Primary Dependencies**: `torch>=2.2`, `transformers>=4.44`, `datasets>=2.20`, `accelerate>=0.33`, `peft>=0.12`, `bitsandbytes>=0.43`, `sentence-transformers>=3.0`, `faiss-cpu>=1.8`, `underthesea>=6.8`, `py_vncorenlp>=0.1.4`, `pymupdf>=1.24`, `beautifulsoup4>=4.12`, `wandb>=0.17`, `gradio>=4.40`, `numpy`, `pandas`, `scikit-learn`, `pyyaml`, `pytest`

**Storage**: Tệp JSONL chuẩn hóa trong `data/processed/` (`corpus.jsonl`, `*_val.jsonl`, `*_test.jsonl`, `qlora_train.jsonl`), chỉ mục `FAISS` (`*.faiss`) trong `indexes/`, checkpoint/LoRA adapter trong `checkpoints/`, bảng kết quả & mẫu chấm tay trong `outputs/` (toàn bộ loại trừ khỏi Git qua `.gitignore`; dữ liệu giả lập kiểm thử lưu tại `tests/fixtures/`).

**Testing**: `pytest` (kiểm thử hợp đồng `tests/contract/` và kiểm thử đơn vị `tests/unit/` sử dụng bộ dữ liệu giả lập `tests/fixtures/` và `tests/mocks.py`, không cần tải mô hình lớn khi chạy CI cục bộ).

**Target Platform**: Linux (Kaggle 1x Tesla T4 15 GB VRAM cho huấn luyện/đánh giá) và Windows 11 (phát triển, kiểm thử đơn vị và chạy Demo cục bộ).

**Project Type**: Modular ML Pipeline & Interactive Gradio Web Demo (tổ chức chặt chẽ dưới 5 phân hệ `src/{retrieval,qa,generation,evaluation,demo}` cùng helper phẳng `src/runtime.py`).

**Performance Goals**: Phản hồi Chatbot Demo trung bình dưới 15 giây/câu hỏi với `Qwen3-4B` 4-bit NF4 (`enable_thinking=False`, dựa trên đo đạc smoke test đạt ~10.6 token/s @1k token trên T4); `Hybrid RRF` / `Reranker` cải thiện `Recall@10` và `MRR@10` so với `BM25` đơn lẻ trên cả hai miền `wiki` và `law`; `QLoRA` giảm tỷ lệ trả lời bừa trên câu `is_impossible=True` so với zero-shot.

**Constraints**: Toàn bộ huấn luyện và suy luận PHẢI chạy vừa 1 GPU đơn lẻ 15–16 GB VRAM; tự cài đặt 100% 7 thành phần cốt lõi học thuật (BM25, Hybrid RRF, vòng lặp Bi-encoder InfoNCE, căn chỉnh offset span sau tách từ, sliding window + hậu xử lý SQuAD 2.0 `no-answer`, tạo dữ liệu QLoRA, và các hàm `Recall@k`, `MRR`, `EM`, `F1`); mọi cấu hình qua `configs/*.yaml` với random seed cố định và log W&B; tách riêng 3 tệp đánh giá dưới `src/evaluation/` để chống xung đột Git.

**Scale/Scope**: ~61.425 điều luật Zalo Legal + UIT-ViQuAD 2.0 (28.454 train / 3.814 test cuối) + bài viết nhiễu Wikipedia tiếng Việt (`20231101.vi`) + Quy chế đào tạo ĐHQGHN (QĐ 3626, 51 điều); xuất bảng kiểm định 100 mẫu chấm thủ công; phục vụ Demo 1–5 phiên đồng thời.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

### Pre-Phase 0 Gate Evaluation

- **Cổng 1 — Quyền sở hữu thuật toán (NON-NEGOTIABLE)**: **PASS**. Không dùng `rank_bm25`, `evaluate` hay wrapper đóng gói sẵn cho bất kỳ thành phần nào trong 7 hạng mục tự cài đặt (BM25, RRF, vòng lặp Bi-encoder InfoNCE, căn chỉnh offset PhoBERT, sliding window + hậu xử lý SQuAD 2.0, pipeline dữ liệu QLoRA, các hàm `EM`/`F1`/`Recall@k`/`MRR`).
- **Cổng 2 — Toàn vẹn dữ liệu & Chống rò rỉ (NON-NEGOTIABLE)**: **PASS**. `wiki_test` dùng 100% `validation` gốc UIT-ViQuAD 2.0; `wiki_val` tách 10% từ `train` theo `title`; `Zalo Legal` khử trùng lặp `queries` và loại bỏ toàn bộ câu hỏi giao train/test trước khi tách `law_val`; dữ liệu và trọng số nằm ngoài Git (`.gitignore`).
- **Cổng 3 — Kiến trúc 5 phân hệ & Hợp đồng cố định**: **PASS**. Giữ đúng 5 gói thư mục `src/{retrieval,qa,generation,evaluation,demo}` (chỉ bổ sung tệp phẳng `src/runtime.py` cho nạp YAML/seed/W&B mà không tạo phân hệ thứ 6); khóa chuẩn `corpus.jsonl`, `<domain>_eval.jsonl`, `Retriever.retrieve` và `answer(question, contexts)`.
- **Cổng 4 — Trung thực với ngữ cảnh & Chống ảo giác**: **PASS**. Thiết kế hậu xử lý lọc `cited_ids` hợp lệ ở cả Reader (`src/qa/`) và Generator (`src/generation/`), buộc `cited_ids == []` khi từ chối, nhận diện từ chối theo cụm ngữ nghĩa tiếng Việt và kiểm định qua NLI/chấm tay 100 mẫu.
- **Cổng 5 — Tái lập & Ngân sách 1 GPU 15–16 GB VRAM**: **PASS**. Mọi kịch bản đọc `configs/*.yaml`, cố định seed qua `src/runtime.py`, log `wandb` project `vietnamese-qa-rag`; sử dụng `4-bit NF4`, `PEFT` QLoRA, `gradient_checkpointing`, `fp16` và độ dài chuỗi `1024–2048` đã kiểm chứng thực tế trên T4.
- **Cổng 6 — Minh bạch mã nguồn & Tối giản (YAGNI)**: **PASS**. Mỗi thuật toán tự cài đặt đặt trong mô-đun đơn chức năng rõ ràng với type hints và docstring công thức/tensor shapes; không dùng abstraction đa tầng dư thừa; tách tệp hoàn toàn theo 3 thành viên.

### Post-Phase 1 Design Re-check

- **Cổng 1–6 sau thiết kế [data-model.md](./data-model.md) và `contracts/`**: **PASS**. Toàn bộ 6 thực thể dữ liệu, hợp đồng tệp JSONL, giao diện `Retriever.retrieve` / `answer`, phân tách 3 tệp metrics (`retrieval_metrics.py`, `qa_metrics.py`, `hallucination_metrics.py`) và quy trình giả lập `tests/mocks.py` khớp 100% với Hiến pháp v1.0.0 và không phát sinh ngoại lệ nào cần ghi nhận ở *Complexity Tracking*.

## Project Structure

### Documentation (this feature)

```text
specs/001-vietnamese-qa-rag/
├── plan.md                         # Kế hoạch kiến trúc kỹ thuật (tài liệu này)
├── research.md                     # Quyết định kỹ thuật Phase 0
├── data-model.md                   # Đặc tả 6 thực thể dữ liệu và ràng buộc
├── quickstart.md                   # Hướng dẫn kiểm thử độc lập và chạy đầu-cuối
├── contracts/
│   ├── data-schemas.md             # Hợp đồng JSONL & kiểm định chống rò rỉ
│   ├── python-interfaces.md        # Chữ ký hàm Retriever, answer(), metrics & mocks
│   └── config-and-cli.md           # Cấu hình YAML, CLI scripts & Gradio UI contract
└── tasks.md                        # Danh sách tác vụ triển khai (/speckit-tasks)
```

### Source Code (repository root)

```text
src/
├── __init__.py
├── runtime.py                      # Dùng chung: load_config, set_seed, init_wandb
├── retrieval/                      # [TV2: Nguyễn Bảo Duy]
│   ├── __init__.py
│   ├── base.py                     # Protocol Retriever & validate_results()
│   ├── tokenizers.py               # Tách âm tiết vs tách từ (py_vncorenlp / underthesea)
│   ├── chunker.py                  # Cắt đoạn văn giữ nguyên tiêu đề/chương/điều
│   ├── corpus_builder.py           # Chuẩn hóa corpus.jsonl, *_eval.jsonl & assert chống rò rỉ
│   ├── bm25.py                     # Tự cài BM25 (inverted index + Robertson-Zaragoza IDF)
│   ├── dense.py                    # BAAI/bge-m3 zero-shot & PhoBERT-DPR + FAISS IndexFlatIP
│   ├── dpr_trainer.py              # Tự cài vòng lặp Bi-encoder InfoNCE + BM25 hard negatives
│   ├── hybrid.py                   # Tự cài Hybrid Reciprocal Rank Fusion (RRF)
│   └── reranker.py                 # Cross-encoder reranker (BAAI/bge-reranker-v2-m3)
├── qa/                             # [TV1: Trần Trung Hiếu]
│   ├── __init__.py
│   ├── span_alignment.py           # Tự cài ánh xạ offset ký tự <-> từ tách <-> BPE PhoBERT
│   ├── sliding_window.py           # Tự cài cửa sổ trượt (max_len, stride) & gán nhãn
│   ├── data_utils.py               # Chia ViQuAD train theo title (90/10), test = val gốc
│   ├── trainer.py                  # Huấn luyện XLM-RoBERTa-base & PhoBERT-base-v2 QA
│   ├── postprocess.py              # Tự cài hậu xử lý start/end logits & ngưỡng SQuAD 2.0
│   └── reader.py                   # Giao diện answer(question, contexts) -> GroundedAnswer
├── generation/                     # [TV3: Hà Huy Hưng]
│   ├── __init__.py
│   ├── prompts.py                  # Prompt tiếng Việt có [1], [2] & chỉ thị từ chối
│   ├── citation_parser.py          # Tự cài trích/lọc cited_ids hợp lệ & nhận diện từ chối ngữ nghĩa
│   ├── qlora_dataset.py            # Tự cài sinh dữ liệu QLoRA (có đáp án + mẫu từ chối)
│   ├── qlora_trainer.py            # Tinh chỉnh QLoRA 4-bit NF4 (Qwen3-4B, gradient checkpointing)
│   └── generator.py                # Suy luận LLM 4-bit & giao diện answer(question, contexts)
├── evaluation/                     # Tách 3 tệp theo thành viên để tránh xung đột Git
│   ├── __init__.py
│   ├── retrieval_metrics.py        # [TV2] Tự cài Recall@k, MRR@10 theo từng miền
│   ├── qa_metrics.py               # [TV1] Tự cài normalize, EM, F1 (HasAns/NoAns/Overall)
│   └── hallucination_metrics.py    # [TV3] Citation P/R, abstention, NLI Faithfulness & xuất 100 mẫu
└── demo/                           # [TV3: Hà Huy Hưng]
    ├── __init__.py
    └── app.py                      # Giao diện web Gradio hiển thị đáp án & nguồn trích dẫn

configs/
├── corpus.yaml                     # Cấu hình chuẩn hóa dữ liệu & chunking (TV2)
├── retrieval.yaml                  # Cấu hình BM25, DPR, bge-m3, RRF, reranker (TV2)
├── qa_xlmr.yaml                    # Cấu hình XLM-RoBERTa-base QA baseline (TV1)
├── qa_phobert.yaml                 # Cấu hình PhoBERT-base-v2 QA chính (TV1)
├── generation_qlora.yaml           # Cấu hình Qwen3-4B QLoRA & đánh giá ảo giác (TV3)
└── demo.yaml                       # Cấu hình Gradio Chatbot Demo (TV3)

scripts/
├── download_data.py                # (Đã có) Tải UIT-ViQuAD 2.0 & Zalo Legal vào data/raw/
├── build_corpus.py                 # [TV2] Tạo corpus.jsonl, splits & kiểm định chống rò rỉ
├── train_dpr.py                    # [TV2] Huấn luyện Bi-encoder DPR
├── eval_retrieval.py               # [TV2] Đánh giá 4 cấp độ truy hồi & ablation chunk/k/RRF
├── train_qa.py                     # [TV1] Huấn luyện XLM-R / PhoBERT QA & dò ngưỡng trên val
├── eval_qa.py                      # [TV1] Đánh giá EM/F1 & Extractive RAG baseline
├── build_qlora_data.py             # [TV3] Sinh tập dữ liệu huấn luyện QLoRA
├── train_qlora.py                  # [TV3] Huấn luyện QLoRA 4-bit trên 1 GPU T4
├── eval_rag.py                     # [TV3] Đánh giá RAG, ảo giác & xuất 100 mẫu chấm tay
├── run_demo.py                     # [TV3] Khởi chạy Gradio Chatbot Demo
└── reproduce_all.py                # [Phase 6] Tái tạo toàn bộ bảng kết quả báo cáo cuối

pyproject.toml                      # Cấu hình pytest dùng chung (Phase 1)

tests/
├── __init__.py
├── mocks.py                        # MockRetriever, MockExtractiveReader, MockGenerativeReader
├── fixtures/
│   ├── mock_corpus.jsonl           # Tập đoạn văn mẫu đa miền (kèm đoạn dài)
│   ├── mock_wiki_eval.jsonl        # Mẫu đánh giá wiki (có đáp án & không đáp án)
│   └── mock_law_eval.jsonl         # Mẫu đánh giá law chuẩn hợp đồng
├── contract/
│   ├── test_retrieval_contract.py  # [TV2] Kiểm định hợp đồng Retriever & dữ liệu JSONL
│   ├── test_qa_contract.py         # [TV1] Kiểm định hợp đồng Reader answer() & EM/F1
│   ├── test_generation_contract.py # [TV3] Kiểm định Generator answer(), lọc [n] & từ chối
│   └── test_e2e_pipeline.py        # [Phase 6] Kiểm thử tích hợp toàn luồng US1 + US2 + US3
└── unit/
    ├── test_retrieval_unit.py      # [TV2] Unit test BM25, RRF, Recall@k/MRR, anti-leakage
    ├── test_qa_unit.py             # [TV1] Unit test span_alignment, sliding_window, SQuAD2 postprocess
    └── test_generation_unit.py     # [TV3] Unit test citation_parser, qlora_dataset, hallucination_metrics
```

**Structure Decision**: Chọn mô hình dự án đơn lẻ (Single Project) tuân thủ nghiêm ngặt ranh giới 5 gói thư mục dưới `src/` theo Nguyên tắc III của Hiến pháp, chỉ dùng một mô-đun phẳng `src/runtime.py` cho nạp YAML/seed/W&B để không sinh phân hệ thứ 6. Các phân hệ đánh giá (`retrieval_metrics.py`, `qa_metrics.py`, `hallucination_metrics.py`), cấu hình (`configs/*.yaml`), kịch bản (`scripts/*.py`) và kiểm thử (`tests/`) được tách hoàn toàn theo 3 thành viên để triệt tiêu xung đột Git khi phát triển song song.

## Complexity Tracking

Không có vi phạm Hiến pháp nào; mọi lựa chọn cấu trúc tuân thủ nguyên tắc tối giản (YAGNI) và hợp đồng cố định đã phê chuẩn.
