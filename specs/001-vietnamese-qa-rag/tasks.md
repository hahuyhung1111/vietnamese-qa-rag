# Tasks: Hệ thống Hỏi đáp Tiếng Việt Đa miền (Extractive QA & RAG)

**Input**: Design documents from `/specs/001-vietnamese-qa-rag/`
**Prerequisites**: [plan.md](./plan.md) (required), [spec.md](./spec.md) (required), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/](./contracts/), [quickstart.md](./quickstart.md)
**Tests**: Bao gồm kiểm thử hợp đồng (`tests/contract/`) và kiểm thử đơn vị (`tests/unit/`) kèm dữ liệu giả lập nhỏ (`tests/fixtures/`) để từng thành viên kiểm định độc lập phân hệ của mình trước khi ghép nối.
**Organization**: Các tác vụ được phân tách theo 6 pha; trong đó Phase 3 (`[US1]`), Phase 4 (`[US2]`) và Phase 5 (`[US3]`) sở hữu tập tệp hoàn toàn rời nhau để 3 thành viên phát triển song song không phát sinh xung đột Git.

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: Có thể thực thi song song (khác tệp đích, không phụ thuộc vào tác vụ chưa hoàn tất trong cùng chặng)
- **[Story]**: Nhãn User Story (`[US1]`, `[US2]`, `[US3]`) — chỉ gắn cho các tác vụ thuộc Phase 3, Phase 4, Phase 5
- Mọi tác vụ đều chỉ rõ đường dẫn tệp đích chính xác tính từ gốc kho mã nguồn

## Path Conventions & Ownership Matrix (Zero Git Conflict)

| Pha / Nhánh | Người phụ trách | Phạm vi tệp được phép chỉnh sửa |
|---|---|---|
| **Phase 1 & 2 (Setup + Foundational)** | Cả nhóm chốt chung trên `main` | `requirements.txt`, `pyproject.toml`, `.gitignore`, `data/splits/.gitkeep`, `docs/{attribution,ai-usage}.md`, `src/runtime.py`, `src/retrieval/base.py`, `tests/__init__.py`, `tests/mocks.py`, `tests/fixtures/*` |
| **Phase 3 — `[US1]` (P1)** | **Nguyễn Bảo Duy (TV2)** | `configs/{corpus,retrieval}.yaml`, `data/splits/{wiki_*,law_*}.txt`, `src/retrieval/{tokenizers,chunker,corpus_builder,bm25,dense,dpr_trainer,hybrid,reranker,__init__}.py`, `src/evaluation/retrieval_metrics.py`, `scripts/{build_corpus,train_dpr,eval_retrieval}.py`, `tests/{contract/test_retrieval_contract,unit/test_retrieval_unit}.py` |
| **Phase 4 — `[US2]` (P1), phần dữ liệu** | **Nguyễn Bảo Duy (TV2)** | `src/qa/{encoding,span_alignment,sliding_window,data_utils}.py`, `tests/unit/test_qa_data_unit.py` |
| **Phase 4 — `[US2]` (P1), phần mô hình & đánh giá** | **Hà Huy Hưng (TV3)** | `configs/{qa_xlmr,qa_phobert}.yaml`, `src/qa/{postprocess,trainer,reader,__init__}.py`, `src/evaluation/qa_metrics.py`, `scripts/{train_qa,eval_qa}.py`, `tests/{contract/test_qa_contract,unit/test_qa_unit}.py` |
| **Phase 5 — `[US3]` (P2)** | **Hà Huy Hưng (TV3)** | `configs/{generation_qlora,demo}.yaml`, `data/splits/audit_qids.txt`, `data/annotations/`, `src/generation/{prompts,citation_parser,qlora_dataset,qlora_trainer,generator,__init__}.py`, `src/evaluation/hallucination_metrics.py`, `src/demo/app.py`, `scripts/{build_qlora_data,train_qlora,eval_rag,run_demo,summarize_audit}.py`, `tests/{contract/test_generation_contract,unit/test_generation_unit}.py` |
| **Phase 6 (Integration & Polish)** | Cả nhóm ghép nối sau khi merge US1–US3 | `tests/contract/test_e2e_pipeline.py`, `scripts/reproduce_all.py`, `docs/{attribution,ai-usage}.md`, `README.md` |

---

## Phase 1: Setup (Khởi tạo Khung Dự án & Phụ thuộc Dùng chung)

**Purpose**: Chuẩn bị môi trường Python 3.11+, công cụ chạy kiểm thử `pytest` và quy tắc bảo vệ kho Git trước khi viết mã nguồn.

- [x] T001 Cập nhật danh sách thư viện cho Python 3.11+ (bổ sung `pytest>=8.0`, `sentencepiece>=0.2`, `protobuf>=4.25` phục vụ kiểm thử, `XLM-RoBERTa` và `mDeBERTa-v3` NLI) trong `requirements.txt`
- [x] T002 [P] Cấu hình `pytest` (`pythonpath = ["."]`, `testpaths = ["tests"]`) trong `pyproject.toml` và khởi tạo gói kiểm thử tại `tests/__init__.py`
- [x] T003 [P] Rà soát và củng cố quy tắc loại trừ dữ liệu (`data/raw/*`, `data/processed/*`), chỉ mục (`indexes/`), trọng số (`checkpoints/`, `outputs/`) đồng thời cho phép theo dõi `tests/fixtures/*.jsonl` và `data/splits/*.txt` (kèm `data/splits/.gitkeep`) trong `.gitignore`
- [X] T055 [Cả nhóm] Ghim phiên bản chính xác (`==`) cho mọi thư viện trong `requirements.txt`, lấy từ `pip freeze` của môi trường Kaggle T4 đã chạy được pipeline (đã biết `wandb==0.31.0`); ghi chú riêng gói chỉ dùng trên Windows nếu có (Nguyên tắc I, bổ sung sau `/speckit-analyze`)
- [X] T057 [P] [Cả nhóm] Tạo `docs/attribution.md` (gồm bảng mô hình pretrained, dataset, thư viện chính kèm trích dẫn/license và bảng "Nhóm tự cài" vs "Dùng thư viện/mã có sẵn") và khởi tạo nhật ký `docs/ai-usage.md`; mỗi thành viên cập nhật thêm dòng khi đưa vào mô hình/thư viện mới hoặc dùng AI ở phase của mình (Nguyên tắc IV & V, bổ sung sau `/speckit-analyze`)

---

## Phase 2: Foundational (Tiện ích YAML/Seed/W&B, Hợp đồng Giao tiếp & Dữ liệu Mẫu Giả lập)

**Purpose**: Khóa cứng tiện ích cấu hình/seed/W&B, chữ ký giao tiếp liên phân hệ và bộ dữ liệu giả lập nhỏ để cả 3 thành viên test độc lập mà không phải chờ nhau.

**⚠️ CRITICAL**: Toàn bộ Phase 2 PHẢI hoàn tất và merge vào nhánh chung trước khi tách nhánh làm song song Phase 3, Phase 4 và Phase 5.

- [x] T004 Cài đặt tiện ích nạp YAML (`load_config`), cố định đồng bộ hạt giống ngẫu nhiên (`set_seed` cho `random`, `numpy`, `torch`, `torch.cuda`, `transformers`), khởi tạo `wandb` (`init_wandb` hỗ trợ `online`/`offline`/`disabled`) và các hàm kiểm tra schema hợp đồng tuân thủ định nghĩa chuẩn tại `data-model.md` cho `CorpusChunk.id`, `CorpusChunk.title`, `CorpusChunk.text`, `CorpusChunk.domain`, `CorpusChunk.source`, `EvaluationSample.qid`, `EvaluationSample.question`, `EvaluationSample.answers`, `EvaluationSample.positive_ids`, `EvaluationSample.is_impossible`, `EvaluationSample.domain`, `GroundedAnswer.answer`, `GroundedAnswer.cited_ids` trong `src/runtime.py`
- [x] T005 [P] Định nghĩa `Protocol Retriever` với chữ ký cố định `retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]` và hàm `validate_retrieval_candidates` (trả về `[]` khi `query` rỗng, không trùng lặp ID, sắp xếp giảm dần theo điểm hữu hạn) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `RetrievalCandidate.chunk_id`, `RetrievalCandidate.score` trong `src/retrieval/base.py`
- [x] T006 [P] Tạo tệp kho tài liệu mẫu nhỏ đa miền (`wiki`, `law`, `edu`, gồm cả đoạn văn/điều luật dài nhiều khoản và dấu tiếng Việt chuẩn NFC) đúng hợp đồng `CorpusChunk` trong `tests/fixtures/mock_corpus.jsonl`
- [x] T007 [P] Tạo tệp câu hỏi đánh giá mẫu miền Bách khoa (bao phủ cả câu có đáp án `is_impossible=false` và câu không có đáp án `is_impossible=true`) đúng hợp đồng `EvaluationSample` trong `tests/fixtures/mock_wiki_eval.jsonl`
- [x] T008 [P] Tạo tệp câu hỏi đánh giá mẫu miền Pháp luật tham chiếu tới các mã điều luật trong kho mẫu đúng hợp đồng `EvaluationSample` trong `tests/fixtures/mock_law_eval.jsonl`
- [x] T009 Cài đặt các thành phần giả lập chuẩn hợp đồng (`load_mock_corpus`, `MockRetriever`, `MockExtractiveReader`, `MockGenerativeReader`) phục vụ phát triển và kiểm thử độc lập từng User Story trong `tests/mocks.py`
- [X] T056 [Nguyễn Bảo Duy] Bổ sung dòng `Người sở hữu: Nguyễn Bảo Duy` vào docstring đầu `src/runtime.py` và `src/retrieval/base.py` (Nguyên tắc V); ghi mã commit git (`git rev-parse --short HEAD`, trả về `"unknown"` khi không chạy trong thư mục git) vào config của `init_wandb` (Nguyên tắc III). Bổ sung sau `/speckit-analyze`, không chặn Phase 3–5

**Checkpoint**: Khung dự án, tiện ích `src/runtime.py`, giao diện `src/retrieval/base.py` và bộ giả lập `tests/mocks.py` đã sẵn sàng — 3 thành viên bắt đầu triển khai song song Phase 3, Phase 4 và Phase 5 trên các nhánh riêng không đụng tệp.

---

## Phase 3: User Story 1 - Kho tài liệu đa miền & Hệ thống Truy hồi (Priority: P1 — Phụ trách: Nguyễn Bảo Duy) 🎯 MVP

**Owner**: Nguyễn Bảo Duy (TV2)

**Goal**: Chuẩn hóa kho tài liệu `corpus.jsonl` và các tập đánh giá `<domain>_eval.jsonl` chống trùng lặp/rò rỉ trên miền Bách khoa, Pháp luật (>60.000 điều luật) và mở rộng Giáo dục; hoàn thiện 4 cấp độ truy hồi qua giao diện `Retriever.retrieve(query, k)` cùng bộ chỉ số `Recall@1,5,10,20` và `MRR@10` tự cài đặt báo cáo tách biệt theo miền.

**Independent Test**: Chạy `pytest tests/contract/test_retrieval_contract.py tests/unit/test_retrieval_unit.py` trên kho giả lập `tests/fixtures/`, sau đó chạy `scripts/build_corpus.py` và `scripts/eval_retrieval.py` xuất đầy đủ bảng `Recall@1/5/10/20` và `MRR@10` theo từng miền mà không cần bất kỳ mô-đun nào của US2 hay US3.

### Tests cho User Story 1 (Viết trước, đảm bảo FAIL trước khi cài đặt) ⚠️

- [X] T010 [P] [US1] [Nguyễn Bảo Duy] Viết kiểm thử hợp đồng cho cấu trúc `corpus.jsonl`, `<domain>_eval.jsonl` và giao diện `Retriever.retrieve(query, k)` trên cả 4 cấp độ truy hồi (bao gồm trường hợp biên `query` rỗng/ký tự đặc biệt) trong `tests/contract/test_retrieval_contract.py`
- [X] T011 [P] [US1] [Nguyễn Bảo Duy] Viết kiểm thử đơn vị cho chỉ mục ngược & điểm BM25, hợp nhất thứ hạng Hybrid RRF, bảo toàn tiêu đề khi cắt đoạn dài, kiểm định chống rò rỉ dữ liệu và các hàm `Recall@1/5/10/20`, `MRR@10` trong `tests/unit/test_retrieval_unit.py`

### Implementation cho User Story 1

- [X] T012 [P] [US1] [Nguyễn Bảo Duy] Tạo cấu hình chuẩn hóa kho tài liệu đa miền, tham số cắt đoạn (`chunk_size`, `chunk_overlap`), số lượng bài nhiễu Wikipedia và tỷ lệ tách `val` trong `configs/corpus.yaml`
- [X] T013 [P] [US1] [Nguyễn Bảo Duy] Tạo cấu hình siêu tham số cho BM25 (`k1`, `b`, `tokenizer`), Dense zero-shot (`BAAI/bge-m3`), Bi-encoder DPR (`vinai/phobert-base-v2`, `temperature`, `hard_negatives`), Hybrid RRF (`k_rrf`, `w_bm25`, `w_dense`) và Reranker (`BAAI/bge-reranker-v2-m3`) trong `configs/retrieval.yaml`
- [X] T014 [P] [US1] [Nguyễn Bảo Duy] Cài đặt mô-đun chuẩn hóa Unicode NFC và hai chế độ tách đơn vị từ tiếng Việt (`syllable` theo âm tiết và `word` qua `py_vncorenlp` kèm fallback `underthesea`) đầy đủ type hints trong `src/retrieval/tokenizers.py`
- [X] T015 [P] [US1] [Nguyễn Bảo Duy] Tự cài đặt từ đầu các hàm `recall_at_k`, `reciprocal_rank_at_k` và `evaluate_retrieval` báo cáo `Recall@1`, `Recall@5`, `Recall@10`, `Recall@20`, `MRR@10` tách biệt theo từng miền kèm docstring giải thích công thức toán học trong `src/evaluation/retrieval_metrics.py`
- [X] T016 [US1] [Nguyễn Bảo Duy] Cài đặt bộ phân đoạn văn bản dài (`chunker`) cho bài viết Wikipedia, điều luật Zalo Legal và chương/điều Quy chế đào tạo ĐHQGHN đảm bảo đính kèm và giữ nguyên tiêu đề gốc trên mọi đoạn con tuân thủ định nghĩa chuẩn tại `data-model.md` cho `CorpusChunk.title`, `CorpusChunk.text` trong `src/retrieval/chunker.py`
- [X] T017 [US1] [Nguyễn Bảo Duy] Cài đặt pipeline xây dựng `data/processed/corpus.jsonl` và các tập `wiki_{train_qa,val,test}.jsonl`, `law_{train,val,test}.jsonl`, `edu_eval.jsonl` (trộn bài nhiễu Wikipedia không trùng `title`, tách 10% `wiki_val` theo thuật toán tất định `sorted(set(titles))` + `random.Random(seed).shuffle` trên `title` chuẩn hóa NFC, khử trùng lặp `queries` và loại bỏ 100% câu hỏi giao `train`/`test` trên Zalo Legal kèm `assert` chống rò rỉ; là **nơi duy nhất** chia tập, xuất danh sách ID cố định `data/splits/{wiki_val_titles,wiki_test_qids,law_val_qids,law_test_qids}.txt` và commit vào repo theo Nguyên tắc VI) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `CorpusChunk.id`, `CorpusChunk.title`, `CorpusChunk.text`, `CorpusChunk.domain`, `CorpusChunk.source` và `EvaluationSample.qid`, `EvaluationSample.question`, `EvaluationSample.answers`, `EvaluationSample.positive_ids`, `EvaluationSample.is_impossible`, `EvaluationSample.domain` trong `src/retrieval/corpus_builder.py`
- [X] T018 [US1] [Nguyễn Bảo Duy] Tự cài đặt từ đầu lớp `BM25Retriever` (xây dựng inverted index, thống kê độ dài tài liệu, Robertson-Zaragoza IDF, công thức tính điểm BM25 đối chiếu tách âm tiết và tách từ, lưu/nạp chỉ mục) kèm docstring công thức toán học tuân thủ định nghĩa chuẩn tại `data-model.md` cho `RetrievalCandidate.chunk_id`, `RetrievalCandidate.score` trong `src/retrieval/bm25.py`
- [X] T019 [US1] [Nguyễn Bảo Duy] Cài đặt lớp `DenseRetriever` hỗ trợ cả chế độ zero-shot `BAAI/bge-m3` và mô hình hai nhánh DPR `vinai/phobert-base-v2` (chuẩn hóa L2 vector, lập và truy vấn chỉ mục `faiss.IndexFlatIP`) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `RetrievalCandidate.chunk_id`, `RetrievalCandidate.score` trong `src/retrieval/dense.py`
- [X] T020 [US1] [Nguyễn Bảo Duy] Tự cài đặt vòng lặp huấn luyện PyTorch cho Bi-encoder DPR khởi tạo từ `vinai/phobert-base-v2` với hàm mất mát **InfoNCE Contrastive Loss** kết hợp **in-batch negatives** và **BM25 hard negatives** (chạy `fp16` + `gradient_accumulation_steps` vừa 1 GPU T4 15 GB, ghi log `wandb`, kèm docstring công thức loss & chiều tensor) trong `src/retrieval/dpr_trainer.py`
- [X] T021 [P] [US1] [Nguyễn Bảo Duy] Tự cài đặt lớp `HybridRRFRetriever` hợp nhất thứ hạng nghịch đảo có trọng số ($k_{\text{rrf}}, w_{\text{bm25}}, w_{\text{dense}}$) kèm docstring công thức toán học tuân thủ định nghĩa chuẩn tại `data-model.md` cho `RetrievalCandidate.chunk_id`, `RetrievalCandidate.score` trong `src/retrieval/hybrid.py`
- [X] T022 [P] [US1] [Nguyễn Bảo Duy] Cài đặt lớp mở rộng `CrossEncoderReranker` dùng `BAAI/bge-reranker-v2-m3` chấm điểm lại tập ứng viên đầu với `fp16` tuân thủ định nghĩa chuẩn tại `data-model.md` cho `RetrievalCandidate.chunk_id`, `RetrievalCandidate.score` trong `src/retrieval/reranker.py`
- [X] T023 [US1] [Nguyễn Bảo Duy] Xuất giao diện công khai của phân hệ truy hồi trong `src/retrieval/__init__.py` và viết kịch bản CLI chuẩn hóa kho dữ liệu kèm kiểm định chống rò rỉ trong `scripts/build_corpus.py`
- [X] T024 [P] [US1] [Nguyễn Bảo Duy] Viết kịch bản CLI huấn luyện Bi-encoder DPR từ cấu hình YAML và lưu checkpoint vào `checkpoints/dpr/` trong `scripts/train_dpr.py`
- [X] T025 [US1] [Nguyễn Bảo Duy] Viết kịch bản CLI đánh giá so sánh 4 cấp độ truy hồi tách biệt theo từng miền và chạy khảo sát ablation (`chunk_size`, số lượng `k`, trọng số RRF, tách âm tiết vs tách từ) trong `scripts/eval_retrieval.py`

**Checkpoint**: User Story 1 (Kho dữ liệu & Hệ thống Truy hồi) vận hành độc lập hoàn chỉnh, sẵn sàng cung cấp `corpus.jsonl`, `*_eval.jsonl` và `Retriever` cho toàn hệ thống.

---

## Phase 4: User Story 2 - Hỏi đáp trích xuất (Extractive QA) & Reader Baseline (Priority: P1 — Phụ trách: Nguyễn Bảo Duy & Hà Huy Hưng)

**Owner** (chia lại từ Trần Trung Hiếu ngày 2026-12-09):
- **Nguyễn Bảo Duy (TV2), phần dữ liệu:** T027, T031, T032, T033 (căn chỉnh span sau tách từ, cửa sổ trượt, nạp và chia ViQuAD). Phần này dùng lại `src/retrieval/tokenizers.py` và `data/splits/wiki_val_titles.txt` của US1.
- **Hà Huy Hưng (TV3), phần mô hình & đánh giá:** T026, T028, T029, T030, T034, T035, T036, T037, T038, T075 (cấu hình, EM/F1, hậu xử lý, huấn luyện, `ExtractiveReader`, CLI). `ExtractiveReader` cũng là baseline Extractive RAG trong `scripts/eval_rag.py` của US3.

**Điểm giao giữa hai người:** T032 trả về mỗi feature gồm `input_ids`, `attention_mask`, `offset_mapping` (tính theo ký tự của ngữ cảnh gốc chưa tách từ, đặt `None` ở token ngoài vùng ngữ cảnh), `example_id`, `start_positions`, `end_positions`. T034 và T035 chỉ đọc các trường này, nên Hưng viết test bằng feature giả lập cùng lược đồ trước khi T032 xong.

**Goal**: Chia tách dữ liệu UIT-ViQuAD 2.0 chống rò rỉ ngữ cảnh, tự cài đặt căn chỉnh offset span sau tách từ tiếng Việt, cửa sổ trượt có chồng lấp và hậu xử lý chọn span kèm ngưỡng `no-answer` kiểu SQuAD 2.0 cho `FacebookAI/xlm-roberta-base` và `vinai/phobert-base-v2`, tự cài `EM`/`F1` (HasAns/NoAns/Overall) và đóng gói qua `answer(question, contexts)` làm Extractive RAG cơ sở.

**Independent Test**: Chạy `pytest tests/contract/test_qa_contract.py tests/unit/test_qa_data_unit.py tests/unit/test_qa_unit.py` bằng `tests/mocks.py` và `tests/fixtures/mock_wiki_eval.jsonl`, sau đó chạy `scripts/train_qa.py` và `scripts/eval_qa.py` báo cáo đầy đủ `EM`/`F1` tách biệt 3 nhóm mà không phụ thuộc tiến độ của US1 hay US3.

### Tests cho User Story 2 (Viết trước, đảm bảo FAIL trước khi cài đặt) ⚠️

- [X] T026 [P] [US2] [Hà Huy Hưng] Viết kiểm thử hợp đồng cho hàm `answer(question, contexts)` của Extractive Reader trên dữ liệu giả lập (kiểm tra câu có đáp án, câu không có đáp án trả `cited_ids=[]`, `contexts` rỗng và câu hỏi rỗng) trong `tests/contract/test_qa_contract.py`
- [X] T027 [P] [US2] [Nguyễn Bảo Duy] Viết kiểm thử đơn vị cho thuật toán căn chỉnh offset span sau tách từ tiếng Việt, cửa sổ trượt (`max_len`/`stride`, nhãn `(0, 0)` khi đáp án ngoài cửa sổ, đủ 6 trường feature ở điểm giao) và bộ nạp ViQuAD chống rò rỉ (Val nội bộ không trùng bài viết với Train) trong `tests/unit/test_qa_data_unit.py`
- [X] T075 [P] [US2] [Hà Huy Hưng] Viết kiểm thử đơn vị cho hậu xử lý chọn span + ngưỡng `no-answer` SQuAD 2.0 (dùng feature giả lập theo lược đồ của T032) và các hàm `EM`/`F1` tự cài đặt trong `tests/unit/test_qa_unit.py`

### Implementation cho User Story 2

- [X] T028 [P] [US2] [Hà Huy Hưng] Tạo cấu hình huấn luyện và suy luận cho mô hình baseline đa ngôn ngữ `FacebookAI/xlm-roberta-base` (`word_segment: false`, `max_len: 384`, `stride: 128`) trong `configs/qa_xlmr.yaml`
- [X] T029 [P] [US2] [Hà Huy Hưng] Tạo cấu hình huấn luyện và suy luận cho mô hình chính `vinai/phobert-base-v2` (`word_segment: true`, `max_len: 256`, `stride: 64`) trong `configs/qa_phobert.yaml`
- [X] T030 [P] [US2] [Hà Huy Hưng] Tự cài đặt từ đầu hàm chuẩn hóa đáp án tiếng Việt (`normalize_vietnamese_answer`), `compute_exact_match`, `compute_f1` và `evaluate_qa` báo cáo riêng `overall`, `has_ans`, `no_ans` kèm docstring công thức toán học trong `src/evaluation/qa_metrics.py`
- [X] T031 [P] [US2] [Nguyễn Bảo Duy] Tự cài đặt thuật toán căn chỉnh vị trí đáp án hai chiều `raw_char <-> segmented_char <-> PhoBERT BPE subword` sau khi tách từ tiếng Việt (xử lý dấu nối `_`, khoảng trắng quanh dấu câu và ghi nhận mẫu lệch ranh giới) kèm docstring giải thích thuật toán trong `src/qa/span_alignment.py`
- [X] T032 [US2] [Nguyễn Bảo Duy] Tự cài đặt cơ chế cửa sổ trượt có chồng lấp (`max_len`, `stride`) cho đoạn văn dài (tạo mặt nạ vùng ngữ cảnh, gán nhãn `(0, 0)` tại token gốc khi đáp án nằm ngoài cửa sổ hoặc `is_impossible=True`) kèm docstring giải thích mặt nạ & chiều tensor; đầu ra theo đúng 6 trường ở điểm giao để T034/T035 dùng trong `src/qa/sliding_window.py`
- [X] T033 [US2] [Nguyễn Bảo Duy] Cài đặt bộ nạp và chia tách UIT-ViQuAD 2.0 chống rò rỉ (giữ nguyên `validation` gốc làm Test cuối; Val nội bộ **đọc từ** `data/splits/wiki_val_titles.txt` do T017 tạo, không tự chia ghi ra đĩa, kèm `assert` không trùng bài viết; nếu cần làm trước T017 thì dùng thuật toán tất định y hệt `sorted(set(titles))` + `random.Random(seed).shuffle` trong bộ nhớ với cùng `seed=42`) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `EvaluationSample.qid`, `EvaluationSample.question`, `EvaluationSample.answers`, `EvaluationSample.positive_ids`, `EvaluationSample.is_impossible`, `EvaluationSample.domain` trong `src/qa/data_utils.py`
- [X] T034 [US2] [Hà Huy Hưng] Tự cài đặt bộ hậu xử lý tổ hợp `start_logits`/`end_logits` qua các cửa sổ trượt, lọc độ dài span hợp lệ `max_answer_len`, tính độ chênh điểm null $\Delta = s_{\text{null}}^{\min} - s_{\text{best}}$, hàm dò ngưỡng `no_answer_threshold` ($\tau_{\text{null}}$) duy nhất trên tập Val nội bộ và khôi phục chuỗi văn bản gốc kèm docstring công thức trong `src/qa/postprocess.py`
- [X] T035 [US2] [Hà Huy Hưng] Cài đặt vòng lặp huấn luyện và thẩm định mô hình đọc hiểu trích xuất cho cả `FacebookAI/xlm-roberta-base` và `vinai/phobert-base-v2` (`fp16` trên 1 GPU T4 15 GB, cố định seed, log `wandb`, lưu checkpoint tốt nhất) trong `src/qa/trainer.py`
- [X] T036 [US2] [Hà Huy Hưng] Cài đặt lớp `ExtractiveReader` và hàm giao diện `answer(question: str, contexts: list[dict]) -> dict` (chọn đoạn trích có điểm ròng vượt ngưỡng cao nhất trên danh sách `contexts` hoặc từ chối kèm `cited_ids=[]`) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `GroundedAnswer.answer`, `GroundedAnswer.cited_ids` trong `src/qa/reader.py` và xuất giao diện trong `src/qa/__init__.py`
- [X] T037 [P] [US2] [Hà Huy Hưng] Viết kịch bản CLI huấn luyện mô hình đọc hiểu trích xuất và hiệu chỉnh ngưỡng `no-answer` trên tập thẩm định nội bộ trong `scripts/train_qa.py`
- [X] T038 [US2] [Hà Huy Hưng] Viết kịch bản CLI đánh giá `EM`/`F1` (HasAns, NoAns, Overall), khảo sát ablation (tách từ, `max_len`/`stride`, ngưỡng từ chối) và chạy Extractive RAG cơ sở (hỗ trợ cả `Retriever` thật lẫn `MockRetriever`) trong `scripts/eval_qa.py`; thêm `ExtractiveReader.from_pretrained` dựng `span_predictor` từ checkpoint (tokenizer + `sliding_window.py` + `postprocess.py`, đọc τ_null và tham số cửa sổ trượt từ `qa_meta.json` qua `src.qa.trainer.load_qa_meta`) và nối vào `scripts/eval_rag.py`, `src/demo/app.py` (hiện gọi `ExtractiveReader()` không tham số)

**Checkpoint**: User Story 2 (Extractive QA & Extractive RAG Reader Baseline) vận hành và kiểm định độc lập hoàn chỉnh.

---

## Phase 5: User Story 3 - Sinh câu trả lời RAG, Tinh chỉnh QLoRA, Đánh giá Ảo giác & Chatbot Demo (Priority: P2 — Phụ trách: Hà Huy Hưng)

**Owner**: Hà Huy Hưng (TV3)

**Goal**: Xây dựng phân hệ sinh câu trả lời `answer(question, contexts)` dùng `Qwen/Qwen3-4B` (`enable_thinking=False`, 4-bit NF4), tự kiến tạo dữ liệu và tinh chỉnh QLoRA vừa trong 1 GPU Tesla T4 15 GB VRAM, hậu xử lý lọc `cited_ids` hợp lệ & nhận diện từ chối theo cụm ngữ nghĩa, đánh giá chất lượng + kiểm định ảo giác (`NLI` / `LLM-as-judge` + xuất 100 mẫu chấm tay) và xây dựng web Chatbot Demo bằng `Chainlit`.

**Independent Test**: Chạy `pytest tests/contract/test_generation_contract.py tests/unit/test_generation_unit.py` bằng `tests/mocks.py`, chạy thử pipeline QLoRA + bộ đo ảo giác trên mẫu nhỏ và mở giao diện `Chainlit` ở chế độ `use_mock_fallback: true` trước khi ghép kho thật của US1 và baseline của US2.

### Tests cho User Story 3 (Viết trước, đảm bảo FAIL trước khi cài đặt) ⚠️

- [X] T039 [P] [US3] [Hà Huy Hưng] Viết kiểm thử hợp đồng cho hàm `answer(question, contexts)` của phân hệ sinh câu trả lời (kiểm tra ký hiệu `[1]`, `[2]`, lọc bỏ chỉ số trích dẫn vượt phạm vi như `[0]` hoặc `[6]` khi truyền 5 đoạn, khử trùng lặp `cited_ids`, ép `cited_ids=[]` khi từ chối và xử lý đầu vào rỗng) trong `tests/contract/test_generation_contract.py`
- [X] T040 [P] [US3] [Hà Huy Hưng] Viết kiểm thử đơn vị cho bộ phân tích trích dẫn, hàm nhận diện từ chối theo cụm ngữ nghĩa tiếng Việt, bộ tạo dữ liệu QLoRA (mặt nạ loss `-100` phần prompt) và hàm xuất 100 mẫu kiểm định ảo giác trong `tests/unit/test_generation_unit.py`

### Implementation cho User Story 3

- [X] T041 [P] [US3] [Hà Huy Hưng] Tạo cấu hình cho `Qwen/Qwen3-4B` (`enable_thinking: false`, 4-bit NF4 `bitsandbytes`, hỗ trợ đổi sang `Qwen/Qwen2.5-7B-Instruct`), siêu tham số QLoRA (`r: 16`, `lora_alpha: 32`, `max_seq_len: 1536`, `gradient_checkpointing: true`) , mô hình NLI kiểm định ảo giác và khối `prompt` (`system`, `context_template`, `user_template`, `refusal_text`, `refusal_patterns`) để không viết cứng prompt trong code (Nguyên tắc I) trong `configs/generation_qlora.yaml`
- [X] T042 [P] [US3] [Hà Huy Hưng] Tạo cấu hình cho ứng dụng web Chatbot Demo (chế độ truy hồi, chế độ `generative`/`extractive`, `top_k: 5`, cổng server và cờ `use_mock_fallback`) trong `configs/demo.yaml`
- [X] T043 [P] [US3] [Hà Huy Hưng] Dựng prompt tiếng Việt từ khối `prompt` trong `configs/generation_qlora.yaml` (không chứa chuỗi prompt cứng trong code): đánh số ngữ cảnh `[1]..[k]` kèm tiêu đề nguồn theo `context_template`, chỉ thị từ chối bằng `refusal_text`, tích hợp `apply_chat_template(..., enable_thinking=False)` trong `src/generation/prompts.py`
- [X] T044 [P] [US3] [Hà Huy Hưng] Tự cài đặt bộ hậu xử lý `citation_parser` trích xuất ký hiệu `\[(\d+)\]`, loại bỏ mọi chỉ số nằm ngoài `[1, len(contexts)]`, khử trùng lặp bảo toàn thứ tự sang `cited_ids` và nhận diện câu từ chối qua danh sách cụm `refusal_patterns` đọc từ config, so khớp sau chuẩn hóa NFC và chữ thường (ép `cited_ids = []` khi từ chối) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `GroundedAnswer.answer`, `GroundedAnswer.cited_ids` trong `src/generation/citation_parser.py`
- [X] T045 [US3] [Hà Huy Hưng] Tự cài đặt pipeline kiến tạo dữ liệu huấn luyện QLoRA `data/processed/qlora_{train,val}.jsonl` từ tập huấn luyện sạch (ghép đoạn vàng với đoạn nhiễu truy hồi, số đoạn mỗi mẫu ngẫu nhiên 1–5, xáo trộn vị trí đoạn vàng, sinh cả mẫu trả lời gắn `[i]` lẫn mẫu bắt buộc từ chối chiếm 30% tổng số mẫu (mặc định 20% câu không có đáp án tự nhiên + 10% bỏ đoạn vàng, đọc từ config) và giới hạn chuỗi `max_seq_len = 1536` token, rút bớt đoạn nhiễu thay vì cắt câu trả lời) tuân thủ định nghĩa chuẩn tại `data-model.md` cho `ContextualTrainingRecord.sample_id`, `ContextualTrainingRecord.qid`, `ContextualTrainingRecord.question`, `ContextualTrainingRecord.contexts`, `ContextualTrainingRecord.target_response`, `ContextualTrainingRecord.target_cited_ids`, `ContextualTrainingRecord.is_refusal` trong `src/generation/qlora_dataset.py`
- [X] T046 [US3] [Hà Huy Hưng] Cài đặt quy trình tinh chỉnh QLoRA 4-bit NF4 (`bitsandbytes` double quant + `peft` LoRA + `gradient_checkpointing=True` + `paged_adamw_8bit`) có đặt mặt nạ `labels = -100` trên toàn bộ token thuộc prompt/ngữ cảnh để chạy vừa trong 1 GPU Tesla T4 15 GB VRAM và ghi log `wandb` kèm docstring giải thích lượng tử hóa & loss masking trong `src/generation/qlora_trainer.py`
- [X] T047 [US3] [Hà Huy Hưng] Cài đặt lớp suy luận `RAGGenerator` (hỗ trợ cả chế độ zero-shot 4-bit lẫn nạp LoRA adapter) và hàm giao diện `answer(question: str, contexts: list[dict]) -> dict` tuân thủ định nghĩa chuẩn tại `data-model.md` cho `GroundedAnswer.answer`, `GroundedAnswer.cited_ids` trong `src/generation/generator.py` và xuất giao diện trong `src/generation/__init__.py`
- [X] T048 [US3] [Hà Huy Hưng] Cài đặt mô-đun đánh giá RAG và kiểm định ảo giác (`EM`/`F1` và `Answer Containment` sau khi bỏ `[n]` và chuẩn hóa trên miền Bách khoa với cơ chế `ImportError` fallback nội bộ khi chưa có `src/evaluation/qa_metrics.py`, `Citation Precision/Recall` trên miền Pháp luật, tỷ lệ trả lời bừa/từ chối nhầm theo ngữ nghĩa cụm từ chối, điểm `Faithfulness` tự động bằng NLI đa ngôn ngữ `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` kèm tùy chọn LLM-as-judge, và xuất 100 mẫu chấm thủ công ghép cặp ra JSONL/CSV: cùng 50 câu hỏi × `zero_shot`/`qlora`, 25 wiki có đáp án + 15 wiki không đáp án + 10 law, 30 mẫu đánh dấu hai người chấm; ghi 50 `qid` được chọn vào `data/splits/audit_qids.txt` và commit để tập chấm tay cố định) tuân thủ định nghĩa chuẩn tại `data-model.md` cho toàn bộ 15 trường `HallucinationAuditSample.audit_id`, `HallucinationAuditSample.system`, `HallucinationAuditSample.double_annotated`, `HallucinationAuditSample.qid`, `HallucinationAuditSample.domain`, `HallucinationAuditSample.is_impossible`, `HallucinationAuditSample.question`, `HallucinationAuditSample.contexts`, `HallucinationAuditSample.predicted_answer`, `HallucinationAuditSample.raw_citations`, `HallucinationAuditSample.valid_cited_ids`, `HallucinationAuditSample.auto_is_abstained`, `HallucinationAuditSample.auto_faithfulness_score`, `HallucinationAuditSample.human_grounding_label`, `HallucinationAuditSample.human_notes` trong `src/evaluation/hallucination_metrics.py`
- [X] T049 [US3] [Hà Huy Hưng] Xây dựng ứng dụng web Chatbot Demo bằng `Gradio` hỗ trợ nhập câu hỏi tiếng Việt, lọc miền (`all`/`wiki`/`law`/`edu`), chọn bộ truy hồi & chế độ trả lời (`generative` vs `extractive`, hỗ trợ fallback sang `tests/mocks.py`), đo & hiển thị thời gian phản hồi (`latency_sec`) mỗi câu hỏi và hiển thị trực quan câu trả lời đặt cạnh thẻ tiêu đề + nguyên văn nội dung gốc của các đoạn nguồn trích dẫn trong `src/demo/app.py`
- [X] T058 [US3] [Hà Huy Hưng] Cải thiện giao diện Chatbot Demo thành dạng chatbot RAG: `gr.Chatbot` lưu lịch sử hội thoại kèm ô nhập và nút Gửi ở đáy (Enter để gửi), đưa tùy chọn miền/bộ truy hồi/chế độ trả lời/`top_k` và nút Xóa hội thoại vào `gr.Sidebar`, theme `gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")`, thẻ tài liệu nguồn dùng biến CSS của Gradio để đọc được ở chế độ tối và nhấn mạnh thẻ được trích dẫn bằng viền trái xanh lá, chuyển cảnh báo giả lập và thông tin kỹ thuật vào `gr.Accordion("Thông tin kỹ thuật")`, kèm một dòng báo "Chế độ giả lập" dễ thấy khi có thành phần chạy bằng `tests/mocks.py`, trong `src/demo/app.py`
- [X] T059 [US3] [Hà Huy Hưng] Chỉnh bố cục, tiêu đề và màu sắc Chatbot Demo: khung tiêu đề nền xanh lá chuyển màu kèm mô tả và nhãn tính năng, giới hạn bề ngang trang và căn giữa, khung chat và khung tài liệu nguồn có độ rộng tối thiểu để màn hình hẹp tự xếp chồng, khung tài liệu nguồn có viền và dòng đếm số đoạn truy hồi/được trích dẫn, gợi ý khi chưa có câu hỏi, chân trang; màu các khung vẫn theo biến CSS của theme để đọc được ở chế độ tối, trong `src/demo/app.py`
- [X] T060 [US3] [Hà Huy Hưng] Chuyển giao diện Chatbot Demo sang Chainlit (bản Gradio giữ làm dự phòng, `scripts/run_demo.py --ui gradio`): tách `DemoBackend.ask` thành `begin` (truy hồi) và `finish` (sinh câu trả lời) để hiện chỉ báo từng bước đúng lúc chạy; mỗi đoạn nguồn là thẻ `[n]` mở ở khung bên khi bấm `[n]` trong câu trả lời; tùy chọn miền/bộ truy hồi/chế độ trả lời/`top_k` trong bảng cài đặt; giao diện tiếng Việt (`src/demo/chainlit_ui/`); `share=true` mở link công khai qua Cloudflare khi chạy trên Kaggle; câu giao tiếp (chào, cảm ơn, hỏi chatbot là ai, mẫu trong `configs/demo.yaml`) được đáp ngay không qua truy hồi, câu hỏi kiến thức vẫn đi luồng RAG; trong `src/demo/chainlit_app.py`, `src/demo/chainlit_view.py`, `src/demo/app.py`, `scripts/run_demo.py`
- [X] T076 [US3] [Hà Huy Hưng] Bỏ bản Gradio dự phòng của Chatbot Demo, chỉ giữ Chainlit: xóa phần hiển thị và giao diện Gradio trong `src/demo/app.py` (giữ `DemoBackend`, `create_backend_from_config`), bỏ `--ui gradio` trong `scripts/run_demo.py`, bỏ `gradio` khỏi `requirements.txt` và các test Gradio trong `tests/unit/test_demo_app.py`; đồng bộ README, `docs/attribution.md`, `docs/phan_cong.md`, `plan.md`, `quickstart.md`, `contracts/config-and-cli.md` và Hiến pháp (mục Sản phẩm nộp)
- [X] T050 [P] [US3] [Hà Huy Hưng] Viết các kịch bản CLI kiến tạo dữ liệu huấn luyện và tinh chỉnh QLoRA 4-bit trên 1 GPU T4 trong `scripts/build_qlora_data.py` và `scripts/train_qlora.py`
- [X] T051 [US3] [Hà Huy Hưng] Viết kịch bản CLI đánh giá toàn diện RAG (đối chiếu zero-shot LLM, QLoRA LLM, Extractive RAG baseline, khảo sát số đoạn `k` và thống kê `latency_sec` trung bình kiểm chứng ngưỡng `< 15s`) kèm xuất 100 mẫu chấm tay trong `scripts/eval_rag.py` và kịch bản khởi chạy web demo trong `scripts/run_demo.py`
- [X] T081 [US3] [Hà Huy Hưng] Viết kịch bản chấm tay 100 mẫu ảo giác `scripts/summarize_audit.py` (FR-012): `prepare` tạo tệp cho người 1 (100 mẫu) và người 2 (30 mẫu `double_annotated`) trong `data/annotations/` (ẩn tên hệ thống, `qid`, cờ có/không đáp án và nhãn máy; giữ đủ đoạn văn; không ghi đè tệp đã có) kèm `HUONG_DAN_CHAM.md`; `summarize` kiểm tra nhãn, tính tỉ lệ 5 nhãn `human_grounding_label` theo hệ thống và theo tầng, Cohen's kappa giữa hai người chấm (5 nhãn và 3 nhóm), đối chiếu với `auto_is_abstained` và `auto_faithfulness_score`, ghi `outputs/audit_summary/{summary.json,disagreements.csv}`; thêm bước `human_audit` vào `configs/reproduce.yaml` và 4 bảng `audit_*` vào `scripts/reproduce_all.py`; kiểm thử `tests/unit/test_summarize_audit.py`

**Checkpoint**: User Story 3 (Generative RAG, QLoRA, Kiểm định Ảo giác & Chatbot Demo) hoàn chỉnh và kiểm thử độc lập thành công.

---

## Phase 6: Polish & Cross-Cutting Concerns (Ghép nối Toàn Hệ thống & Script Tái tạo Bảng Kết quả Cuối)

**Purpose**: Kết nối thật toàn bộ 3 nhánh công việc (`US1 + US2 + US3`), tự động hóa việc tái tạo bảng số liệu báo cáo cuối và nghiệm thu 6 cổng chất lượng của Hiến pháp.

- [X] T052 [P] Viết kiểm thử tích hợp đầu-cuối xác nhận chuỗi kết nối thật `Retriever (US1) -> ExtractiveReader (US2) & RAGGenerator (US3) -> Evaluation` tương thích 100% hợp đồng và xử lý trọn vẹn các trường hợp biên trong `tests/contract/test_e2e_pipeline.py`
- [ ] T053 Xây dựng kịch bản tự động điều phối và tái tạo toàn bộ các bảng kết quả thực nghiệm cùng khảo sát ablation cho báo cáo cuối (Bảng Truy hồi đa miền, Bảng Extractive QA, Bảng Đối chiếu Extractive RAG vs Zero-shot RAG vs QLoRA RAG, và Bảng Kiểm định Ảo giác + 100 mẫu chấm tay) xuất ra `outputs/final_tables/` trong `scripts/reproduce_all.py`
- [ ] T054 [P] Rà soát chéo toàn bộ mã nguồn theo 6 Nguyên tắc I–VI của Hiến pháp `v1.0.2`: xác nhận `T055` đã ghim `==` 100% trong `requirements.txt` (không còn `>=`), mỗi file `.py` khác rỗng trong `src/` có dòng `Người sở hữu: <tên>`, đầy đủ type hints & docstring công thức/mask/tensor shapes tại 7 hạng mục tự cài đặt, `# Tham khảo: <URL>` nếu có mã tham khảo, mức đỉnh VRAM `<= 16 GB`, `data/splits/*.txt` đã commit và `git status` sạch `data/raw/`, `data/processed/`, trọng số; hoàn thiện `docs/attribution.md`, hợp nhất nhật ký 3 thành viên vào `docs/ai-usage.md` và cập nhật `README.md` đủ 4 mục (`Cài đặt`, `Tải dữ liệu`, `Huấn luyện`, `Đánh giá`)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Không có phụ thuộc — bắt đầu ngay lập tức (`T001`–`T003`).
- **Foundational (Phase 2)**: Phụ thuộc hoàn tất Phase 1 — **CHẶN** toàn bộ Phase 3, 4, 5 cho tới khi `src/runtime.py`, `src/retrieval/base.py`, `tests/mocks.py` và `tests/fixtures/*` được merge lên nhánh chính (`T004`–`T009`).
- **User Stories (Phase 3, 4, 5)**: Đều chỉ phụ thuộc hoàn tất Phase 2 và triển khai **song song 100% không xung đột Git** trên 3 nhánh riêng:
  - **US1 (`[US1]` — Nguyễn Bảo Duy)**: Không phụ thuộc US2 hay US3.
  - **US2 (`[US2]` — Nguyễn Bảo Duy: dữ liệu; Hà Huy Hưng: mô hình & đánh giá)**: Không phụ thuộc US1 hay US3 (dùng `MockRetriever` khi kiểm thử độc lập). Bên trong US2: T034 theo lược đồ feature của T032; T035 cần T032 và T033 xong; T036 cần T034 và T035.
  - **US3 (`[US3]` — Hà Huy Hưng)**: Phát triển và kiểm thử độc lập qua `MockRetriever` & `MockExtractiveReader`; tại bước chạy đánh giá thật toàn cục (`eval_rag.py`) mới nạp checkpoint/chỉ mục thực tế của US1 và US2.
- **Polish & Integration (Phase 6)**: Phụ thuộc hoàn tất và merge cả Phase 3, Phase 4, Phase 5 (`T052`–`T054`).

### Within Each User Story

1. Viết kiểm thử hợp đồng và đơn vị (`Tests`) trước để xác nhận FAIL trước khi cài đặt.
2. Tạo cấu hình YAML và mô-đun tiện ích/chỉ số đánh giá thuần toán học (`configs/*.yaml`, `src/evaluation/*_metrics.py`).
3. Cài đặt các thành phần thuật toán tự cài từ đầu kèm type hints và docstring công thức.
4. Đóng gói qua giao diện hợp đồng cố định (`Retriever.retrieve` / `answer`) và kịch bản CLI `scripts/`.
5. Nghiệm thu Checkpoint độc lập trước khi merge vào nhánh chính.

---

## Parallel Execution Examples

### Song song toàn đội sau Checkpoint Phase 2 (3 nhánh Git tách biệt hoàn toàn)

```text
Sau khi Phase 2 merge vào main:
├── Nhánh feat/us1-retrieval (Nguyễn Bảo Duy):  T010..T025 (src/retrieval/*, retrieval_metrics.py)
├── Nhánh feat/us2-qa-data (Nguyễn Bảo Duy):    T027, T031..T033 (src/qa/{encoding,span_alignment,sliding_window,data_utils}.py)
├── Nhánh feat/us2-qa-model (Hà Huy Hưng):     T026, T028..T030, T034..T038, T075 (src/qa/{postprocess,trainer,reader}.py, qa_metrics.py)
└── Nhánh feat/us3-rag-demo (Hà Huy Hưng):      T039..T051 (src/generation/*, src/demo/*, hallucination_metrics.py)
```

### Parallel Waves trong User Story 1 (Nguyễn Bảo Duy)

```text
Wave 1 (Song song khác tệp): T010, T011, T012, T013, T014, T015
Wave 2 (Chuẩn hóa kho):     T016 -> T017 -> T023
Wave 3 (Các Retriever):      T018, T019, T021, T022 (song song sau T014/T017) & T020 -> T024
Wave 4 (Đánh giá):           T025
```

### Parallel Waves trong User Story 2 (Nguyễn Bảo Duy & Hà Huy Hưng)

```text
Wave 1 (Song song khác tệp): Duy: T027, T031   | Hưng: T026, T075, T028, T029, T030
Wave 2 (Dữ liệu & Hậu xử lý): Duy: T032 (sau T031), T033 | Hưng: T034 (theo lược đồ feature của T032)
Wave 3 (Huấn luyện & Reader): Hưng: T035 (sau T032, T033) -> T036 -> T037 -> T038
```

### Parallel Waves trong User Story 3 (Hà Huy Hưng)

```text
Wave 1 (Song song khác tệp): T039, T040, T041, T042, T043, T044
Wave 2 (Dữ liệu & Huấn luyện): T045 -> T046 -> T047
Wave 3 (Đánh giá & Demo):    T048, T049, T050 -> T051
```

---

## Implementation Strategy

### MVP First (Phase 1 + Phase 2 + User Story 1)

1. Hoàn tất Phase 1 (`T001`–`T003`) và Phase 2 (`T004`–`T009`) để khóa cứng hợp đồng và bộ giả lập.
2. Hoàn tất Phase 3 (`[US1]`: `T010`–`T025`) để có kho tài liệu đa miền sạch không rò rỉ (`corpus.jsonl`, `*_eval.jsonl`) và công cụ truy hồi 4 cấp độ đạt chuẩn.
3. **STOP and VALIDATE**: Kiểm định `pytest tests/contract/test_retrieval_contract.py tests/unit/test_retrieval_unit.py` và bảng `Recall@k`/`MRR@10` tách biệt theo miền trước khi ghép sang bước đọc/sinh.

### Incremental & Parallel Delivery

1. Sau Phase 2, cả 3 thành viên làm song song `US1` (P1), `US2` (P1) và `US3` (P2) trên 3 tập tệp hoàn toàn rời nhau.
2. Từng thành viên chạy test hợp đồng độc lập bằng `tests/mocks.py` và `tests/fixtures/` trước khi tạo Pull Request vào `main`.
3. Sau khi hợp nhất cả 3 nhánh, triển khai Phase 6 (`T052`–`T054`) để kiểm thử tích hợp đầu-cuối, chạy `scripts/reproduce_all.py` xuất toàn bộ bảng kết quả báo cáo và rà soát 6 cổng chất lượng của Hiến pháp.

---

## Notes

- Mọi đường dẫn đầu ra của `[US1]`, `[US2]`, `[US3]` đã được cách ly triệt để (bao gồm 3 tệp đánh giá riêng `retrieval_metrics.py`, `qa_metrics.py`, `hallucination_metrics.py`) để bảo đảm **0 xung đột Git** khi 3 thành viên commit song song.
- Toàn bộ 7 thành phần cốt lõi thuộc Nguyên tắc I của Hiến pháp (`bm25.py`, `hybrid.py`, `dpr_trainer.py`, `span_alignment.py`, `sliding_window.py`, `postprocess.py`, `qlora_dataset.py`, `retrieval_metrics.py`, `qa_metrics.py`) BẮT BUỘC tự cài đặt kèm docstring công thức toán học và giải thích mặt nạ/chiều tensor.
- Tuyệt đối không commit dữ liệu dưới `data/` hoặc checkpoint/model weights lên Git, **trừ** các file danh sách ID nhỏ trong `data/splits/` (Nguyên tắc II, VI).
- Mọi file `.py` trong `src/` (trừ `__init__.py` rỗng) PHẢI có docstring đầu file chứa dòng `Người sở hữu: <tên>` theo Nguyên tắc V của constitution.
- Từ 2026-12-09, các tệp `src/qa/*` ghi `Người sở hữu` theo người làm task: `encoding.py`, `span_alignment.py`, `sliding_window.py`, `data_utils.py` là Nguyễn Bảo Duy; `postprocess.py`, `trainer.py`, `reader.py` và `src/evaluation/qa_metrics.py` là Hà Huy Hưng.


## Phase 7: Convergence

**Scope**: Kiểm lại T016, T017 và T023 ngày 2026-12-07; chỉ khắc phục phần còn thiếu của đợt triển khai này.

- [X] T061 [Nguyễn Bảo Duy] CRITICAL: Hoàn tất đầu ra chia tập cố định của T017: chạy `scripts/build_corpus.py` trên dữ liệu thật đã kiểm định, tạo `data/splits/{wiki_val_titles,wiki_test_qids,law_val_qids,law_test_qids}.txt`, đối chiếu từng danh sách với JSONL tương ứng và đưa 4 tệp vào repo trước khi huấn luyện/đánh giá; hiện chỉ có `.gitkeep` per Constitution VI; T017; plan: fixed split ID lists (missing)
- [X] T062 [Nguyễn Bảo Duy] Nối kiểm định giao bài Wiki train/test vào `build_corpus_pipeline` trong `src/retrieval/corpus_builder.py`: truyền `wiki_test_titles`, không bỏ qua kiểm tra bởi mặc định `strict_wiki_test_titles=False`, chặn xuất dữ liệu khi giao tiêu đề/ngữ cảnh chưa được xử lý theo `contracts/data-schemas.md` mục 4.2; giữ nguyên validation gốc làm test và tách positive huấn luyện khỏi test; bổ sung ca hồi quy pipeline trong `tests/unit/test_retrieval_unit.py` để đầu vào giao bài không còn âm thầm trả `anti_leakage_passed=True` per T017; T023; FR-003; plan: anti-leakage assertions (partial)
- [X] T063 [Nguyễn Bảo Duy] Sửa `_match_answer_chunks` và luồng tạo mẫu Wiki trong `src/retrieval/corpus_builder.py` để không gán toàn bộ chunk thành positive khi không tìm thấy bằng chứng; xử lý đáp án vắt ranh giới bằng phân đoạn bảo toàn đáp án hoặc báo lỗi rõ ràng, bảo đảm positive chứa bằng chứng đúng và không âm thầm đổi nhãn test; bổ sung ca hồi quy đáp án vắt ranh giới và đáp án không tồn tại trong `tests/unit/test_retrieval_unit.py` per T017; FR-001; plan: data-model.md EvaluationSample.positive_ids (contradicts)
- [X] T064 [Nguyễn Bảo Duy] Kiểm định `EvaluationSample.qid` duy nhất trong từng tập Wiki trước khi ghi trong `src/retrieval/corpus_builder.py`; khử bản ghi trùng hoàn toàn hoặc báo lỗi, báo lỗi khi cùng qid có nội dung/nhãn khác nhau, không công bố build thành công với JSONL vi phạm schema; bổ sung ca hồi quy qid trùng trong `tests/unit/test_retrieval_unit.py` per T017; T023; FR-001; plan: data-model.md EvaluationSample.qid (partial)
- [X] T065 [Nguyễn Bảo Duy] Hoàn thiện nhánh câu hỏi Giáo dục tùy chọn trong `src/retrieval/corpus_builder.py` và `configs/corpus.yaml`: nạp bộ câu hỏi đã biên soạn, kiểm định schema/miền/qid duy nhất và positive_ids thuộc corpus Giáo dục, xuất tới `outputs.edu_eval_path` khi được cấu hình; không tự tạo câu hỏi/nhãn giả khi chưa có bộ đánh giá; bổ sung ca hồi quy bật/tắt nhánh và tham chiếu điều khoản sai trong `tests/unit/test_retrieval_unit.py` per T017; FR-001; plan: extensible education corpus and evaluation (missing)


## Phase 8: Convergence

**Scope**: Kiểm lại T061–T065 ngày 2026-12-07. Bốn danh sách chia tập đã khớp đầu ra tái tạo từ dữ liệu gốc cục bộ; các mục dưới đây là phần còn thiếu trong hành vi sau sửa và bản corpus hiện tại.

- [X] T066 [Nguyễn Bảo Duy] Bổ sung kiểm định ngữ cảnh Wiki chuẩn hóa trùng giữa train/val và test trong `src/retrieval/corpus_builder.py`, kể cả khi cùng ngữ cảnh mang tiêu đề khác nhau và được gán chunk_id khác nhau; chặn xuất dữ liệu khi chưa xử lý giao ngữ cảnh theo hợp đồng, giữ nguyên validation gốc làm test; thêm ca hồi quy pipeline với tiêu đề khác nhau nhưng ngữ cảnh chứa đáp án giống nhau trong `tests/unit/test_retrieval_unit.py`, kiểm tra lỗi xuất hiện trước mọi thao tác ghi per T062; FR-003; plan: anti-leakage assertions (partial)
- [X] T067 [Nguyễn Bảo Duy] Kiểm tra xung đột qid trên bản ghi Wiki gốc đã chuẩn hóa trước khi lược bỏ title/context trong `src/retrieval/corpus_builder.py`; chỉ khử bản ghi thực sự tương đương, báo lỗi khi cùng qid có ngữ cảnh/nội dung/nhãn khác nhau, bao gồm câu `is_impossible=True` có `positive_ids=[]`; thêm ca hồi quy hai câu không có đáp án cùng qid/câu hỏi nhưng khác context trong `tests/unit/test_retrieval_unit.py` per T064; FR-001; plan: data-model.md EvaluationSample.qid (partial)
- [X] T068 [Nguyễn Bảo Duy] Hoàn tất bản build dữ liệu thật có bài nhiễu Wikipedia bằng `scripts/build_corpus.py` theo `configs/corpus.yaml`: corpus hiện chỉ có 4.726 chunk ViQuAD và 83.749 chunk Zalo Legal, chưa có bài nhiễu dù YAML đặt `wiki_distractors: 5000`; dùng nguồn tải hoặc JSONL cục bộ hợp lệ, kiểm tra đủ số bài nhiễu được cấu hình, tiêu đề không trùng ViQuAD/nhau, chạy lại kiểm định chống rò rỉ và đối chiếu 4 danh sách chia tập; bảo toàn tập test cố định, ghi lại cấu hình thực dùng và thống kê build để phân biệt bản kiểm thử với bản corpus hoàn chỉnh per T061; T017; FR-001; US1/AC1; plan: Wikipedia distractor corpus (partial)


## Phase 9: Convergence

**Scope**: Kiểm Wave 3 (T018–T024) ngày 2026-12-09.

- [X] T069 [Nguyễn Bảo Duy] CRITICAL — Tách kho dùng để lấy BM25 hard negatives và mẫu âm dự phòng khỏi kho dùng đánh giá trong `scripts/train_dpr.py` và `src/retrieval/dpr_trainer.py`. Dùng thông tin chia tập của corpus builder để loại mọi đoạn ViQuAD thuộc Wiki val/test khỏi nguồn lấy mẫu âm, kể cả đoạn không có positive ID. Giữ nguyên corpus truy hồi và danh sách test cố định. Kiểm hồi quy cả đường BM25 lẫn đường dự phòng, trong đó đoạn test `wiki_vq004480_0` không được chọn cho câu train `0002-0001-0002` per Constitution VI, T020, T024, FR-003 (contradicts)
- [X] T070 [Nguyễn Bảo Duy] Giữ ID đoạn positive đã chọn và toàn bộ positive_ids của mỗi câu trong dữ liệu huấn luyện ở `src/retrieval/dpr_trainer.py`. Loại các đoạn đúng đã biết khỏi tập in-batch negatives hoặc tính chúng là đồng positive. Thêm test loss cho hai câu dùng chung một đoạn đúng và ca một câu có nhiều đoạn đúng, đồng thời giữ BM25 hard negatives hợp lệ per T020, FR-015, plan — DPR InfoNCE (partial)
- [X] T071 [Nguyễn Bảo Duy] Sửa giao tiếp checkpoint giữa `src/retrieval/dpr_trainer.py` và `src/retrieval/dense.py` để loader chọn layout theo metadata của lần lưu, phát hiện checkpoint không đầy đủ và khôi phục backend tách từ đã dùng khi train. Giữ khả năng đọc checkpoint cũ hợp lệ. Kiểm thử ghi đè thư mục từ encoder đôi sang encoder chung, chiều ngược lại và cấu hình segmenter khác mặc định per T019, T024, FR-004, plan — DPR checkpoint (partial)
- [X] T072 [Nguyễn Bảo Duy] Sửa tích lũy gradient trong `src/retrieval/dpr_trainer.py` để chuẩn hóa gradient theo số mẫu thực tế của từng nhóm microbatch, gồm nhóm cuối thiếu bước và batch cuối thiếu mẫu. Chỉ tăng scheduler và số bước cập nhật sau khi optimizer thực sự cập nhật dưới AMP. Kiểm tra trên CPU với nhóm cuối ngắn rồi chạy smoke fp16 trên một T4 với cấu hình huấn luyện để ghi VRAM đỉnh, loss hữu hạn và checkpoint nạp được per T020, FR-015, SC-007 (partial)


## Phase 10: Convergence

- [X] T073 [Nguyễn Bảo Duy] Hoàn thiện bảo vệ Wiki val/test trong `scripts/train_dpr.py` và `src/retrieval/dpr_trainer.py`. Nạp thông tin tiêu đề hoặc ID đầy đủ theo cấu hình và cùng bản build corpus, kể cả bài chỉ có câu không đáp án. Báo lỗi trước khi huấn luyện nếu thiếu thông tin đủ để xác định tập giữ lại hoặc Wiki train positive giao với Wiki val/test. Kiểm thử đường CLI chỉ có dữ liệu đã xử lý và ca xung đột ID per T069, FR-003 (partial)
- [X] T074 [Nguyễn Bảo Duy] Kiểm tra checkpoint DPR có cấu hình, trọng số và tệp tokenizer cần thiết trước khi chọn encoder trong `src/retrieval/dense.py`. Trong `src/retrieval/dpr_trainer.py`, chỉ thay checkpoint cũ sau khi đã ghi và kiểm tra checkpoint mới. Giữ khả năng nạp checkpoint cũ hợp lệ. Kiểm thử encoder chỉ có `config.json`, trọng số thiếu và lỗi ghi trong lúc đổi layout per T071, T024, FR-004 (partial)


## Phase 11: Convergence

**Scope**: Kiểm Wave 4 (T025).

- [X] T075 [Nguyễn Bảo Duy] CRITICAL — Bảo vệ tập test trong `scripts/eval_retrieval.py` và `configs/retrieval.yaml`. Mặc định vào val khi yêu cầu khảo sát ablation và giữ test cho đánh giá cuối. Trước khi chạy test, đối chiếu qid duy nhất của Wiki/Law với các danh sách test cố định tương ứng và báo lỗi khi miền bắt buộc, danh sách hoặc qid không khớp. Thêm ca CLI cho mặc định ablation, test thiếu miền và test qid bị thay per Constitution VI, T025, FR-005 (contradicts)
- [X] T076 [Nguyễn Bảo Duy] CRITICAL — Ghi metric theo miền, thông số hiệu lực, split và tên biến thể ablation lên W&B từ `scripts/eval_retrieval.py`, kèm run ID trong bảng kết quả để truy lại config và commit đã log. Kiểm thử bằng logger giả cho từng trục per Constitution III, T025, plan — W&B tracking (partial)
- [X] T077 [Nguyễn Bảo Duy] Tách số ứng viên chấm lại khỏi k trả kết quả và cutoff metric giữa `scripts/eval_retrieval.py` và `src/retrieval/reranker.py`. Giữ nguồn ứng viên và cấu hình truy hồi gốc cố định trong ablation pool, báo cáo số ứng viên thực tế và quy tắc tính metric khi pool nhỏ hơn cutoff. Kiểm thử scorer nhận 10/20/50 đoạn trên corpus đủ lớn per T025, FR-005, US1/AC3 (partial)
- [X] T078 [Nguyễn Bảo Duy] Sửa ablation chunk_size trong `scripts/eval_retrieval.py` dùng tài liệu gốc hoặc bản corpus tái tạo từ corpus builder cho từng kích thước, giữ overlap và các cấu hình khác cố định. Tạo qrels theo bằng chứng thật ở mỗi kích thước, bảo toàn bộ câu hỏi và đối chiếu được baseline. Kiểm thử kích thước lớn có thể ghép nội dung qua ranh giới chunk cũ, đồng thời một đoạn con không chứa đáp án không được chấm đúng per T025, FR-005, US1/AC3 (partial)
- [X] T079 [Nguyễn Bảo Duy] Bảo toàn định danh câu hỏi xuyên miền trong `scripts/eval_retrieval.py` bằng khóa gồm domain và qid, kiểm tra qid trùng trong cùng miền và positive_ids trỏ đúng corpus. Thêm ca hai miền có cùng qid và kiểm tra cả số câu lẫn metric theo miền per T025, FR-005, US1/AC3 (partial)
- [X] T080 [Nguyễn Bảo Duy] Chạy `scripts/eval_retrieval.py` trên dữ liệu thật sau khi có checkpoint DPR hợp lệ và hoàn tất T075–T079. Xuất bảng theo miền với đủ bốn cấp độ và năm metric, bảng ablation trên val, cấu hình thực dùng và W&B run ID. Ghi cả kết quả thấp hơn BM25 nếu xuất hiện per T025, SC-002, SC-007 (partial)


## Phase 12: Convergence

**Scope**: Kiểm phần dữ liệu US2 (T027, T031, T032, T033 và `src/qa/encoding.py`) kéo từ `origin/hieu` ngày 2026-12-10; giữ nguyên code T036/T038 của Hưng trên `main`.

- [X] T082 [Nguyễn Bảo Duy] CRITICAL — Sửa `check_no_leakage` trong `src/qa/data_utils.py`: chỉ `assert` rời nhau về `qid` giữa `train` và `val` (vì UIT-ViQuAD 2.0 thật đánh số `id` độc lập giữa `train.jsonl` và `validation.jsonl`, trùng 1.223 `qid` của các bài khác nhau khiến `load_viquad_splits` luôn lỗi `AssertionError` trên dữ liệu thật), đồng thời bổ sung `assert` chống giao tiêu đề và ngữ cảnh chuẩn hóa giữa `train`/`val` với `test` theo `contracts/data-schemas.md` §4.2; thêm ca hồi quy trong `tests/unit/test_qa_data_unit.py` cho trường hợp `train` và `test` trùng `qid` nhưng khác bài (hợp lệ) và trường hợp chung tiêu đề/ngữ cảnh với `test` (bị chặn) per T033, FR-003, US2/AC1, Constitution VI (contradicts)
- [X] T083 [Nguyễn Bảo Duy] Xem xét `src/qa/encoding.py` (tệp phụ trợ tách từ/encoder không nằm trong cây thư mục `plan.md` và danh sách file ở Nguyên tắc V): quyết định giữ và bổ sung vào tài liệu phân công/kiến trúc hoặc gộp gọn vào `src/qa/sliding_window.py` để khớp hoàn toàn danh sách file đã chốt per plan: Project Structure, Constitution V (unrequested)

**Nghiệm thu bổ sung T082/T083 ngày 2026-12-10:**
- T082: đã sửa tìm đáp án NFC/NFD theo offset ký tự gốc, gồm trường hợp tìm lại vị trí gần nhất; nhãn không bị đổi thành `(0, 0)` chỉ vì độ dài Unicode khác nhau. Nghiệm thu QA bật `data.strict_splits: true` trong cả hai YAML: bắt buộc danh sách Val/Test hợp lệ; chặn danh sách rỗng/trùng sau chuẩn hóa, tiêu đề Val không tồn tại và đường dẫn Test đã cấu hình nhưng thiếu file. Chế độ phát triển cho phép fallback Val trong bộ nhớ khi `strict_splits=false` và bỏ cấu hình danh sách Test bằng `wiki_test_qids_path=null` nếu chưa có T017; không ghi file split.
- T027/T082: bổ sung 30 ca hồi quy (67 ca dữ liệu US2): cô lập guard qid train/val, cho phép ID độc lập của validation qua bộ nạp đầy đủ, chặn giao title/context sau NFC và chuẩn hóa khoảng trắng trên cả ba cặp tập, NFC/NFD qua tạo nhãn, strict/development và danh sách cố định, encoder nhanh thật chạy cục bộ và fixture BPE PhoBERT nhiều mảnh qua cửa sổ trượt. Không tải model lớn.
- T083: giữ `encoding.py` riêng; đồng bộ `plan.md`, `docs/phan_cong.md`, ownership matrix/ghi chú trong `tasks.md` và danh sách người sở hữu ở Constitution V.
- Kiểm tra: `pytest` toàn repo **507 passed**, exit code 0 (FAISS trên Windows có in thông báo ngoại lệ native khi import); `git diff --check` sạch. Cả hai cấu hình QA nạp **25.335 Train / 3.119 Val / 3.814 Test**; không giao tiêu đề/ngữ cảnh; bảo toàn nguyên validation gốc làm Test. Kiểm 23.303 đáp án thật: 23.127 `ok`, 176 `relocated`, không `unaligned`; hash các danh sách chia tập không đổi. Artifact: `outputs/phase12-fixed-validation.json`, `outputs/phase12-fixed-all.txt`.
- T038 vẫn thuộc Hà Huy Hưng: nối bộ nạp và cửa sổ trượt vào reader/CLI đánh giá sau; phần này chưa được nghiệm thu bởi Phase 12.
