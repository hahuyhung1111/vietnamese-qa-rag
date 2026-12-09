# Nhật ký Sử dụng Công cụ AI

Tài liệu này ghi lại việc sử dụng công cụ AI trong suốt quá trình thực hiện Đề tài 10 theo **Nguyên tắc V (Hiểu được và khai báo AI)** trong [constitution.md](../.specify/memory/constitution.md) và yêu cầu khai báo của môn học.

> **Lưu ý tránh xung đột Git khi làm việc song song:** Trong lúc phát triển trên các nhánh riêng (`US1`, `US2`, `US3`), mỗi thành viên ghi tạm nhật ký dùng AI vào mục riêng của mình trong PR hoặc nhánh cá nhân rồi gộp vào đúng phân mục dưới đây ở Phase 6 trước khi hợp nhất cuối.

## Nhật ký Chung (Khởi tạo, Đặc tả & Nền tảng)

| Ngày | Thành viên | Công cụ | Mục đích sử dụng | Tệp bị ảnh hưởng |
|---|---|---|---|---|
| 2026-11-08 | Cả nhóm | Claude | Hỗ trợ lập kế hoạch và soạn thảo văn bản proposal ban đầu (đã được cả nhóm kiểm tra) | `reports/proposal/proposal.tex` |
| 2026-12-02 | Nguyễn Bảo Duy, Hà Huy Hưng | Antigravity + Spec Kit | Thiết lập Constitution, đặc tả `spec.md`, kế hoạch kỹ thuật `plan.md`, `research.md`, `data-model.md`, `contracts/`, `tasks.md` | `.specify/memory/constitution.md`, `specs/001-vietnamese-qa-rag/*` |
| 2026-12-03 | Nguyễn Bảo Duy | Antigravity | Khởi tạo khung Phase 1–2 (`pyproject.toml`, `src/runtime.py`, `src/retrieval/base.py`, `tests/mocks.py`, `tests/fixtures/`) | `pyproject.toml`, `requirements.txt`, `src/runtime.py`, `src/retrieval/base.py`, `tests/*` |
| 2026-12-04 | Hà Huy Hưng | Antigravity (`/speckit-clarify`) | Làm rõ các ngưỡng thiết kế QLoRA (`max_seq_len=1536`, `k_min/k_max`, tỉ lệ từ chối 30%) và chấm tay 100 mẫu | `specs/001-vietnamese-qa-rag/{spec,data-model,tasks}.md` |
| 2026-12-04 | Nguyễn Bảo Duy | Antigravity (`/speckit-analyze`) | Kiểm tra nhất quán chéo hồ sơ, đồng bộ Hiến pháp `v1.0.2`, ghim `requirements.txt` và bổ sung `docs/{attribution,ai-usage}.md` | `requirements.txt`, `.gitignore`, `.specify/memory/constitution.md`, `docs/*`, `specs/001-vietnamese-qa-rag/*`, `src/runtime.py`, `src/retrieval/base.py` |

---

## Nhật ký Theo Thành viên (Cập nhật sau mỗi Phase)

### Phần của Nguyễn Bảo Duy (TV2 — `US1`: Kho tài liệu & Hệ thống Truy hồi)

| Ngày | Công cụ | Mục đích sử dụng | Tệp bị ảnh hưởng | Xác nhận đã đọc hiểu |
|---|---|---|---|---|
| _Sẽ cập nhật sau Phase 3_ | — | — | — | — |

### Phần của Trần Trung Hiếu (TV1 — `US2`: Extractive QA & Reader Baseline)

| Ngày | Công cụ | Mục đích sử dụng | Tệp bị ảnh hưởng | Xác nhận đã đọc hiểu |
|---|---|---|---|---|
| _Sẽ cập nhật sau Phase 4_ | — | — | — | — |

### Phần của Hà Huy Hưng (TV3 — `US3`: Generative RAG, QLoRA, Ảo giác & Demo)

| Ngày | Công cụ | Mục đích sử dụng | Tệp bị ảnh hưởng | Xác nhận đã đọc hiểu |
|---|---|---|---|---|
| 2026-12-04 | Trợ lý AI lập trình | Làm rõ đặc tả US3 (`/speckit-clarify`), sửa `tasks.md` theo `/speckit-analyze`, cập nhật Hiến pháp v1.0.1 (người sở hữu theo phân công) | `specs/001-vietnamese-qa-rag/spec.md`, `tasks.md`, `.specify/memory/constitution.md` | Đã rà soát trước khi commit |
| 2026-12-04 | Trợ lý AI lập trình | US3 đợt 1 (T039–T044), viết test trước: config sinh và demo, dựng prompt RAG đánh số `[n]`, tách trích dẫn hợp lệ và nhận diện từ chối | `configs/generation_qlora.yaml`, `configs/demo.yaml`, `src/generation/prompts.py`, `src/generation/citation_parser.py`, `tests/contract/test_generation_contract.py`, `tests/unit/test_generation_unit.py` | Chạy test, rà soát trước commit |
| 2026-12-04 | Trợ lý AI lập trình | US3 đợt 2 (T045–T047, T050): dữ liệu QLoRA có mẫu từ chối, huấn luyện QLoRA có mặt nạ nhãn, `RAGGenerator`, script tạo dữ liệu và huấn luyện | `src/generation/qlora_dataset.py`, `src/generation/qlora_trainer.py`, `src/generation/generator.py`, `scripts/build_qlora_data.py`, `scripts/train_qlora.py`, `tests/unit/test_qlora_pipeline.py` | Chạy test, rà soát trước commit |
| 2026-12-05 | Trợ lý AI lập trình | Notebook chạy trên Kaggle/Colab: zero-shot và QLoRA trên val nội bộ, huấn luyện QLoRA; sửa đoạn nhiễu chỉ lấy từ bài của chính tập; ghi kết quả | `notebooks/02_zero_shot_val.ipynb`, `notebooks/03_train_qlora.ipynb`, `docs/ket_qua_kaggle_llm.md` | Rà soát trước khi chạy GPU |
| 2026-12-05 | Trợ lý AI lập trình | T048: các chỉ số ảo giác (chứa đáp án, trích dẫn, từ chối đúng/nhầm, trả lời bừa), NLI, chọn 100 mẫu chấm tay | `src/evaluation/hallucination_metrics.py`, `tests/unit/test_hallucination_metrics.py` | Chạy test, rà soát trước commit |
| 2026-12-07 | Trợ lý AI lập trình | Phân tích kết quả QLoRA so với zero-shot (kiểm định McNemar); T049, T058: Chatbot Demo Gradio dạng chat | `docs/ket_qua_kaggle_llm.md`, `src/demo/app.py`, `tests/unit/test_demo_app.py` | Chạy test, rà soát trước commit |
| 2026-12-07 | Trợ lý AI lập trình | T051: kịch bản đánh giá RAG toàn diện, chạy thử bằng giả lập | `scripts/eval_rag.py`, `tests/unit/test_eval_rag.py` | Chạy test, rà soát trước commit |
| 2026-12-07 | Trợ lý AI lập trình | T055: script ghim phiên bản `requirements.txt` theo môi trường Kaggle | `scripts/pin_requirements.py`, `tests/unit/test_pin_requirements.py`, `requirements.txt` | Chạy test, rà soát trước commit |
| 2026-12-07 | Trợ lý AI lập trình | T059, T060: bố cục demo Gradio, giao diện Chainlit (bước truy hồi/sinh, thẻ nguồn `[n]`, tiếng Việt, link Cloudflare), trả lời chào hỏi | `src/demo/chainlit_app.py`, `src/demo/chainlit_view.py`, `src/demo/chainlit_ui/`, `src/demo/app.py`, `scripts/run_demo.py`, `configs/demo.yaml`, các test tương ứng | Chạy test, chạy thử giao diện |
| 2026-12-08 | Trợ lý AI lập trình | Phân tích ablation tỉ lệ mẫu từ chối 20% so với 30%; T054: rà soát theo Hiến pháp, bổ sung README, ghi nguồn, nhật ký này | `docs/ket_qua_kaggle_llm.md`, `README.md`, `docs/attribution.md`, `docs/ai-usage.md`, `scripts/download_data.py`, `src/demo/app.py` | Đã rà soát trước khi commit |
| 2026-12-09 | Trợ lý AI lập trình | Chia lại task US2 cho TV2 và TV3; đợt 1 US2 phần TV3 (T026, T075, T028–T030): test hợp đồng reader, test hậu xử lý và EM/F1, config QA, `qa_metrics.py` | `specs/001-vietnamese-qa-rag/tasks.md`, `configs/qa_{xlmr,phobert}.yaml`, `src/evaluation/qa_metrics.py`, `tests/contract/test_qa_contract.py`, `tests/unit/test_qa_unit.py` | Chạy test, tính tay các ca kiểm thử, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T034: hậu xử lý span qua nhiều cửa sổ, Δ = s_null − s_best, ngưỡng no-answer và dò τ_null trên Val | `src/qa/postprocess.py`, `specs/001-vietnamese-qa-rag/tasks.md` | Chạy test, tính tay Δ trong các ca kiểm thử, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T036: `ExtractiveReader` chọn đoạn có Δ nhỏ nhất hoặc từ chối, xuất giao diện `src/qa` | `src/qa/reader.py`, `src/qa/__init__.py`, `specs/001-vietnamese-qa-rag/tasks.md` | Chạy test hợp đồng, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T035: vòng lặp huấn luyện và thẩm định reader (fp16, tích lũy gradient, dò τ_null mỗi lần thẩm định, lưu checkpoint tốt nhất kèm `qa_meta.json`) | `src/qa/trainer.py`, `tests/unit/test_qa_unit.py`, `configs/qa_{xlmr,phobert}.yaml`, `specs/001-vietnamese-qa-rag/contracts/python-interfaces.md`, `specs/001-vietnamese-qa-rag/tasks.md` | Viết test trước, chạy huấn luyện thử trên mô hình nhỏ (CPU), rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T051: nối bộ truy hồi thật của US1 (BM25, Dense bge-m3/DPR, Hybrid RRF, Reranker) vào `eval_rag.py`, dùng lại chỉ mục khi khớp kho | `scripts/eval_rag.py`, `tests/unit/test_eval_rag.py` | Viết test trước với encoder giả, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | Demo: nối 4 cấp truy hồi US1, tách phần dựng bộ truy hồi thành mô-đun dùng chung với `eval_rag.py`, chỉ mục riêng theo miền, nạp mỗi mô hình một lần | `src/demo/retrievers.py`, `src/demo/app.py`, `scripts/eval_rag.py`, `configs/demo.yaml`, `tests/unit/test_demo_retrievers.py`, `tests/unit/test_demo_app.py`, `tests/unit/test_eval_rag.py`, `specs/001-vietnamese-qa-rag/plan.md` | Viết test trước, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T076: bỏ bản Gradio dự phòng của Chatbot Demo, chỉ giữ Chainlit; đồng bộ tài liệu và Hiến pháp v1.0.5 | `src/demo/app.py`, `scripts/run_demo.py`, `requirements.txt`, `tests/unit/test_demo_app.py`, `tests/unit/test_run_demo.py`, README, `docs/`, `specs/001-vietnamese-qa-rag/`, `.specify/memory/constitution.md` | Chạy toàn bộ test, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T052 (bản giả lập): kiểm thử tích hợp đầu-cuối với truy hồi, reader, generator và bộ chấm thật, mô hình thay bằng oracle; T053: `reproduce_all.py` điều phối các script đánh giá và dựng bảng CSV/Markdown/LaTeX | `tests/contract/test_e2e_pipeline.py`, `scripts/reproduce_all.py`, `configs/reproduce.yaml`, `tests/unit/test_reproduce_all.py`, `specs/001-vietnamese-qa-rag/contracts/config-and-cli.md` | Viết test trước (T053), chạy thử `--mock`, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T051: kiểm tra trùng câu với dữ liệu huấn luyện QLoRA theo nội dung câu hỏi thay vì `qid`; notebook Kaggle chạy `eval_rag.py` trên tập test (dựng kho, tìm adapter, lưu kho và chỉ mục để dùng lại) | `scripts/eval_rag.py`, `tests/unit/test_eval_rag.py`, `notebooks/04_eval_rag.ipynb`, `configs/reproduce.yaml`, `specs/001-vietnamese-qa-rag/quickstart.md` | Viết test trước, chạy thử trên dữ liệu thật bằng BM25 và reader giả lập trước khi chạy GPU |
| 2026-12-09 | Trợ lý AI lập trình | Notebook 04: lần chạy thiếu zero-shot hoặc QLoRA (ví dụ chỉ extractive sau T038) ghi vào thư mục kết quả riêng và không tạo mẫu chấm tay, tránh ghi đè kết quả và file chấm tay của lần chạy chính | `notebooks/04_eval_rag.ipynb` | Chạy thử ô cấu hình với 7 tổ hợp hệ thống, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T081: kịch bản chấm tay 100 mẫu ảo giác (tạo tệp cho hai người chấm, ẩn tên hệ thống; tổng hợp tỉ lệ nhãn, Cohen's kappa, đối chiếu chỉ số tự động) và 4 bảng `audit_*` trong `reproduce_all.py` | `scripts/summarize_audit.py`, `tests/unit/test_summarize_audit.py`, `scripts/reproduce_all.py`, `tests/unit/test_reproduce_all.py`, `configs/reproduce.yaml`, `configs/generation_qlora.yaml`, `notebooks/04_eval_rag.ipynb`, `specs/001-vietnamese-qa-rag/` | Viết test trước, chạy thử `prepare` trên 100 mẫu từ dữ liệu thật và `--mock`, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T051: câu có đáp án nhưng không có chuỗi đáp án chuẩn (Zalo Legal chỉ gán nhãn đoạn liên quan) không còn tính vào EM/F1/answer containment, thêm `n_has_answer_text`; thêm `eval_rag.py --resummarize` tính lại chỉ số từ predictions đã lưu, giữ nguyên faithfulness NLI của lần chạy gốc | `src/evaluation/hallucination_metrics.py`, `scripts/eval_rag.py`, `tests/unit/test_hallucination_metrics.py`, `tests/unit/test_eval_rag.py`, `tests/contract/test_e2e_pipeline.py` | Viết test trước, tính lại kết quả thật của notebook 04 và đối chiếu số wiki không đổi, rà soát trước commit |
| 2026-12-09 | Trợ lý AI lập trình | T038 (phần không phụ thuộc T032/T033): `make_span_predictor`, `ExtractiveReader.from_pretrained`, `scripts/eval_qa.py` (EM/F1 trên đoạn đúng với τ_null của checkpoint, ablation cửa sổ trượt, đường cong theo τ, Extractive RAG, `--mock`); nối reader từ checkpoint vào `eval_rag.py`, demo và notebook 04; hai điểm nối `_windowing_factory` và `load_test_samples` chờ module của T032/T033 | `src/qa/reader.py`, `scripts/eval_qa.py`, `scripts/eval_rag.py`, `src/demo/app.py`, `configs/{generation_qlora,demo,reproduce}.yaml`, `notebooks/04_eval_rag.ipynb`, `tests/unit/test_{eval_qa,qa_unit,eval_rag,demo_app,reproduce_all}.py` | Viết test trước, chạy `--mock`, rà soát trước commit |
