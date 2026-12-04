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
| _Sẽ cập nhật sau Phase 5_ | — | — | — | — |
