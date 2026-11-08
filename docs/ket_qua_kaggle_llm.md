# Kết quả thử LLM 4-bit trên Kaggle

Người chạy: Hà Huy Hưng · Notebook: [notebooks/01_kaggle_llm_smoke_test.ipynb](../notebooks/01_kaggle_llm_smoke_test.ipynb)

Cấu hình: 4-bit NF4 + double quantization, compute float16, toàn bộ mô hình trên GPU 0, sinh greedy.

## Bảng kết quả

GPU: _điền tên GPU_ · Ngày chạy: _điền_

| Mô hình | Load (s) | VRAM sau load (GB) | VRAM đỉnh @1k token (GB) | VRAM đỉnh @4k token (GB) | Token/s @1k | Từ chối đúng câu không có đáp án? |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | | | | | | |
| Qwen3-4B | | | | | | |
| Qwen2.5-7B-Instruct | | | | | | |
| Qwen3-8B | | | | | | |

Mức prompt nào báo `HẾT VRAM`: _điền_

## Nhận xét

- Mô hình lớn nhất chạy ổn trên 1 GPU T4: _điền_
- Chất lượng tiếng Việt, chỗ nào sai hoặc bịa: _điền ví dụ_
- Chọn mô hình nào cho các bước sau (QLoRA, RAG baseline) và vì sao: _điền_
