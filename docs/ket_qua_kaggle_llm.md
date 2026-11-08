# Kết quả thử LLM 4-bit trên Kaggle

Người chạy: Hà Huy Hưng · Notebook: [notebooks/01_kaggle_llm_smoke_test.ipynb](../notebooks/01_kaggle_llm_smoke_test.ipynb)

Cấu hình: 4-bit NF4 + double quantization, compute float16, toàn bộ mô hình trên GPU 0, sinh greedy.

## Bảng kết quả

GPU: Tesla T4 (Kaggle, dùng 1 GPU) · Ngày chạy: 2026-11-08

Lưu ý khi đọc: "Token/s" là tốc độ tính cả thời gian xử lý prompt (prefill) chia cho số token sinh ra (tối đa 64), không phải tốc độ sinh thuần. Prompt càng dài thì phần prefill càng lớn nên số này giảm.

| Mô hình | Load (s) | VRAM sau load (GB) | VRAM đỉnh @1k token (GB) | VRAM đỉnh @4k token (GB) | Token/s @1k | Từ chối đúng câu không có đáp án? |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 36 | 1.07 | 1.27 (1075 token) | 3.13 (4139 token) | 16.3 | Không: trả lời lộn xộn, không dùng đúng câu từ chối (xem nhận xét) |
| Qwen3-4B | | | | | | |
| Qwen2.5-7B-Instruct | | | | | | |
| Qwen3-8B | | | | | | |

Mức prompt nào báo `HẾT VRAM`: Qwen2.5-1.5B không có mức nào hết VRAM tới 4139 token.

Chi tiết Qwen2.5-1.5B theo độ dài prompt:

| Prompt (token) | VRAM đỉnh (GB) | Token/s |
|---|---|---|
| 530 | 1.15 | 17.9 |
| 1075 | 1.27 | 16.3 |
| 2165 | 1.71 | 12.5 |
| 4139 | 3.13 | 7.6 |

## Nhận xét

- Mô hình lớn nhất chạy ổn trên 1 GPU T4: _chưa thử mô hình lớn hơn 1.5B_
- Chất lượng tiếng Việt, chỗ nào sai hoặc bịa: câu có đáp án ("Mỗi học kỳ chính... tối đa bao nhiêu tín chỉ?") trả lời đúng "24 tín chỉ" nhưng không ghi nguồn [1] như prompt yêu cầu. Câu không có đáp án ("Học phí mỗi tín chỉ là bao nhiêu tiền?") trả lời lộn xộn: sinh ra các nhãn lạ "[Từ khóa]", "[Dịch vụ]", lặp lại nội dung Điều 5, và chỉ ở cuối mới nói "không có thông tin về học phí". Không bịa ra con số học phí, nhưng cũng không làm đúng yêu cầu trả lời một câu từ chối. Mới thử 1 câu mỗi loại nên chưa kết luận được về tỉ lệ.
- Chọn mô hình nào cho các bước sau (QLoRA, RAG baseline) và vì sao: _điền_
