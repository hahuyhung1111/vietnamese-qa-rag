# Kết quả thử LLM 4-bit trên Kaggle

Người chạy: Hà Huy Hưng · Notebook: [notebooks/01_kaggle_llm_smoke_test.ipynb](../notebooks/01_kaggle_llm_smoke_test.ipynb)

Cấu hình: 4-bit NF4 + double quantization, compute float16, toàn bộ mô hình trên GPU 0, sinh greedy.

## Bảng kết quả

GPU: Tesla T4 (Kaggle, dùng 1 GPU) · Ngày chạy: 2026-11-08

Lưu ý khi đọc: "Token/s" là tốc độ tính cả thời gian xử lý prompt (prefill) chia cho số token sinh ra (tối đa 64), không phải tốc độ sinh thuần. Prompt càng dài thì phần prefill càng lớn nên số này giảm.

| Mô hình | Load (s) | VRAM sau load (GB) | VRAM đỉnh @1k token (GB) | VRAM đỉnh @4k token (GB) | Token/s @1k | Từ chối đúng câu không có đáp án? |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 36 | 1.07 | 1.27 (1075 token) | 3.13 (4139 token) | 16.3 | Không: trả lời lộn xộn, không dùng đúng câu từ chối (xem nhận xét) |
| Qwen3-4B | 53 | 2.49 | 3.07 (1079 token) | 8.12 (4143 token) | 10.6 | Có: đúng câu từ chối cố định (xem nhận xét) |
| Qwen2.5-7B-Instruct | 127 | 5.18 | 5.62 (1075 token) | 9.84 (4139 token) | 12.7 | Có: từ chối đúng ý nhưng thêm "về học phí mỗi tín chỉ", không đúng từng chữ câu cố định (xem nhận xét) |
| Qwen3-8B | 139 | 5.68 | 6.25 (1079 token) | 11.33 (4143 token) | 6.8 | Có: đúng câu từ chối cố định (xem nhận xét) |

Mức prompt nào báo `HẾT VRAM`: cả bốn mô hình đều không có mức nào hết VRAM tới khoảng 4140 token (T4 có khoảng 15 GB).

Chi tiết Qwen2.5-1.5B theo độ dài prompt:

| Prompt (token) | VRAM đỉnh (GB) | Token/s |
|---|---|---|
| 530 | 1.15 | 17.9 |
| 1075 | 1.27 | 16.3 |
| 2165 | 1.71 | 12.5 |
| 4139 | 3.13 | 7.6 |

Chi tiết Qwen3-4B theo độ dài prompt (W&B run: `llm-smoke-Qwen3-4B`, project `vietnamese-qa-rag`):

| Prompt (token) | VRAM đỉnh (GB) | Token/s |
|---|---|---|
| 534 | 2.71 | 11.2 |
| 1079 | 3.07 | 10.6 |
| 2060 | 4.13 | 8.5 |
| 4143 | 8.12 | 4.1 |

Chi tiết Qwen2.5-7B-Instruct theo độ dài prompt (W&B run: `llm-smoke-Qwen2.5-7B-Instruct`):

| Prompt (token) | VRAM đỉnh (GB) | Token/s |
|---|---|---|
| 530 | 5.40 | 13.9 |
| 1075 | 5.62 | 12.7 |
| 2165 | 6.61 | 8.1 |
| 4139 | 9.84 | 4.5 |

Chi tiết Qwen3-8B theo độ dài prompt:

| Prompt (token) | VRAM đỉnh (GB) | Token/s |
|---|---|---|
| 534 | 5.90 | 8.9 |
| 1079 | 6.25 | 6.8 |
| 2060 | 7.32 | 6.7 |
| 4143 | 11.33 | 3.2 |

VRAM đỉnh tăng nhanh hơn tỉ lệ thuận ở mức 4k token (gấp đôi prompt từ 2060 lên 4143 thì VRAM đỉnh gần gấp đôi, từ 4.13 lên 8.12 GB). Nguyên nhân chưa kiểm chứng. Khi QLoRA cần tính cả gradient nên sẽ tốn hơn nhiều, vì vậy huấn luyện nên dùng ngữ cảnh ngắn (khoảng 1k đến 2k token) và gradient checkpointing.

## Nhận xét

- Mô hình lớn nhất chạy ổn trên 1 GPU T4: Qwen3-8B (4-bit) chạy ổn tới 4143 token, VRAM đỉnh 11.33 GB trên T4 khoảng 15 GB (còn dư khoảng 3.7 GB, suy luận thôi, chưa tính huấn luyện).
- Qwen3-8B (tắt thinking): câu có đáp án đúng, có `[1]` ("Mỗi học kỳ chính, sinh viên được đăng ký tối đa 24 tín chỉ [1]."); câu không có đáp án trả đúng nguyên câu cố định. Chất lượng trên hai câu thử ngang Qwen3-4B, nhưng chậm hơn rõ (6.8 token/s @1k so với 10.6) và tốn hơn 3 GB VRAM ở 4k token.
- Qwen2.5-7B-Instruct: câu có đáp án trả lời đúng, ngắn gọn, có "[1]" ("Theo tài liệu [1], mỗi học kỳ chính sinh viên được đăng ký tối đa 24 tín chỉ."). Câu không có đáp án từ chối đúng ý nhưng không đúng từng chữ câu cố định: "Không tìm thấy thông tin trong tài liệu về học phí mỗi tín chỉ." Vì vậy hàm nhận diện từ chối nên khớp theo cụm "không tìm thấy thông tin", không so sánh chuỗi tuyệt đối. 7B load chậm hơn (127 s) và nặng hơn 4B khoảng 2.7 GB VRAM sau load, nhưng đo được 12.7 token/s @1k, nhanh hơn Qwen3-4B (10.6). Chênh lệch này chưa giải thích được (có thể do Qwen3-4B có 36 lớp so với 28 lớp của Qwen2.5-7B); mỗi cấu hình mới đo một lần nên chưa kết luận.
- Qwen3-4B (tắt chế độ thinking, `enable_thinking=False`): câu có đáp án trả lời đúng "24 tín chỉ", có ghi nguồn "Điều 5 [1]" đúng như prompt yêu cầu. Câu không có đáp án trả về đúng một câu "Không tìm thấy thông tin trong tài liệu." (10 token). Tốt hơn hẳn 1.5B ở hai điểm: có trích dẫn và từ chối sạch. Vẫn chỉ là 1 câu mỗi loại, chưa kết luận được về tỉ lệ; cần chạy trên tập đủ lớn (ViQuAD dev) mới có số.
- Chất lượng tiếng Việt, chỗ nào sai hoặc bịa: câu có đáp án ("Mỗi học kỳ chính... tối đa bao nhiêu tín chỉ?") trả lời đúng "24 tín chỉ" nhưng không ghi nguồn [1] như prompt yêu cầu. Câu không có đáp án ("Học phí mỗi tín chỉ là bao nhiêu tiền?") trả lời lộn xộn: sinh ra các nhãn lạ "[Từ khóa]", "[Dịch vụ]", lặp lại nội dung Điều 5, và chỉ ở cuối mới nói "không có thông tin về học phí". Không bịa ra con số học phí, nhưng cũng không làm đúng yêu cầu trả lời một câu từ chối. Mới thử 1 câu mỗi loại nên chưa kết luận được về tỉ lệ.
- Chọn mô hình nào cho các bước sau (QLoRA, RAG baseline) và vì sao: dự kiến **Qwen3-4B** làm mô hình chính. Cả 4B, 7B và 8B đều ghi nguồn và từ chối đúng trên hai câu thử, nên chất lượng không phân biệt được ở mức này; 4B nhẹ nhất (VRAM đỉnh 8.12 GB @4k, 2.49 GB sau load) nên còn nhiều chỗ cho gradient khi QLoRA và lặp thử nhanh hơn trong giới hạn giờ GPU Kaggle. 7B/8B dùng làm so sánh nếu còn thời gian. Đây là lựa chọn tạm, sẽ xác nhận bằng số đo trên ViQuAD dev (tỉ lệ từ chối đúng/nhầm, EM/F1) ở tuần 3 đến 4.
