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

---

# Lần chạy 2 (2026-12-05): Qwen3-4B zero-shot trên tập val nội bộ ViQuAD

Notebook: `notebooks/02_zero_shot_val.ipynb`, code nhánh `main` sau PR #5 (`fa50121`). GPU: Tesla T4 (Kaggle).
W&B (project `vietnamese-qa-rag`): `gen-qwen3-4b-zeroshot-val300-k1` (run `zh6tgzv7`), `gen-qwen3-4b-zeroshot-val300-k3`
(run `plwizdh3`); mỗi run có bảng 300 câu trả lời (`predictions`).

**Thiết lập**

- 300 câu lấy ngẫu nhiên (seed 42) từ tập val nội bộ: 217 có đáp án, 83 không có đáp án. Tập val là 10% số bài của
  ViQuAD train (13 bài, danh sách **tạm** vì chưa có `data/splits/wiki_val_titles.txt` của T017). Không dùng
  `validation` gốc vì đó là tập test.
- Ngữ cảnh "truy hồi hoàn hảo": đoạn gốc của câu hỏi (đoạn vàng, hoặc đoạn bẫy với câu không có đáp án) + `k − 1`
  đoạn nhiễu ngẫu nhiên từ bài khác, xáo vị trí. Đo riêng khả năng đọc của LLM, là cận trên so với khi có retriever.
- Prompt và hậu xử lý lấy từ `configs/generation_qlora.yaml`; greedy, `max_new_tokens = 256`, tắt thinking.
- Chấm bằng `src/evaluation/hallucination_metrics.py` (T048): bỏ `[n]` và dấu câu, đáp án chuẩn phải là một dãy
  từ liên tiếp trong câu trả lời; từ chối = có cụm từ chối và không còn trích dẫn hợp lệ.

**Kết quả**

| Chỉ số | Tính trên | k = 1 | k = 3 |
|---|---|---|---|
| Chứa đáp án (`answer_containment`) | 217 câu có đáp án | 0,747 | 0,742 |
| Recall từ của đáp án ≥ 0,8 | 217 câu có đáp án | 0,876 | 0,866 |
| F1 theo từ (trung bình) | 217 câu có đáp án | 0,345 | 0,299 |
| Trích đúng đoạn vàng | 217 câu có đáp án | 0,995 | 0,972 |
| Từ chối nhầm | 217 câu có đáp án | 0,005 | 0,028 |
| Từ chối đúng | 83 câu không đáp án | 0,205 | 0,301 |
| **Trả lời bừa** | 83 câu không đáp án | **0,795** | **0,699** |
| Trích dẫn ngoài phạm vi | 300 câu | 0 | 0 |
| Số token prompt (trung bình) | | 367 | 856 |
| Giây / câu | | 4,89 | 6,03 |
| VRAM đỉnh (GB) | | 2,79 | 3,45 |

**Nhận xét**

- **Câu có đáp án: tốt ngay khi chưa fine-tune.** Gần như luôn ghi `[n]` đúng đoạn vàng (97–99,5%), không bịa số
  trích dẫn, hầu như không từ chối nhầm.
- **"Chứa đáp án" đánh giá thấp hơn thực tế.** Đáp án chuẩn của ViQuAD thường kèm chữ thừa ("**lên đến** 15.000.000
  người") hoặc mô hình diễn đạt khác thứ tự ("đồng hồ cát không bị ảnh hưởng bởi chuyển động của tàu"). Trong
  50–54 câu không chứa nguyên cụm, 27–28 câu vẫn chứa ≥ 80% số từ của đáp án. Cần chấm tay để biết tỉ lệ đúng thật.
- **F1 thấp (0,30–0,35) vì mô hình trả lời thành câu dài** (trung vị 29–33 từ), không phải vì sai: recall từ của đáp án
  trung bình 0,91 nhưng precision thấp. 73–82/300 câu có thêm câu thừa kiểu "Thông tin này được trích dẫn từ tài liệu [n]."
- **Điểm yếu chính là câu không có đáp án:** 70–80% vẫn bị trả lời. Trong các câu trả lời bừa đó, 45/66 (k = 1) và
  42/58 (k = 3) chứa đúng `plausible_answers` mà ViQuAD ghi sẵn: câu hỏi được sửa một chi tiết để đánh lừa, mô hình
  lấy luôn đáp án "nghe hợp lý" trong đoạn bẫy. Đây là lý do 30% dữ liệu QLoRA là mẫu từ chối.
- **k = 3 từ chối nhiều hơn k = 1** trên câu không có đáp án: ghép cặp theo câu, 9 câu chỉ từ chối ở k = 3, 1 câu chỉ
  từ chối ở k = 1 (McNemar chính xác, p ≈ 0,02). Giả thuyết chưa kiểm chứng: đoạn nhiễu khác chủ đề làm mô hình
  thận trọng hơn. Đổi lại, từ chối nhầm trên câu có đáp án tăng từ 1 lên 6 câu.
- **2 câu mỗi lần chạy mô hình trả lời bằng tiếng Trung** (ví dụ qid `0034-0026-0004`, có ở cả k = 1 và k = 3).
- **Chi phí:** câu từ chối mất 1,2–1,9 giây, câu trả lời mất 5–6 giây vì dài. Không câu nào chạm giới hạn 256 token.
  Với tốc độ này, chạy hết tập test (khoảng 4.400 câu) cho 2 hệ thống mất khoảng 12–15 giờ GPU.
- Giới hạn: 13 bài viết, 300 câu, một lần chạy; ngữ cảnh luôn chứa đoạn gốc.

# Lần chạy 3 (2026-12-05): QLoRA chạy thử 30 bước

`scripts/train_qlora.py --max-steps 30`, dữ liệu từ `scripts/build_qlora_data.py --temp-val-split` với đoạn nhiễu
ngẫu nhiên (6.000 mẫu train, 300 mẫu val, 30% mẫu từ chối). GPU: Kaggle T4 x2. Không log W&B (chạy thử).

| Số đo | Giá trị |
|---|---|
| Tham số huấn luyện | 11.796.480 (khớp số tính tay: 327.680 mỗi lớp × 36 lớp, ≈ 0,3%) |
| Tỉ lệ token có loss (`answer_token_ratio`) | 0,0196 |
| VRAM đỉnh (GPU 0, chuỗi ≤ 1536 token) | 10,35 GB |
| Thời gian | 2432 giây cho 30 bước (81 giây/bước) |
| `train_loss` trung bình 30 bước | 0,732 |
| `eval_loss` sau 30 bước (300 mẫu val) | 0,271 |

**Phát hiện: batch thật là 32 thay vì 16.** 30 bước xử lý 960 mẫu (0,395 mẫu/giây × 2432 giây; `epoch` = 0,16 =
960/6000). Nguyên nhân (xác nhận ở lần chạy 4 và trong mã nguồn `transformers`): `Trainer` tính batch mỗi lượt của bộ
nạp dữ liệu là `per_device_train_batch_size × số GPU` = 1 × 2 = 2, nhưng không bọc DataParallel cho mô hình 4-bit
("quantized models do not support DP"). Mỗi lượt vì vậy đưa 2 mẫu vào một mình GPU 0, và batch hiệu dụng là
2 × 16 bước tích lũy = 32, phụ thuộc số GPU của máy (Kaggle 2, Colab 1). Đã sửa: `gradient_accumulation_for` chia số
bước tích lũy cho số GPU để batch hiệu dụng luôn là 16.

# Lần chạy 4 (2026-12-05): QLoRA chạy thử 30 bước sau khi sửa batch

Cùng dữ liệu và lệnh như lần chạy 3, code `main` sau PR #7 (`0212d86`). Kaggle T4 x2.

| Số đo | Lần chạy 3 (batch 32) | Lần chạy 4 (batch 16) |
|---|---|---|
| Số GPU / bước tích lũy / batch hiệu dụng | 2 / 16 / 32 | 2 / 8 / 16 |
| Thời gian 30 bước | 2432 giây | 1195 giây |
| Giây / bước | 81,1 | 39,8 |
| Mẫu / giây | 0,395 | 0,402 |
| `epoch` sau 30 bước | 0,16 | 0,08 |
| VRAM đỉnh GPU 0 / GPU 1 | 10,35 GB / (chưa đo) | 10,30 GB / **0** |
| `train_loss` trung bình | 0,732 | 0,739 |
| `eval_loss` sau 30 bước | 0,271 | 0,285 |

- Batch hiệu dụng đúng 16. Tốc độ xử lý mẫu không đổi (khoảng 2,5 giây/mẫu), mỗi bước giờ chỉ còn một nửa số mẫu.
- **GPU 1 không được dùng** (VRAM đỉnh 0): mô hình 4-bit chỉ chạy trên GPU 0, mỗi lượt 2 mẫu. VRAM 10,3 GB là của lượt
  2 mẫu; trên máy 1 GPU (Colab) mỗi lượt 1 mẫu nên VRAM sẽ thấp hơn.
- `eval_loss` cao hơn lần 3 một chút vì mới thấy 480 mẫu thay vì 960.
- Ước lượng 1 epoch: 6.000 / 16 = 375 bước × 39,8 giây ≈ 4,1 giờ, cộng đánh giá val mỗi 200 bước (khoảng 3,5 phút
  mỗi lần).
