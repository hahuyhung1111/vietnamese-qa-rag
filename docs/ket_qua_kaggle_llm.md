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

# Lần chạy 5 (2026-12-05): QLoRA đầy đủ, 1 epoch

`notebooks/03_train_qlora.ipynb` với `RUN_MODE = "full"`, chạy nền (Save & Run All), code `main` `bb7aa37`
(sau PR #11 và #12). Kaggle T4 x2. W&B: run `qlora-qwen3-4b-r16-attn`.

**Dữ liệu** (`scripts/build_qlora_data.py --temp-val-split`, đoạn nhiễu ngẫu nhiên):

- Train 6.000 mẫu: 4.200 có đáp án, 1.200 câu không có đáp án, 600 mẫu bỏ đoạn vàng (từ chối 30%). Val 300 mẫu
  (210 / 60 / 30).
- Số đoạn mỗi mẫu 1–5: train {1: 1.207, 2: 1.216, 3: 1.216, 4: 1.365, 5: 996}.
- Đoạn nhiễu của mỗi tập chỉ lấy từ bài của chính tập đó: kho nhiễu train 3.641 đoạn (125 bài), val 460 đoạn
  (13 bài). Kiểm tra trên tệp dữ liệu tải về: 0/6.000 mẫu train có đoạn của bài val, 0/300 mẫu val có đoạn của bài
  train, 0 câu hỏi chung.

**Cấu hình:** LoRA r = 16, alpha = 32, dropout 0,05 trên `q/k/v/o_proj`; Qwen3-4B 4-bit NF4; `paged_adamw_8bit`,
learning rate 2e-4, warmup 3% (12 bước) rồi giảm tuyến tính về 0; batch hiệu dụng 16 (1 × 2 GPU × 8 bước tích lũy);
chuỗi ≤ 1.536 token; loss chỉ tính trên token câu trả lời.

| Số đo | Giá trị |
|---|---|
| Số bước / epoch | 375 / 1,0 |
| Tham số huấn luyện | 11.796.480 |
| Tỉ lệ token có loss (`answer_token_ratio`) | 0,0197 |
| Thời gian | 14.789 giây (4,1 giờ); 38,2 giây/bước không tính 2 lần đánh giá val (242 giây mỗi lần) |
| VRAM đỉnh GPU 0 / GPU 1 | 10,38 GB / 0 |
| `train_loss` trung bình cả epoch | 0,319 |
| `eval_loss` ở bước 200 | 0,2147 |
| `eval_loss` cuối (bước 375) | **0,1906** |

**Loss train theo giai đoạn** (log mỗi 10 bước):

| Bước | 10 | 20 | 20–100 | 110–200 | 210–370 |
|---|---|---|---|---|---|
| Loss (trung bình) | 2,785 | 0,472 | 0,307 | 0,248 | 0,225 |

**Nhận xét**

- **Mô hình học định dạng đầu ra rất nhanh:** loss giảm từ 2,79 (bước 10) xuống 0,47 (bước 20), tức sau khoảng 300
  mẫu. Câu trả lời mục tiêu ngắn và cố định dạng (`<đáp án> [i].` hoặc câu từ chối chuẩn), nên phần lớn loss ban đầu là
  do định dạng, không phải nội dung. `train_loss` trung bình 0,319 bị kéo lên bởi 10 bước đầu; từ bước 20 trở đi loss
  dao động 0,18–0,33.
- **Không có dấu hiệu overfit:** `eval_loss` tiếp tục giảm từ 0,215 (bước 200) xuống 0,191 (bước 375) và thấp hơn loss
  train cùng giai đoạn. Val gồm 13 bài không xuất hiện trong train (cả đoạn vàng lẫn đoạn nhiễu), nên đây là khả năng
  khái quát sang bài mới. Adapter cuối trùng với `checkpoint-375`.
- `eval_loss` 0,19 tính trên token câu trả lời, tương ứng perplexity khoảng 1,21 trên phần mô hình phải sinh.
- Tốc độ và VRAM khớp lần chạy thử 4 (39,8 giây/bước, 10,30 GB). Cả lần chạy vừa trong một phiên Kaggle.
- Bước tiếp theo: chạy `notebooks/02_zero_shot_val.ipynb` với `MODE = "qlora"` trên cùng 300 câu và ngữ cảnh với
  zero-shot (lần chạy 2) để so sánh từng câu.

# Lần chạy 6 (2026-12-07): QLoRA trên val nội bộ, so với zero-shot

`notebooks/02_zero_shot_val.ipynb` với `MODE = "qlora"`: Qwen3-4B 4-bit + adapter của lần chạy 5, cùng 300 câu và
**cùng ngữ cảnh từng câu** với zero-shot (lần chạy 2; notebook kiểm tra trùng `qid` và `context_ids` trước khi so).
Chấm bằng `src/evaluation/hallucination_metrics.py`. Kaggle T4. W&B: `gen-qwen3-4b-qlora-val300-k1`, `-k3`.

| Chỉ số | Tính trên | Zero-shot k=1 | **QLoRA k=1** | p | Zero-shot k=3 | **QLoRA k=3** | p |
|---|---|---|---|---|---|---|---|
| **Trả lời bừa** | 83 câu không đáp án | 0,795 | **0,205** | 3,6e-15 | 0,699 | **0,253** | 1,5e-11 |
| Từ chối đúng | 83 câu không đáp án | 0,205 | 0,795 | 3,6e-15 | 0,301 | 0,747 | 1,5e-11 |
| Chứa đáp án | 217 câu có đáp án | 0,747 | 0,751 | 1,0 | 0,742 | 0,737 | 1,0 |
| Từ chối nhầm | 217 câu có đáp án | 0,005 | 0,097 | 1,9e-6 | 0,028 | 0,092 | 0,0066 |
| Trích đúng đoạn vàng | 217 câu có đáp án | 0,995 | 0,903 | 1,9e-6 | 0,972 | 0,908 | 0,0066 |
| F1 theo từ | 217 câu có đáp án | 0,345 | **0,782** | | 0,298 | **0,779** | |
| Số từ mỗi câu trả lời | câu được trả lời | 32,9 | 9,0 | | 39,8 | 9,1 | |
| Trích dẫn ngoài phạm vi | 300 câu | 0 | 0 | | 0 | 0 | |
| Giây / câu | 300 câu | 4,89 | 2,13 | | 6,03 | 2,63 | |
| VRAM đỉnh (GB) | | 2,79 | 2,83 | | 3,45 | 3,49 | |

p: kiểm định McNemar chính xác hai phía trên các câu mà hai hệ thống cho kết quả khác nhau.

**Nhận xét**

- **Trả lời bừa giảm từ 79,5% xuống 20,5% (k=1) và từ 69,9% xuống 25,3% (k=3)**, có ý nghĩa thống kê rất rõ. Trên
  câu không có đáp án, mọi câu zero-shot đã từ chối thì QLoRA cũng từ chối (0 câu đổi chiều ngược lại ở cả k=1 và k=3).
- **Đổi lại, từ chối nhầm tăng từ 0,5% lên 9,7% (k=1) và từ 2,8% lên 9,2% (k=3)**: 21 và 20 câu có đáp án bị từ
  chối. Trích đúng đoạn vàng giảm đúng bằng số câu này, vì câu từ chối không trích dẫn. Một số câu bị từ chối nhầm có
  đáp án dài hoặc câu hỏi viết lỗi ("Sự đa dạng về trung tâm ngoại ngữ … như thế nào?", "Quốc gia nào? chấp nhận …").
- **Chứa đáp án giữ nguyên** (p = 1,0) dù có thêm câu bị từ chối: trên các câu được trả lời, tỉ lệ chứa đáp án tăng
  từ 0,750 lên 0,832 (k=1) và từ 0,763 lên 0,812 (k=3). EM trên câu có đáp án đạt 0,562 / 0,548 (zero-shot gần 0).
- **Câu trả lời ngắn và đúng định dạng:** 100% đầu ra là `<đáp án> [i].` hoặc đúng câu từ chối chuẩn; trung bình 9 từ
  so với 33–40 từ. F1 vì vậy tăng từ 0,30–0,35 lên 0,78. Không còn câu trả lời bằng tiếng Trung (zero-shot có 2 câu
  mỗi lần chạy).
- **Nhanh gấp 2,3 lần** (2,1–2,6 giây/câu) vì câu trả lời ngắn; adapter chỉ thêm khoảng 0,04 GB VRAM.
- Nhiều câu "không chứa đáp án" khi được trả lời là lệch ranh giới đáp án: mô hình bỏ chữ thừa của đáp án chuẩn
  ("15.000.000 người" so với "lên đến 15.000.000 người") hoặc cắt ngắn một liệt kê.

# Lần chạy 7 (2026-12-07/08): ablation tỉ lệ mẫu từ chối 20%

Mục đích: xem giảm tỉ lệ mẫu từ chối trong dữ liệu huấn luyện có giảm được từ chối nhầm mà không làm tăng trả lời bừa
hay không. Mọi thứ giữ như lần chạy 5 và 6, chỉ đổi tỉ lệ mẫu từ chối từ 30% xuống 20%.

**Huấn luyện** (`notebooks/03_train_qlora.ipynb`, `RUN_MODE = "full"`, code `main` `de96e07`, Kaggle T4 x2, W&B
`qlora-qwen3-4b-r16-attn`): thêm override `qlora_data.refusal_natural_ratio=0.15`,
`qlora_data.refusal_drop_gold_ratio=0.05`. Train 6.000 mẫu: 4.800 có đáp án, 900 câu không có đáp án, 300 mẫu bỏ đoạn
vàng (`refusal_ratio` = 0,2); val 300 mẫu cùng tỉ lệ. Cùng cấu hình LoRA, 375 bước, 1 epoch.

| Số đo | Giá trị |
|---|---|
| Thời gian | 12.756 giây (3,5 giờ) |
| VRAM đỉnh | 10,38 GB |
| `train_loss` trung bình cả epoch | 0,315 |
| `eval_loss` cuối | 0,2122 |

`eval_loss` không so trực tiếp với 0,1906 của lần chạy 5: tập val 300 mẫu cũng đổi tỉ lệ, mà câu từ chối có dạng cố
định nên loss thấp; bớt câu từ chối thì loss trung bình tăng.

**Đánh giá** (`notebooks/02_zero_shot_val.ipynb`, `MODE = "qlora"`): cùng 300 câu và cùng ngữ cảnh từng câu với lần
chạy 2 và 6 (kiểm tra trùng `qid` và `context_ids`); notebook xác nhận 0/300 câu đánh giá nằm trong dữ liệu huấn luyện.
p: McNemar chính xác hai phía, so trực tiếp từng câu giữa adapter 30% (lần chạy 6) và adapter 20%.

| Chỉ số | Tính trên | 30% k=1 | 20% k=1 | p | 30% k=3 | 20% k=3 | p |
|---|---|---|---|---|---|---|---|
| **Trả lời bừa** | 83 câu không đáp án | **0,205** | 0,398 | 0,00015 | **0,253** | 0,410 | 0,001 |
| Từ chối nhầm | 217 câu có đáp án | 0,097 | **0,060** | 0,039 | 0,092 | **0,037** | 0,004 |
| Chứa đáp án | 217 câu có đáp án | 0,751 | 0,788 | 0,12 | 0,737 | 0,783 | 0,041 |
| Trích đúng đoạn vàng | 217 câu có đáp án | 0,903 | 0,940 | | 0,908 | 0,963 | |
| Đúng tổng (chứa đáp án hoặc từ chối đúng) | 300 câu | 0,763 | 0,737 | 0,26 | 0,740 | 0,730 | 0,74 |
| F1 theo từ | 217 câu có đáp án | 0,782 | 0,802 | | 0,779 | 0,806 | |
| Số từ mỗi câu trả lời | câu được trả lời | 9,0 | 9,3 | | 9,1 | 9,6 | |
| Trích dẫn ngoài phạm vi | 300 câu | 0 | 0 | | 0 | 0 | |
| Giây / câu | 300 câu | 2,13 | 2,28 | | 2,63 | 2,81 | |

So với zero-shot (lần chạy 2), adapter 20% vẫn giảm trả lời bừa từ 0,795 xuống 0,398 (k=1, p = 2,3e-10) và từ 0,699
xuống 0,410 (k=3, p = 3,0e-6).

**Nhận xét**

- **Tỉ lệ mẫu từ chối điều khiển đánh đổi giữa hai loại lỗi.** Giảm từ 30% xuống 20%: k=1 bớt 8 câu từ chối nhầm
  (21 → 13) nhưng thêm 16 câu trả lời bừa (17 → 33); k=3 bớt 12 câu từ chối nhầm, thêm 13 câu trả lời bừa. Cả hai chiều
  đều có ý nghĩa thống kê.
- **Đúng tổng không khác** (p = 0,26 và 0,74): giảm tỉ lệ chỉ chuyển lỗi từ loại này sang loại kia.
- **Chọn adapter 30% (lần chạy 5) làm mô hình chính.** Đề tài đo ảo giác bằng tỉ lệ trả lời bừa trên câu không có đáp
  án; trong RAG, câu trả lời sai kèm trích dẫn nguy hiểm hơn câu từ chối. Lựa chọn dựa trên val nội bộ, không dùng tập
  test. Khi gắn adapter từ output notebook 03 trên Kaggle, chọn version của lần chạy 5 (`eval_loss` 0,1906).
