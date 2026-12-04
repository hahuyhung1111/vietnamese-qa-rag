# Phase 0 Research: Hệ thống Hỏi đáp Tiếng Việt Đa miền (Extractive QA & RAG)

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02 | **Spec**: [spec.md](./spec.md)

Tài liệu này tổng hợp các quyết định kỹ thuật giải quyết toàn bộ điểm cần làm rõ từ phần *Technical Context* trước khi thiết kế hợp đồng dữ liệu và giao diện lập trình.

---

## 1. Chiến lược Tách từ Tiếng Việt & Căn chỉnh Offset Span cho `PhoBERT-base-v2`

- **Decision**: Sử dụng `py_vncorenlp` (RDRSegmenter) làm bộ tách từ chuẩn cho `vinai/phobert-base-v2` (hỗ trợ cấu hình dự phòng `underthesea.word_tokenize(..., format="text")` trên môi trường không có Java/JVM), kết hợp mô-đun tự cài đặt `src/qa/span_alignment.py` để xây dựng bảng ánh xạ hai chiều `raw_char_idx <-> segmented_char_idx` và đối chiếu chuỗi token BPE (`@@`) của `PhobertTokenizer` về offset ký tự trong văn bản gốc.
- **Rationale**: `vinai/phobert-base-v2` được tiền huấn luyện trên ngữ liệu tiếng Việt tách từ bằng VnCoreNLP (nối âm tiết bằng dấu `_`, ví dụ `"học_sinh"`), trong khi `PhobertTokenizer` trong `transformers` là slow tokenizer nên không hỗ trợ `return_offsets_mapping=True`. Khi tách từ, chuỗi văn bản thay đổi số lượng ký tự (do dấu `_` và chuẩn hóa khoảng trắng quanh dấu câu), vì vậy thuật toán căn chỉnh offset tự cài đặt giúp (a) gán chính xác nhãn vị trí token `(start_position, end_position)` khi huấn luyện, và (b) khôi phục nguyên văn chuỗi đáp án gốc không chứa dấu `_` khi suy luận để tính `EM`/`F1` công bằng với `FacebookAI/xlm-roberta-base`.
- **Alternatives considered**:
  - Gọi `return_offsets_mapping=True` từ Fast Tokenizer của HuggingFace: gây lỗi `NotImplementedError` với `PhobertTokenizer`.
  - Chấm `EM`/`F1` trực tiếp trên chuỗi có dấu `_`: làm sai lệch độ đo so với đáp án chuẩn tiếng Việt nguyên bản và không tương thích với `XLM-R` hay LLM.

---

## 2. Cửa sổ Trượt (`max_len`/`stride`) & Hậu xử lý SQuAD 2.0 cho Đoạn văn dài

- **Decision**: Thiết lập `max_len=256, stride=64` cho `vinai/phobert-base-v2` (do giới hạn kiến trúc `max_position_embeddings=258`) và `max_len=384, stride=128` cho `FacebookAI/xlm-roberta-base` (cho phép khảo sát ablation qua cấu hình YAML). Tự cài đặt cơ chế cửa sổ trượt trong `src/qa/sliding_window.py` chỉ xét các token thuộc ngữ cảnh (`sequence_ids == 1`), gán nhãn mục tiêu `(0, 0)` tại token `<s>` khi đáp án nằm ngoài cửa sổ hiện tại hoặc `is_impossible=True`. Ở bước suy luận (`src/qa/postprocess.py`), tự cài đặt bộ chọn span theo chuẩn SQuAD 2.0: tính độ chênh lệch điểm null $\Delta = \min_{w} \big(s_{\text{start}}^{(w)}(0) + s_{\text{end}}^{(w)}(0)\big) - \max_{w,\, i \le j,\, j-i+1 \le L_{\max}} \big(s_{\text{start}}^{(w)}(i) + s_{\text{end}}^{(w)}(j)\big)$ trên toàn bộ các cửa sổ của cùng một câu hỏi, và kết luận `"không có đáp án"` khi $\Delta > \tau_{\text{null}}$ (ngưỡng $\tau_{\text{null}}$ chỉ được dò duy nhất trên tập `wiki_val` nội bộ).
- **Rationale**: Ngăn lỗi vượt quá `max_position_embeddings` của PhoBERT, đảm bảo đáp án nằm vắt ngang ranh giới cửa sổ vẫn được giữ nguyên vẹn ít nhất trong một cửa sổ nhờ `stride`, và tối ưu được sự cân bằng giữa hai nhóm có đáp án / không có đáp án thay vì dựa vào ngưỡng softmax thô.
- **Alternatives considered**:
  - Cắt cụt cứng văn bản với `truncation="only_second"`: bỏ sót toàn bộ đáp án nằm ở cuối các điều luật hoặc bài viết dài.
  - Dùng ngưỡng cố định $\tau_{\text{null}} = 0.0$ hoặc ngưỡng xác suất `0.5`: làm sai lệch tỷ lệ dự đoán trên tập UIT-ViQuAD 2.0 vốn có ~30–32% mẫu không có đáp án.

---

## 3. Truy hồi Từ khóa Thưa BM25 & Hợp nhất Thứ hạng Hybrid RRF Tự cài đặt

- **Decision**: Tự cài đặt hoàn toàn `BM25Retriever` trong `src/retrieval/bm25.py` sử dụng chỉ mục ngược `dict[term, list[tuple[doc_idx, tf]]]`, mảng độ dài tài liệu và công thức Okapi BM25 với $\text{IDF}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$, mặc định $k_1 = 1.5, b = 0.75$, hỗ trợ cấu hình hoán đổi hai chế độ tách từ (`syllable` theo âm tiết/từ đơn và `word` qua `underthesea`/`py_vncorenlp`). Tự cài đặt `HybridRRFRetriever` trong `src/retrieval/hybrid.py` theo công thức Reciprocal Rank Fusion có trọng số:
  $$\text{Score}_{\text{RRF}}(d) = w_{\text{bm25}} \cdot \frac{1}{k_{\text{rrf}} + r_{\text{bm25}}(d)} + w_{\text{dense}} \cdot \frac{1}{k_{\text{rrf}} + r_{\text{dense}}(d)}$$
  với $k_{\text{rrf}} = 60$ mặc định và trọng số khảo sát qua YAML.
- **Rationale**: Điểm số BM25 không bị chặn trên trong khi cosine similarity của Dense nằm trong $[-1, 1]$; dùng thứ hạng nghịch đảo RRF giúp hợp nhất ổn định không bị lệch thang đo, đồng thời giữ thế mạnh khớp chính xác số hiệu điều luật/thuật ngữ chuyên ngành của BM25 kết hợp với hiểu ngữ nghĩa của Dense trên miền Bách khoa và Pháp luật.
- **Alternatives considered**:
  - Dùng gói `rank_bm25`: vi phạm trực tiếp Nguyên tắc I (Academic Core Ownership) trong Hiến pháp.
  - Cộng tuyến tính điểm thô chuẩn hóa min-max: dễ bị méo khi một tài liệu chứa cụm từ khóa hiếm tạo điểm BM25 ngoại lai rất lớn.

---

## 4. Truy hồi Ngữ nghĩa Dày (Zero-shot `bge-m3` & DPR `PhoBERT-base-v2` Tự huấn luyện) + Reranker

- **Decision**: Triển khai hai cấu hình Dense trong `src/retrieval/dense.py` và `src/retrieval/dpr_trainer.py` sử dụng chỉ mục `faiss.IndexFlatIP` trên vector đã chuẩn hóa L2:
  1. **Dense Zero-shot**: Dùng backbone đa ngôn ngữ `BAAI/bge-m3` (tối đa 512 token, suy luận batch với `fp16` trên GPU rồi lưu chỉ mục `.faiss` ngoài Git).
  2. **Bi-encoder DPR tự huấn luyện**: Khởi tạo hai nhánh (query encoder và passage encoder tách biệt hoặc chia sẻ trọng số cấu hình qua YAML) từ `vinai/phobert-base-v2` (`max_len=256`, tách từ đầu vào, mean pooling chuẩn hóa L2). Tự cài vòng lặp huấn luyện với hàm mất mát **InfoNCE Contrastive Loss**:
     $$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\big(\text{sim}(q_i, p_i^+)/\tau\big)}{\sum_{j=1}^{B} \exp\big(\text{sim}(q_i, p_j^+)/\tau\big) + \sum_{m=1}^{M} \exp\big(\text{sim}(q_i, p_{i,m}^-)/\tau\big)}$$
     kết hợp **in-batch negatives** (mọi $p_j^+$ của câu khác trong lô) và **1–2 BM25 hard negatives** (khai thác từ tập `train` sạch cùng miền), huấn luyện `fp16` với `gradient_accumulation_steps` để vừa ngân sách 15 GB VRAM.
  3. **Cross-encoder Reranker (`src/retrieval/reranker.py`)**: Dùng `BAAI/bge-reranker-v2-m3` xếp hạng lại top-50 ứng viên từ `HybridRRFRetriever` bằng cặp `(query, title + "\n" + text)`.
- **Rationale**: Cho phép so sánh công bằng giữa biểu diễn đa ngôn ngữ hiện đại (zero-shot `bge-m3`) với Bi-encoder tiếng Việt tự huấn luyện chuẩn DPR. Với quy mô ~80k–120k chunk, `IndexFlatIP` chiếm chưa tới 400 MB RAM và tìm kiếm chính xác tuyệt đối không mất Recall như chỉ mục xấp xỉ.
- **Alternatives considered**:
  - Chỉ dùng in-batch negatives không có BM25 hard negatives: mô hình khó phân biệt các điều luật/bài Wikipedia gần chủ đề.
  - Dùng `IndexIVFPQ` phức tạp: không cần thiết ở quy mô <200k chunk và làm suy giảm chỉ số `Recall@k`.

---

## 5. Chống Rò rỉ Dữ liệu & Chiến lược Phân đoạn Giữ Tiêu đề Đa miền

- **Decision**: Áp dụng quy trình xây dựng kho `src/retrieval/corpus_builder.py` và `src/retrieval/chunker.py` theo đúng ranh giới dữ liệu của Hiến pháp:
  - **Miền Bách khoa (`wiki`)**: Đóng băng tập `validation` gốc của `UIT-ViQuAD 2.0` làm `wiki_test.jsonl`; nhóm tập `train` gốc theo `title` bài viết rồi tách 10% số bài viết làm `wiki_val.jsonl` (bảo đảm giao tập `title` giữa `train` và `val` bằng rỗng); trộn thêm bài viết từ `wikimedia/wikipedia` (`20231101.vi`) làm nhiễu sau khi lọc bỏ toàn bộ tiêu đề trùng với ViQuAD.
  - **Miền Pháp luật (`law`)**: Trên `Zalo AI Legal`, khử trùng lặp bản ghi trong `queries.jsonl`, loại bỏ 100% câu hỏi xuất hiện đồng thời ở `qrels_train` và `qrels_test`, đóng băng `qrels_test` đã lọc làm `law_test.jsonl` và tách 10% truy vấn từ `train` sạch làm `law_val.jsonl`.
  - **Miền Giáo dục (`edu`, mở rộng cho demo)**: Phân tích văn bản quy chế đào tạo ĐHQGHN (từ PDF/HTML sang text sạch) theo cấu trúc Chương/Điều.
  - **Phân đoạn bảo toàn tiêu đề**: Chia văn bản dài theo cửa sổ âm tiết (`chunk_size` khảo sát 256/384/512 âm tiết, `overlap=50`), luôn gán trường `title` chứa tiêu đề bài viết hoặc `"<Tên văn bản> - <Chương/Điều>"` cho mọi đoạn cắt và tiền tố hóa tiêu đề khi lập chỉ mục BM25/Dense.
- **Rationale**: Loại bỏ triệt để rò rỉ ngữ cảnh hoặc truy vấn xuyên tập, đồng thời xử lý trường hợp biên điều luật/quy chế bị cắt rời mất ngữ cảnh tên điều khoản.
- **Alternatives considered**:
  - Chia ngẫu nhiên câu hỏi ở ViQuAD và giữ nguyên 24 câu trùng ở Zalo Legal: vi phạm Nguyên tắc II và làm sai lệch thực nghiệm.

---

## 6. Mô hình Sinh RAG & Tinh chỉnh QLoRA trong Ngân sách 1 GPU Tesla T4 15–16 GB

- **Decision**: Sử dụng `Qwen/Qwen3-4B` làm mô hình sinh chính với tham số `enable_thinking=False` trong `tokenizer.apply_chat_template`, nạp lượng tử hóa 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_compute_dtype=torch.float16`), hỗ trợ chuyển đổi qua YAML sang `Qwen/Qwen2.5-7B-Instruct` để đối chiếu. Dữ liệu huấn luyện QLoRA (`src/generation/qlora_dataset.py`) sinh từ `ViQuAD train` sạch (và/hoặc `Zalo train` sạch) dưới dạng $k$ đoạn truy hồi ngẫu nhiên đều trong `[k_min, k_max] = [1, 5]` từ BM25/DPR (xáo trộn vị trí đoạn đúng, kèm tổng cộng **30%** mẫu bắt buộc từ chối: mặc định **20%** câu `is_impossible` tự nhiên + **10%** mẫu bỏ đoạn vàng). Tinh chỉnh bằng `PEFT` (`r=16, lora_alpha=32, lora_dropout=0.05` trên `q_proj, k_proj, v_proj, o_proj`; bài QLoRA cho thấy gắn LoRA vào mọi lớp tuyến tính, gồm cả MLP `gate_proj, up_proj, down_proj`, thường cho kết quả tốt hơn, nên đây là thí nghiệm so sánh sẽ chạy nếu lần chạy đầu trên Kaggle/Colab T4 còn dư VRAM và thời gian GPU; khi đổi phải sửa `lora.target_modules` trong config và cập nhật mục này), bật `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, độ dài chuỗi tối đa `max_seq_len = 1536` token (mẫu vượt giới hạn rút bớt đoạn nhiễu thay vì cắt câu trả lời mục tiêu; `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`) và đặt `labels = -100` trên toàn bộ token thuộc prompt/ngữ cảnh để chỉ tối ưu loss trên phần phản hồi của assistant.
- **Rationale**: Dựa trên số liệu đo đạc thực tế trên Kaggle T4 (`docs/ket_qua_kaggle_llm.md`), `Qwen3-4B` (tắt thinking) chỉ tiêu tốn 2.49 GB sau khi load và 3.07–4.13 GB ở 1k–2k token, cho phép chừa đủ bộ nhớ cho activation và trạng thái optimizer của QLoRA trong ngưỡng 15 GB VRAM, đồng thời tuân thủ tốt định dạng trích dẫn `[1]` và câu từ chối ngay cả trước khi tinh chỉnh.
- **Alternatives considered**:
  - Dùng `Qwen2.5-1.5B-Instruct` làm mô hình chính: kết quả thử nghiệm sơ bộ cho thấy hay bỏ sót trích dẫn `[1]` và trả lời lộn xộn ở mẫu không có đáp án.
  - Bật chế độ `thinking` mặc định của Qwen3: tiêu tốn nhiều token suy luận trung gian, chậm và dễ vượt giới hạn độ dài phản hồi.

---

## 7. Hậu xử lý Trích dẫn, Nhận diện Từ chối Ngữ nghĩa & Kiểm định Ảo giác

- **Decision**:
  - `src/generation/citation_parser.py`: Dùng biểu thức chính quy trích các chỉ số `[n]` (`\[(\d+)\]`), lọc bỏ mọi chỉ số $n < 1$ hoặc $n > |\text{contexts}|$, khử trùng lặp giữ nguyên thứ tự xuất hiện để ánh xạ sang `cited_ids`. Nhận diện trạng thái từ chối sau chuẩn hóa Unicode NFC + chữ thường bằng danh sách cụm từ chối tiếng Việt có kiểm soát (như `"không tìm thấy thông tin"`, `"không có thông tin trong tài liệu"`, `"tài liệu không đề cập"`, `"không đủ thông tin"`, `"không có căn cứ"`) cùng thông điệp hướng dẫn câu hỏi rỗng (`"vui lòng nhập câu hỏi"`), và bắt buộc gán `cited_ids = []` khi từ chối.
  - `src/evaluation/hallucination_metrics.py`: Tính `EM`/`F1` và chỉ số chính **Chứa đáp án (`Answer Containment`)** sau khi bỏ ký hiệu `[n]` và chuẩn hóa trên miền Bách khoa (ưu tiên dùng hàm từ `src/evaluation/qa_metrics.py` với cơ chế `ImportError` fallback nội bộ để `US3` luôn chạy kiểm thử độc lập khi `US2` chưa merge), `Citation Precision/Recall` so với `positive_ids` trên miền Pháp luật, tỷ lệ trả lời bừa (False Answer Rate trên `is_impossible=True`) và tỷ lệ từ chối nhầm (False Abstention Rate trên câu có đáp án). Đo **Faithfulness** tự động cục bộ trên GPU bằng mô hình NLI đa ngôn ngữ `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (tính xác suất entailment giữa các câu khẳng định trong đáp án không tính phần trích dẫn với tập đoạn văn `cited_ids`, hỗ trợ tùy chọn LLM-as-judge), và xuất **100 mẫu ghép cặp** (`50` câu hỏi phân tầng: `25` wiki có đáp án + `15` wiki không đáp án + `10` law × `2` hệ thống `zero_shot`/`qlora`, trong đó `30` mẫu đánh dấu `double_annotated=True`) ra JSONL/CSV phục vụ chấm tay.
- **Rationale**: Khắc phục lỗi phổ biến của LLM là sinh trích dẫn vượt phạm vi `[6]` khi chỉ truyền 5 đoạn hoặc diễn đạt từ chối mở rộng theo chủ đề (như quan sát trên `Qwen2.5-7B-Instruct` ở `docs/ket_qua_kaggle_llm.md`); mô hình NLI nhỏ gọn (~1 GB VRAM) giúp tự động hóa hoàn toàn kiểm định độ trung thực ngoại tuyến trên 1 GPU T4.
- **Alternatives considered**:
  - So sánh chuỗi tuyệt đối `answer == "Không tìm thấy thông tin trong tài liệu."`: đánh giá sai thành trả lời bừa đối với các câu từ chối tự nhiên hợp lệ.
  - Bắt buộc gọi API LLM thương mại bên ngoài để chấm Faithfulness: phá vỡ tính tự chủ, tốn chi phí và không tái lập được khi hết hạn mức API.

---

## 8. Chiến lược Chống Xung đột Git & Chạy thử Độc lập Bằng Giả lập Chuẩn Hợp đồng

- **Decision**: Phân định ranh giới sở hữu tệp rõ ràng cho từng thành viên trên toàn bộ `src/`, `configs/`, `scripts/` và `tests/`:
  - **TV2 (Nguyễn Bảo Duy)**: `src/retrieval/*`, `src/evaluation/retrieval_metrics.py`, `configs/{corpus,retrieval}.yaml`, `scripts/{build_corpus,train_dpr,eval_retrieval}.py`, `tests/{contract/test_retrieval_contract.py,unit/test_retrieval_unit.py}`.
  - **TV1 (Trần Trung Hiếu)**: `src/qa/*`, `src/evaluation/qa_metrics.py`, `configs/{qa_xlmr,qa_phobert}.yaml`, `scripts/{train_qa,eval_qa}.py`, `tests/{contract/test_qa_contract.py,unit/test_qa_unit.py}`.
  - **TV3 (Hà Huy Hưng)**: `src/generation/*`, `src/demo/*`, `src/evaluation/hallucination_metrics.py`, `configs/{generation_qlora,demo}.yaml`, `scripts/{build_qlora_data,train_qlora,eval_rag,run_demo}.py`, `tests/{contract/test_generation_contract.py,unit/test_generation_unit.py}`.
  - **Hợp đồng & Giả lập dùng chung ổn định**: `src/runtime.py`, `tests/mocks.py`, `tests/fixtures/mock_{corpus,wiki_eval,law_eval}.jsonl` được khởi tạo một lần ở pha nền tảng, cung cấp `MockRetriever`, `MockReader` và bộ dữ liệu mẫu nhỏ phủ đủ câu có đáp án, không có đáp án và văn bản dài để bất kỳ thành viên nào cũng chạy kiểm thử độc lập trước khi ghép nối.
- **Rationale**: Loại bỏ điểm nóng xung đột Git ở các tệp đánh giá hay cấu hình dùng chung, đúng với yêu cầu tách file của người dùng và quy trình làm việc song song 3 thành viên.
- **Alternatives considered**:
  - Gom toàn bộ metric vào một tệp `src/evaluation/metrics.py` và một cấu hình `configs/config.yaml`: gây xung đột merge liên tục khi cả 3 thành viên cùng cập nhật.

---

## 9. Điều khiển Thí nghiệm qua YAML, Cố định Seed & Theo dõi trên Weights & Biases

- **Decision**: Cung cấp một mô-đun phẳng duy nhất `src/runtime.py` gồm `load_config(path)`, `set_seed(seed)` (cố định `random`, `numpy`, `torch`, `torch.cuda`, `transformers`) và `init_wandb(cfg)` (tôn trọng biến môi trường `WANDB_MODE=offline` hoặc cờ `wandb.enabled: false` khi chạy unit test). Mọi script dưới `scripts/` đều nhận `--config configs/<name>.yaml` làm nguồn chân lý duy nhất cho siêu tham số, đường dẫn dữ liệu và ngưỡng quyết định.
- **Rationale**: Đảm bảo tuân thủ Nguyên tắc V (tái lập trên 1 GPU) và Nguyên tắc III (giữ đúng 5 gói thư mục dưới `src/`, không đẻ thêm thư mục `src/utils/` hay `src/common/`).
- **Alternatives considered**:
  - Tạo thêm gói `src/utils/` hoặc `src/core/`: tạo ra phân hệ thứ 6 trái với quy định cấu trúc cố định 5 phân hệ dưới `src/` trong Hiến pháp.
