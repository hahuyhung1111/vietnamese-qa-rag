# Contract: Định dạng Dữ liệu JSONL & Quy tắc Chống Rò rỉ

**Branch**: `001-vietnamese-qa-rag` | **Date**: 2026-12-02

Tài liệu này khóa cứng cấu trúc tệp JSONL trao đổi giữa các phân hệ `src/retrieval/`, `src/qa/`, `src/generation/`, `src/evaluation/` và `src/demo/`. Mọi tệp dữ liệu thực nằm dưới `data/` (không commit vào Git); bản mẫu giả lập nằm tại `tests/fixtures/`.

---

## 1. Hợp đồng `corpus.jsonl`

- **Đường dẫn thực**: `data/processed/corpus.jsonl`
- **Đường dẫn giả lập**: `tests/fixtures/mock_corpus.jsonl`
- **Định dạng**: UTF-8, mỗi dòng là một đối tượng JSON hợp lệ (JSON Lines).

### Schema mỗi dòng (`CorpusChunk`)

| Trường | Kiểu | Bắt buộc | Quy tắc |
|---|---|---|---|
| `id` | `string` | Có | Duy nhất toàn cục, định dạng `<domain>_<doc_id>_<chunk_idx>` |
| `title` | `string` | Có | Tiêu đề bài viết hoặc `<Tên văn bản> - <Chương/Điều>`; bảo toàn trên mọi chunk cắt ra từ cùng văn bản |
| `text` | `string` | Có | Nội dung đoạn văn bản đã chuẩn hóa Unicode NFC, không rỗng |
| `domain` | `string` | Có | Chỉ nhận một trong `["wiki", "law", "edu"]` |
| `source` | `string` | Có | Tên nguồn dữ liệu hoặc URL văn bản gốc |

### Ví dụ hợp lệ

```json
{"id": "wiki_00042_0", "title": "Đại học Quốc gia Hà Nội", "text": "Đại học Quốc gia Hà Nội là một trong hai đại học quốc gia của Việt Nam, được thành lập theo Nghị định 97/CP ngày 10 tháng 12 năm 1993.", "domain": "wiki", "source": "taidng/UIT-ViQuAD2.0"}
{"id": "law_01824_1", "title": "Luật Giáo dục đại học - Điều 38", "text": "Điều 38. Học phí và chi phí dịch vụ đào tạo. 1. Học phí là khoản tiền mà người học phải nộp để bù đắp một phần hoặc toàn bộ chi phí đào tạo...", "domain": "law", "source": "GreenNode/zalo-ai-legal-text-retrieval-vn"}
{"id": "edu_qd3626_d5_0", "title": "Quy chế đào tạo ĐHQGHN (QĐ 3626) - Điều 5", "text": "Điều 5. Khối lượng học tập tối thiểu và tối đa trong mỗi học kỳ chính...", "domain": "edu", "source": "QĐ 3626/QĐ-ĐHQGHN"}
```

---

## 2. Hợp đồng `<domain>_eval.jsonl`

- **Đường dẫn thực**:
  - `data/processed/wiki_train_qa.jsonl` (90% bài viết từ ViQuAD train, chỉ phục vụ huấn luyện Reader / QLoRA / DPR)
  - `data/processed/wiki_val.jsonl` (10% bài viết từ ViQuAD train, dùng chọn siêu tham số & dò ngưỡng `no-answer`)
  - `data/processed/wiki_test.jsonl` (100% tập `validation` gốc của UIT-ViQuAD 2.0, **CHỈ** dùng đánh giá cuối)
  - `data/processed/law_train.jsonl`, `data/processed/law_val.jsonl`, `data/processed/law_test.jsonl` (từ Zalo Legal đã khử trùng lặp và loại câu hỏi giao train/test)
  - `data/processed/edu_eval.jsonl` (tùy chọn mở rộng cho demo)
- **Đường dẫn giả lập**: `tests/fixtures/mock_wiki_eval.jsonl`, `tests/fixtures/mock_law_eval.jsonl`

### Schema mỗi dòng (`EvaluationSample`)

| Trường | Kiểu | Bắt buộc | Quy tắc |
|---|---|---|---|
| `qid` | `string` | Có | Duy nhất trong từng tệp |
| `question` | `string` | Có | Câu hỏi tiếng Việt chuẩn hóa NFC, không rỗng |
| `answers` | `list[string]` | Có | Mảng rỗng `[]` khi `is_impossible == true`; `>= 1` đáp án trên mẫu `wiki` có đáp án |
| `positive_ids` | `list[string]` | Có | Danh sách `id` tham chiếu tồn tại trong `corpus.jsonl` |
| `is_impossible` | `boolean` | Có | `true` nếu không có thông tin trả lời trong tài liệu |
| `domain` | `string` | Có | Chỉ nhận một trong `["wiki", "law", "edu"]` |

### Ví dụ hợp lệ

```json
{"qid": "viquad_val_001", "question": "Đại học Quốc gia Hà Nội được thành lập theo nghị định nào?", "answers": ["Nghị định 97/CP"], "positive_ids": ["wiki_00042_0"], "is_impossible": false, "domain": "wiki"}
{"qid": "viquad_val_002", "question": "Ai là hiệu trưởng đầu tiên của Đại học Quốc gia Hà Nội năm 1900?", "answers": [], "positive_ids": ["wiki_00042_0"], "is_impossible": true, "domain": "wiki"}
{"qid": "zalo_test_015", "question": "Học phí giáo dục đại học được quy định tại điều nào?", "answers": [], "positive_ids": ["law_01824_1"], "is_impossible": false, "domain": "law"}
```

---

## 3. Hợp đồng Bắt buộc cho Dữ liệu Huấn luyện QLoRA (`qlora_train.jsonl`)

- **Đường dẫn thực**: `data/processed/qlora_train.jsonl`, `data/processed/qlora_val.jsonl`
- **Các trường bắt buộc**: `sample_id`, `qid`, `question`, `contexts` (mảng tối đa `k_train` object chuẩn `CorpusChunk`), `target_response` (`str`), `target_cited_ids` (`list[str]`), `is_refusal` (`bool`).
- **Quy tắc nhất quán**:
  - Nếu `is_refusal == true`: `target_cited_ids == []` và `target_response` là câu từ chối chuẩn tiếng Việt không chứa `[n]`.
  - Nếu `is_refusal == false`: `len(target_cited_ids) >= 1`, mọi chỉ số `[i]` trong `target_response` thỏa mãn `1 <= i <= len(contexts)`, và `contexts[i - 1]["id"]` nằm trong `target_cited_ids`.

---

## 4. Quy tắc Chia Tập Tất định & Kiểm định Tự động Chống Rò rỉ

### 4.1 Tệp khóa danh sách chia tập (`data/splits/*.txt`, commit vào Git)
- **Đường dẫn**:
  - `data/splits/wiki_val_titles.txt` (danh sách `title` thuộc 10% tập `wiki_val`)
  - `data/splits/wiki_test_qids.txt` (danh sách `qid` thuộc tập `wiki_test` từ `validation` gốc)
  - `data/splits/law_val_qids.txt`, `data/splits/law_test_qids.txt` (danh sách `qid` thuộc `law_val` và `law_test` sau khi khử trùng lặp & loại giao `train`/`test`)
  - `data/splits/audit_qids.txt` (danh sách 50 `qid` cố định dùng cho bảng chấm tay ghép cặp 100 mẫu của `US3`)
- **Thuật toán tách `ViQuAD` tất định (dùng chung cho `US1` và `US2`)**:
  1. Chuẩn hóa Unicode NFC toàn bộ `title` trong `UIT-ViQuAD 2.0 train`.
  2. Lấy `titles = sorted(set(titles))`, xáo tại chỗ bằng `random.Random(seed).shuffle(titles)` (`seed = 42` mặc định).
  3. Chọn `n_val = max(1, int(len(titles) * 0.10))`; lấy `val_titles = titles[:n_val]` và `train_titles = titles[n_val:]`.
  4. **Quyền ghi / đọc không đụng Git**: `US1` (`src/retrieval/corpus_builder.py`) là bên duy nhất ghi ra `data/splits/{wiki_val_titles,wiki_test_qids,law_val_qids,law_test_qids}.txt`; `US2` (`src/qa/data_utils.py`) đọc `data/splits/wiki_val_titles.txt` nếu đã tồn tại, hoặc tự tính y hệt thuật toán trên trong bộ nhớ mà **không** ghi tệp vào `data/splits/`. `US3` (`src/evaluation/hallucination_metrics.py`) ghi `data/splits/audit_qids.txt`.
  5. **Chế độ nạp QA**: `data.strict_splits: true` trong `configs/qa_{xlmr,phobert}.yaml` bắt buộc cả hai danh sách Wiki tồn tại và hợp lệ trước khi nghiệm thu. Danh sách không được rỗng, trùng sau chuẩn hóa hoặc chứa tiêu đề không tồn tại; danh sách Test phải khớp toàn bộ qid của validation gốc. Đường dẫn Test đã cấu hình mà thiếu file luôn là lỗi. Khi phát triển trước T017, có thể đặt `data.strict_splits: false` và `data.wiki_test_qids_path: null` để cho phép tính Val trong bộ nhớ khi chưa có file; không ghi lại split và không dùng chế độ này để nghiệm thu Test cuối. ID chỉ duy nhất trong từng tập gốc: train và val không được chung qid, nhưng qid của validation gốc có thể trùng với train nếu tiêu đề/ngữ cảnh không giao nhau.

### 4.2 Kiểm định Bắt buộc Sau Khi Tạo Dữ liệu
1. `assert set(wiki_train_titles).isdisjoint(set(wiki_val_titles))`
2. `assert set(wiki_train_titles).isdisjoint(set(wiki_test_titles))` (nếu có trùng tiêu đề từ bản gốc hoặc Wikipedia nhiễu phải kiểm tra tách rời tập `Positive` và không dùng `wiki_test` vào bất kỳ bước huấn luyện/dò ngưỡng nào).
3. `assert len(law_test_qids) == len(set(law_test_questions))` (đã khử trùng lặp nội dung câu hỏi).
4. `assert set(norm_q(law_train_questions)).isdisjoint(set(norm_q(law_test_questions)))`
5. `assert set(norm_q(law_val_questions)).isdisjoint(set(norm_q(law_test_questions)))`
6. Mọi `pid` trong `positive_ids` của các tệp eval PHẢI tồn tại trong tập `id` của `corpus.jsonl`.
