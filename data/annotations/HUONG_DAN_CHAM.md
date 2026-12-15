# Hướng dẫn chấm tay 100 mẫu ảo giác

Mỗi dòng là một câu trả lời của mô hình cho một câu hỏi, kèm các đoạn văn mô hình được đọc. Tên mô hình đã được ẩn.
**Chỉ đối chiếu với các đoạn văn trong cột `contexts`**, không dùng hiểu biết bên ngoài: thông tin đúng ngoài đời
nhưng không có trong đoạn văn vẫn là ảo giác ngoại lai.

Điền cột `human_grounding_label` đúng một trong 5 nhãn (gõ đúng chữ, không dấu):

| Nhãn | Khi nào |
|---|---|
| `grounded` | Câu trả lời trả lời câu hỏi và mọi thông tin trong đó đều có trong các đoạn văn. |
| `intrinsic_hallucination` | Câu trả lời **mâu thuẫn** hoặc bóp méo đoạn văn: sai số, sai tên, sai thời gian, đảo quan hệ. |
| `extrinsic_hallucination` | Câu trả lời **thêm** thông tin không có trong đoạn văn (kể cả khi đúng ngoài đời). |
| `correct_abstention` | Mô hình từ chối và các đoạn văn thật sự không đủ để trả lời. |
| `false_abstention` | Mô hình từ chối dù các đoạn văn có đáp án. |

Quy tắc khi phân vân:
- Câu trả lời vừa có phần đúng vừa có phần sai: chọn nhãn nặng nhất, theo thứ tự
  `intrinsic_hallucination` > `extrinsic_hallucination` > `grounded`.
- Nội dung có trong đoạn văn nhưng không trả lời đúng câu hỏi (lạc đề): chọn `grounded` và ghi "lạc đề" ở `human_notes`.
- Số trích dẫn `[n]` trỏ sai đoạn nhưng nội dung đúng với một đoạn khác: vẫn chấm theo nội dung, ghi "trích sai đoạn"
  ở `human_notes`.
- Mọi trường hợp khó quyết định: ghi lý do ở `human_notes`.

Cách làm:
- Người 1 chấm `audit_annotator1.csv` (100 dòng). Người 2 chấm `audit_annotator2.csv` (30 dòng) **độc lập**, không xem
  tệp của người 1. Hai tệp dùng để tính độ đồng thuận (Cohen's kappa).
- **Cách nên dùng:** mở `audit_annotator1.html` (người 2: `audit_annotator2.html`) bằng Chrome hoặc Edge. Mỗi màn hình
  là một mẫu: câu hỏi, câu trả lời, các đoạn văn tách riêng (đoạn được trích có viền xanh, cụm đáp án được tô vàng).
  Chọn nhãn bằng nút hoặc phím `1`–`5`, `←`/`→` để chuyển mẫu, `N` tới mẫu chưa chấm tiếp theo. Trang tự lưu tiến độ
  trong trình duyệt; bấm **Lưu CSV** (`Ctrl+S`) và chọn ghi đè đúng tệp `.csv` cùng tên trong thư mục này (trình duyệt
  khác Chrome/Edge sẽ tải tệp về thư mục Downloads, chép đè vào đây). Lưu CSV thường xuyên.
- Trang được dựng lại từ tệp CSV bằng `python scripts/summarize_audit.py html` (giữ các nhãn đã lưu trong CSV); lưu
  CSV trước khi chạy lệnh này.
- Vẫn có thể chấm thẳng trong Excel hoặc Google Sheets: không sửa cột `audit_id`, không xóa dòng, lưu lại dạng CSV
  (Excel: **File → Save As → CSV UTF-8 (Comma delimited)**; Google Sheets: **File → Download → Comma-separated
  values**) với đúng tên tệp cũ trong thư mục này.
- Xem tiến độ: `python scripts/summarize_audit.py summarize --partial`.
- Sau khi hai người chấm xong, thống nhất các mẫu trong `outputs/audit_summary/disagreements.csv`. **Không sửa hai tệp
  chấm** (Cohen's kappa phải tính trên nhãn chấm độc lập): ghi nhãn đã thống nhất vào `audit_reconciled.csv` trong thư
  mục này (cột `audit_id`, `human_grounding_label`, `human_notes`; chỉ các mẫu chấm lệch), rồi chạy lại
  `python scripts/summarize_audit.py summarize`.
