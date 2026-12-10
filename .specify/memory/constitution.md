<!--
Sync Impact Report (2026-12-09 — v1.0.4 → v1.0.5)
=================================================
Version change: 1.0.4 → 1.0.5 (PATCH: bỏ bản Gradio dự phòng khỏi mô tả sản phẩm demo, không đổi
nguyên tắc nào).

Modified sections:
  - Sản phẩm nộp: "Demo (chatbot Chainlit; bản Gradio giữ làm dự phòng)" →
    "Demo (chatbot Chainlit)".
Added sections: không có
Removed sections: không có

Templates requiring updates:
  ✅ specs/001-vietnamese-qa-rag/plan.md, quickstart.md, contracts/config-and-cli.md, tasks.md (T076)
  ✅ README.md, docs/attribution.md, docs/phan_cong.md, configs/demo.yaml, requirements.txt
  ✅ .specify/templates/*: không nhắc Gradio, không cần sửa

Follow-up TODOs: không có
-->
<!--
Sync Impact Report (2026-12-09 — v1.0.3 → v1.0.4)
=================================================
Version change: 1.0.3 → 1.0.4 (PATCH: đổi tên người sở hữu theo việc chia lại US2, không đổi
nội dung nguyên tắc; cùng loại thay đổi với v1.0.1).

Modified principles:
  - V. Hiểu được và khai báo AI: danh sách "Người sở hữu":
    src/qa/{span_alignment,sliding_window,data_utils}.py → Nguyễn Bảo Duy (TV2);
    src/qa/{postprocess,trainer,reader}.py và qa_metrics.py → Hà Huy Hưng (TV3)
    (trước đây toàn bộ src/qa/ và qa_metrics.py thuộc Trần Trung Hiếu, TV1).
Added sections: không có
Removed sections: không có

Templates / tài liệu:
  ✅ .specify/templates/{plan,spec,tasks}-template.md: không nhắc tên thành viên, không cần sửa
  ✅ .claude/skills/speckit-*/SKILL.md: không nhắc tên thành viên, không cần sửa
  ✅ specs/001-vietnamese-qa-rag/tasks.md: Phase 4 đã chia lại (thêm T075)
  ✅ specs/001-vietnamese-qa-rag/plan.md: chú thích người phụ trách trong cây thư mục
  ✅ docs/phan_cong.md: ghi chú chia lại ở TV1, thêm mục nhận việc ở TV2 và TV3
  ⚠ README.md (bảng thành viên), docs/bai_bao_can_doc.md, docs/ai-usage.md: còn ghi vai
     Extractive QA của TV1; sửa khi nhóm chốt vai mới của TV1
  ⚠ docs/phan_cong.md: việc "TV1 ghép báo cáo LaTeX" và cột TV1 của kế hoạch tuần chưa đổi

Deferred TODOs: giữ nguyên TODO(GROUP_NUMBER), TODO(INSTRUCTOR_ACCOUNTS).

---- Báo cáo trước (2026-12-07 — v1.0.2 → v1.0.3) ----
Sync Impact Report (2026-12-07 — v1.0.2 → v1.0.3)
=================================================
Version change: 1.0.2 → 1.0.3 (PATCH: đổi công cụ giao diện demo trong mục Sản phẩm nộp,
không đổi nguyên tắc nào).

Modified sections:
  - Sản phẩm nộp: "Demo (chatbot Gradio)" → "Demo (chatbot Chainlit; bản Gradio giữ làm dự phòng)".
    Lý do: giao diện chat có chỉ báo từng bước truy hồi/sinh và khung trích dẫn mở khi bấm [n] (T060).
Added sections: không có
Removed sections: không có

Templates / tài liệu:
  ✅ specs/001-vietnamese-qa-rag/plan.md, tasks.md (T060): cập nhật cùng lần sửa này
  ✅ requirements.txt: thêm chainlit, opentelemetry (ghim), pycloudflared
  ✅ docs/phan_cong.md: đã sửa sau khi nhóm đồng ý

Deferred TODOs: giữ nguyên TODO(GROUP_NUMBER), TODO(INSTRUCTOR_ACCOUNTS).

---- Báo cáo trước (2026-12-04 — v1.0.1 → v1.0.2) ----
Sync Impact Report (2026-12-04 — v1.0.1 → v1.0.2)
=================================================
Version change: 1.0.1 → 1.0.2 (PATCH: đồng bộ mục Quy trình phát triển với mô hình
1 feature — 3 User Stories song song trong specs/001-vietnamese-qa-rag/ và cập nhật
trạng thái các tệp tuân thủ đã tạo trong repo).

Modified sections:
  - Quy trình phát triển: cập nhật từ "mỗi thành phần là một feature riêng" sang đặc tả
    tập trung tại specs/001-vietnamese-qa-rag/ với 3 User Stories độc lập (US1, US2, US3).
Added sections: không có
Removed sections: không có

Resolved items since v1.0.1:
  ⏳ requirements.txt: đã lên lịch ghim từ pip freeze trên Kaggle T4 tại T055
  ✅ docs/attribution.md và docs/ai-usage.md: đã khởi tạo trong repo
  ✅ src/runtime.py và src/retrieval/base.py: đã bổ sung dòng "Người sở hữu"

Deferred TODOs: giữ nguyên TODO(GROUP_NUMBER), TODO(INSTRUCTOR_ACCOUNTS).

---- Báo cáo trước (2026-12-04 — v1.0.0 → v1.0.1) ----
Sync Impact Report (2026-12-04)
==================
Version change: 1.0.0 → 1.0.1 (PATCH: sửa tên người sở hữu cho khớp phân công đã chốt,
không đổi nội dung nguyên tắc)

Modified principles:
  - V. Hiểu được và khai báo AI: danh sách "Người sở hữu" theo docs/phan_cong.md và README:
    src/qa/ → Trần Trung Hiếu (TV1); src/generation/, src/demo/ → Hà Huy Hưng (TV3);
    src/evaluation/ ghi rõ từng file; thêm dòng cho file dùng chung (src/runtime.py).
Added sections: không có
Removed sections: không có

Templates:
  ✅ .specify/templates/{plan,spec,tasks}-template.md: không nhắc tên thành viên, không cần sửa
  ✅ .claude/skills/speckit-*/SKILL.md: không nhắc tên thành viên, không cần sửa
  ✅ docs/phan_cong.md, README.md: đã đúng (là nguồn của bản sửa này)
  ⚠ .specify/ nằm trong .gitignore: bản sửa chỉ có trên máy Hưng; Duy và Hiếu cần sửa bản
     của mình hoặc nhóm đưa constitution vào repo
  ⚠ src/runtime.py, src/retrieval/base.py: chưa có dòng "Người sở hữu" (Nguyên tắc V)

Deferred TODOs: giữ nguyên TODO(GROUP_NUMBER), TODO(INSTRUCTOR_ACCOUNTS) bên dưới.

---- Báo cáo trước (v1.0.0) ----
Version change: (template, chưa điền) → 1.0.0
Lý do: lần phê chuẩn đầu tiên, điền toàn bộ template.

Principles (template slot → tên mới):
  - [PRINCIPLE_1_NAME] → I. Tái lập được (NON-NEGOTIABLE)
  - [PRINCIPLE_2_NAME] → II. Dữ liệu và trọng số ngoài repo
  - [PRINCIPLE_3_NAME] → III. Theo dõi thí nghiệm và quá trình
  - [PRINCIPLE_4_NAME] → IV. Nguyên bản và ghi nguồn (NON-NEGOTIABLE)
  - [PRINCIPLE_5_NAME] → V. Hiểu được và khai báo AI (NON-NEGOTIABLE)
  - (thêm mới)         → VI. Thí nghiệm có kiểm soát và trung thực

Added sections:
  - Sản phẩm nộp (thay [SECTION_2_NAME])
  - Quy trình phát triển (thay [SECTION_3_NAME])
Removed sections: không có

Templates:
  ✅ .specify/templates/plan-template.md: "Constitution Check" lấy gate từ file này khi chạy,
     không cần sửa
  ✅ .specify/templates/spec-template.md: không có mục bắt buộc mới, không cần sửa
  ✅ .specify/templates/tasks-template.md: task mẫu chỉ để minh họa; /speckit-tasks đọc file này
     để sinh task theo nguyên tắc, không cần sửa
  ✅ .claude/skills/speckit-*/SKILL.md: tham chiếu generic tới .specify/memory/constitution.md,
     không có tham chiếu lỗi thời
  ⚠ README.md: mới có "Cài đặt", "Dữ liệu", "Tái tạo kết quả"; còn thiếu mục "Huấn luyện" và
     "Đánh giá" (Nguyên tắc I)
  ⚠ requirements.txt: đang dùng ">=", chưa ghim phiên bản bằng "==" (Nguyên tắc I)
  ⚠ docs/attribution.md: chưa tồn tại (Nguyên tắc IV)
  ⚠ docs/ai-usage.md: chưa tồn tại (Nguyên tắc V)

Deferred TODOs:
  - TODO(GROUP_NUMBER): số nhóm chưa biết, nên tên file vẫn là NhomXX_DeTai10.pdf
  - TODO(INSTRUCTOR_ACCOUNTS): chưa biết GitHub username và tài khoản W&B của giảng viên
-->

# Constitution dự án Hỏi đáp tiếng Việt: Extractive QA và RAG

Bài tập lớn môn Học sâu, Đề tài 10, nhóm 3 người, 6 tuần. Mỗi nguyên tắc dưới đây đều kèm dòng
**Kiểm tra** để xác minh trên repo hoặc code. Từ khóa PHẢI / KHÔNG ĐƯỢC là bắt buộc; NÊN là
khuyến nghị, nếu không theo thì phải nêu lý do.

## Core Principles

### I. Tái lập được (NON-NEGOTIABLE)

- `requirements.txt` PHẢI ghim phiên bản chính xác (`package==x.y.z`) cho mọi thư viện dùng
  trong huấn luyện và đánh giá.
- Mọi script huấn luyện và đánh giá PHẢI đặt seed (lấy từ config) cho `random`, `numpy`,
  `torch` và `transformers.set_seed` trước khi chạy.
- Mọi siêu tham số (learning rate, batch size, max_len, stride, k, kích thước chunk, trọng số
  hybrid, cấu hình LoRA, prompt…) PHẢI nằm trong file YAML ở `configs/`. KHÔNG ĐƯỢC hard-code
  trong `src/` hay `scripts/`. Mỗi lần chạy được xác định bởi đúng một file config.
- Mỗi bảng kết quả chính trong báo cáo PHẢI có một script trong `scripts/` hoặc một notebook
  trong `notebooks/` tái tạo được bảng đó từ config và checkpoint đã công bố.
- `README.md` PHẢI có đủ 4 mục: **Cài đặt**, **Tải dữ liệu**, **Huấn luyện**, **Đánh giá**.
  Mỗi mục có lệnh chạy cụ thể.

**Kiểm tra**: `grep -n ">=" requirements.txt` không trả về kết quả; mỗi bảng trong báo cáo ghi
tên script/notebook tương ứng; README có đủ 4 tiêu đề nêu trên.

**Lý do**: đề yêu cầu "script hoặc notebook tái tạo được bảng kết quả chính". Huấn luyện chạy
trên Kaggle/Colab, nên thiếu seed hoặc config sẽ không chạy lại được.

### II. Dữ liệu và trọng số ngoài repo

- KHÔNG ĐƯỢC commit dữ liệu thô, dữ liệu đã xử lý (`data/raw/`, `data/processed/`), checkpoint,
  trọng số (`*.bin`, `*.safetensors`, `*.pt`, `*.ckpt`), index FAISS (`*.faiss`) hay
  embedding (`*.npy`).
- Dữ liệu PHẢI tải được bằng script trong `scripts/`. Trọng số đã huấn luyện PHẢI có link tải
  ngoài (HuggingFace Hub, Google Drive, Kaggle) ghi trong README.
- File nhỏ để cố định thí nghiệm (danh sách ID chia tập, file qrels nhỏ) ĐƯỢC commit vào
  `configs/` hoặc `data/splits/`.

**Kiểm tra**: `.gitignore` chặn các đuôi file trên; `git ls-files data/` chỉ chứa `.gitkeep`
và file chia tập; mọi nguồn dữ liệu trong README có script hoặc link tải.

### III. Theo dõi thí nghiệm và quá trình

- Mọi lần huấn luyện và đánh giá PHẢI log lên Weights & Biases: toàn bộ config, metric
  (loss, EM/F1, Recall@k, MRR…) và tên commit git. Project W&B PHẢI được chia sẻ với giảng viên.
- Tên run PHẢI cho biết thành phần và thay đổi chính, ví dụ `qa-phobert-maxlen256` hoặc
  `ret-bm25-syllable`.
- Commit PHẢI nhỏ, đều đặn, sau mỗi phase hoặc nhóm task. KHÔNG ĐƯỢC dồn nhiều tuần việc vào
  một commit. Mỗi thành viên tự commit phần mình phụ trách.

**Kiểm tra**: mỗi bảng kết quả trỏ được tới run W&B; `git log --author` cho thấy cả 3 thành
viên commit đều qua các tuần.

**Lý do**: điểm "Quá trình" (10%) chấm lịch sử commit và log huấn luyện đều đặn trong 6 tuần.

### IV. Nguyên bản và ghi nguồn (NON-NEGOTIABLE)

- Code được kiểm tra trùng lặp bằng MOSS/JPlag, so với các nhóm khác và với các repo phổ biến.
  KHÔNG ĐƯỢC sao chép code từ các repo phổ biến cho bài toán QA/RAG (ví dụ script `run_qa.py`
  mẫu của HuggingFace, các tutorial RAG) rồi chỉ đổi tên biến.
- Đoạn code nào tham khảo mã nguồn mở PHẢI có comment ghi nguồn ngay tại chỗ:
  `# Tham khảo: <URL>, <đã thay đổi gì>`.
- Mọi mô hình pretrained, dataset và thư viện chính PHẢI được liệt kê trong
  `docs/attribution.md`, kèm trích dẫn (BibTeX hoặc link) và license.
- `docs/attribution.md` PHẢI có bảng tách rõ phần **nhóm tự cài đặt** (ví dụ BM25, RRF, hậu xử
  lý span, EM/F1, contrastive loss) và phần **dùng thư viện hoặc mã có sẵn** (ví dụ
  `transformers.Trainer`, FAISS, `peft`).

**Kiểm tra**: `docs/attribution.md` tồn tại và có bảng tự cài / thư viện; mọi `from_pretrained`
trong `src/` trỏ tới model có trong attribution.

**Lý do**: đề yêu cầu trích dẫn và ghi rõ phần tự cài đặt. Code AI sinh thường giống các repo
phổ biến, dễ bị MOSS/JPlag đánh dấu.

### V. Hiểu được và khai báo AI (NON-NEGOTIABLE)

- Mỗi file `.py` trong `src/` (trừ `__init__.py` rỗng) PHẢI có docstring đầu file chứa dòng
  `Người sở hữu: <tên>`, theo phân công trong `docs/phan_cong.md`:
  - `src/qa/span_alignment.py`, `sliding_window.py`, `data_utils.py`, `encoding.py`: Nguyễn Bảo Duy (TV2)
  - `src/qa/postprocess.py`, `trainer.py`, `reader.py`: Hà Huy Hưng (TV3)
  - `src/retrieval/`: Nguyễn Bảo Duy (TV2)
  - `src/generation/`, `src/demo/`: Hà Huy Hưng (TV3)
  - `src/evaluation/`: người sở hữu metric tương ứng (`qa_metrics.py` EM/F1: Hà Huy
    Hưng; `retrieval_metrics.py` Recall@k, MRR: Nguyễn Bảo Duy;
    `hallucination_metrics.py` ảo giác: Hà Huy Hưng)
  - File dùng chung (`src/runtime.py`, `src/__init__.py`): người viết file, hiện là
    Nguyễn Bảo Duy
- Code NÊN ưu tiên đơn giản, dễ giải thích hơn tối ưu. Kỹ thuật phức tạp (ví dụ
  multiprocessing, custom CUDA, metaprogramming) phải được giải thích trong Complexity
  Tracking của plan.
- Code do AI sinh PHẢI được người sở hữu đọc hiểu trước khi commit, vì vấn đáp hỏi cả code AI
  viết và giảng viên có thể chọn ngẫu nhiên một đoạn code để hỏi.
- Mỗi lần dùng công cụ AI PHẢI ghi vào `docs/ai-usage.md`: ngày, thành viên, công cụ, dùng vào
  việc gì, file bị ảnh hưởng. Thư mục `specs/` của Spec Kit là bằng chứng bổ sung.

**Kiểm tra**: `find src -name "*.py" -size +0 | xargs grep -L "Người sở hữu"` không trả về file
nào; `docs/ai-usage.md`
tồn tại và có mục cho mọi phase đã dùng AI.

**Lý do**: vấn đáp chiếm 30% điểm, và điểm vấn đáp dưới 4/10 sẽ chặn tổng điểm tối đa 5/10.
Đề bắt buộc khai báo việc dùng công cụ AI.

### VI. Thí nghiệm có kiểm soát và trung thực

- Mỗi thành phần PHẢI có baseline chạy trước phương pháp chính: XLM-R QA cho reader, BM25 cho
  retriever, LLM zero-shot cho generator.
- Mỗi thí nghiệm ablation chỉ được đổi **một** yếu tố so với cấu hình gốc, và config phải thể
  hiện rõ yếu tố đó.
- Đánh giá PHẢI dùng tập test cố định (ID list commit trong repo):
  - Extractive QA: EM và F1, báo cáo riêng cho câu có đáp án và câu không có đáp án.
  - Truy hồi: Recall@k (k = 1, 5, 10) và MRR, báo cáo theo từng miền.
  - Sinh câu trả lời: thêm tỉ lệ ảo giác hoặc tỉ lệ từ chối đúng.
- Kết quả kém hơn baseline PHẢI được ghi lại, kèm phân tích nguyên nhân. KHÔNG ĐƯỢC chọn lọc
  run hay chỉnh tập test để làm đẹp kết quả.

**Kiểm tra**: bảng kết quả luôn có dòng baseline; mỗi dòng ablation khác cấu hình gốc đúng một
tham số; test ID list có trong repo.

**Lý do**: đề chấm "thí nghiệm có kiểm soát", không chấm theo độ chính xác cao hay thấp, và vẫn
cho điểm tốt khi không vượt baseline nếu phân tích được nguyên nhân.

## Sản phẩm nộp

- Báo cáo PDF theo template ACL chính thức, chế độ không ẩn danh (`\usepackage[final]{acl}`),
  viết bằng tiếng Việt, biên dịch bằng XeLaTeX hoặc LuaLaTeX, trích dẫn bằng BibTeX
  (`\citet`, `\citep`). Tên file `NhomXX_DeTai10.pdf`, với TODO(GROUP_NUMBER).
- Giới hạn nội dung: proposal 2 trang, milestone 4 trang, báo cáo cuối 8 trang (không tính
  References, Limitations, Đóng góp của thành viên, Appendix).
- Slide thuyết trình 10–12 phút.
- Demo (chatbot Chainlit) PHẢI chạy được từ một lệnh ghi trong
  README, hiển thị câu trả lời kèm đoạn nguồn được truy hồi.
- Repo GitHub công khai hoặc mời giảng viên từ tuần 1, với TODO(INSTRUCTOR_ACCOUNTS).

## Quy trình phát triển

- Hệ thống được đặc tả tập trung tại `specs/001-vietnamese-qa-rag/` (đi qua
  specify → clarify → plan → tasks → analyze → implement → converge) và phân tách thành 3 User
  Stories độc lập không đụng file theo 3 thành viên (`US1`: kho & retrieval; `US2`: extractive
  QA; `US3`: generation, ảo giác & demo); các đợt mở rộng mới về sau (nếu có) tạo feature tiếp
  theo trong `specs/`.
- `/speckit-implement` PHẢI chạy theo từng phase nhỏ (ví dụ "chỉ làm phase Setup, rồi dừng").
  Sau mỗi phase, người sở hữu đọc hiểu code, chạy thử, cập nhật `docs/ai-usage.md` rồi mới
  commit.
- Các thành phần ghép với nhau qua interface cố định trong `docs/phan_cong.md`
  (`corpus.jsonl`, `<domain>_eval.jsonl`, `Retriever.retrieve`, `answer`). Đổi interface phải
  được cả nhóm đồng ý và cập nhật tài liệu đó.
- Review chéo code mỗi tuần: mỗi thành viên đọc ít nhất một module của người khác, vì vấn đáp
  hỏi cả phần của bạn.

## Governance

- Constitution này có hiệu lực cao hơn mọi quy ước khác trong repo. Mọi plan PHẢI qua
  **Constitution Check** trước Phase 0 và kiểm tra lại sau Phase 1. Vi phạm phải được giải
  thích trong bảng **Complexity Tracking** của plan, nếu không plan không được duyệt.
- `/speckit-analyze` và `/speckit-converge` coi vi phạm nguyên tắc NON-NEGOTIABLE là lỗi
  CRITICAL, phải sửa trước khi implement hoặc kết thúc feature.
- Sửa đổi constitution: cập nhật bằng `/speckit-constitution`, cả 3 thành viên đồng ý, commit
  riêng với message `docs: amend constitution to vX.Y.Z (...)`.
- Phiên bản theo semantic versioning: MAJOR khi bỏ hoặc định nghĩa lại nguyên tắc; MINOR khi
  thêm nguyên tắc hoặc mở rộng đáng kể; PATCH khi sửa câu chữ.
- Rà soát tuân thủ: cuối mỗi tuần, khi review chéo, kiểm tra các dòng **Kiểm tra** của từng
  nguyên tắc.

**Version**: 1.0.5 | **Ratified**: 2026-11-08 | **Last Amended**: 2026-12-09
