# Danh sách bài báo cần đọc

Đề yêu cầu tuần 1 **đọc 2–3 bài báo chính**, và phần Related Work chỉ được **trích dẫn những bài nhóm đã thực sự đọc**. Vấn đáp sẽ hỏi phương pháp ("Tại sao...?"), nên mỗi người cần nắm chắc bài của mình và đọc lướt bài của hai bạn còn lại.

**Ký hiệu:** ⭐ bắt buộc đọc kỹ (trước khi nộp proposal) · 📖 đọc khi bắt tay vào làm phần đó · 🔍 tham khảo, chỉ đọc phần cần dùng

## Cách đọc một bài báo (khoảng 1–2 giờ một bài)

1. **Lượt 1 (15 phút):** đọc Abstract, Introduction, hình kiến trúc, bảng kết quả chính và Conclusion. Trả lời được câu "bài này giải quyết vấn đề gì, bằng cách nào, tốt hơn bao nhiêu".
2. **Lượt 2 (45 phút):** đọc kỹ phần Method. Chép lại hàm loss và hiểu từng ký hiệu trong đó. Đọc thiết lập thí nghiệm, vì nhóm sẽ dùng lại để chọn siêu tham số.
3. **Ghi chú:** mỗi bài ghi khoảng 5 dòng vào mục "Ghi chú đọc bài" ở cuối file này. Phần ghi chú này dùng lại được khi viết Related Work.

---

## Chung cho cả nhóm

| | Bài báo | Vì sao cần đọc |
|---|---|---|
| ⭐ | **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**. Lewis et al., NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | Bài gốc của RAG, cả nhóm cần hiểu pipeline retriever cùng generator |
| ⭐ | **UIT-ViQuAD: A Vietnamese Dataset for Evaluating Machine Reading Comprehension**. Nguyen et al., COLING 2020. [arXiv:2009.14725](https://arxiv.org/abs/2009.14725) | Bộ dữ liệu chính của đề tài: cách xây dựng, loại câu hỏi, kết quả baseline |
| 📖 | **Attention Is All You Need**. Vaswani et al., NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | Mọi mô hình trong đề tài đều dựa trên Transformer; câu hỏi mẫu trong rubric vấn đáp cũng hỏi về nó |
| 📖 | **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding**. Devlin et al., NAACL 2019. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) | Nền tảng của PhoBERT, XLM-R, bi-encoder và cross-encoder. Mục 4.2 mô tả cách fine-tune cho QA |
| 🔍 | **Retrieval-Augmented Generation for Large Language Models: A Survey**. Gao et al., 2023. [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) | Tổng quan các biến thể RAG, giúp viết Related Work và chọn hướng mở rộng |

---

## TV1: Hà Huy Hưng (Extractive QA)

| | Bài báo | Cần nắm gì |
|---|---|---|
| ⭐ | **PhoBERT: Pre-trained language models for Vietnamese**. Nguyen & Nguyen, Findings of EMNLP 2020. [arXiv:2003.00744](https://arxiv.org/abs/2003.00744) | Vì sao PhoBERT cần input đã tách từ; tokenizer BPE; dữ liệu pretrain |
| ⭐ | **Know What You Don't Know: Unanswerable Questions for SQuAD**. Rajpurkar et al., ACL 2018. [arXiv:1806.03822](https://arxiv.org/abs/1806.03822) | Thiết kế câu hỏi không có đáp án, cách đánh giá; đây là khuôn mẫu của ViQuAD 2.0 |
| ⭐ | **VLSP 2021 – ViMRC Challenge: Vietnamese Machine Reading Comprehension**. Nguyen et al., 2022. [arXiv:2203.11400](https://arxiv.org/abs/2203.11400) | Mô tả UIT-ViQuAD 2.0, các phương pháp đứng đầu cuộc thi, kết quả để so sánh |
| 📖 | **Unsupervised Cross-lingual Representation Learning at Scale (XLM-R)**. Conneau et al., ACL 2020. [arXiv:1911.02116](https://arxiv.org/abs/1911.02116) | Mô hình baseline; SentencePiece không cần tách từ; so sánh mô hình đa ngôn ngữ với đơn ngôn ngữ |
| 📖 | **SQuAD: 100,000+ Questions for Machine Comprehension of Text**. Rajpurkar et al., EMNLP 2016. [arXiv:1606.05250](https://arxiv.org/abs/1606.05250) | Định nghĩa chuẩn của EM và F1 mức token mà mình sẽ tự cài |
| 🔍 | **VnCoreNLP: A Vietnamese Natural Language Processing Toolkit**. Vu et al., NAACL 2018 Demo. [arXiv:1801.01331](https://arxiv.org/abs/1801.01331) | Công cụ tách từ dùng cho PhoBERT |

**Câu hỏi vấn đáp có thể gặp:** Mô hình xử lý câu không có đáp án như thế nào? Vì sao phải căn lại vị trí đáp án sau khi tách từ? Ngữ cảnh dài hơn max_len thì xử lý ra sao (stride)? EM khác F1 ở điểm nào?

---

## TV2: Nguyễn Bảo Duy (Kho tài liệu và retriever)

| | Bài báo | Cần nắm gì |
|---|---|---|
| ⭐ | **Dense Passage Retrieval for Open-Domain Question Answering**. Karpukhin et al., EMNLP 2020. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906) | Kiến trúc bi-encoder, contrastive loss với in-batch negatives và hard negatives từ BM25. Đây là bài mình sẽ tự cài lại |
| ⭐ | **The Probabilistic Relevance Framework: BM25 and Beyond**. Robertson & Zaragoza, Foundations and Trends in IR, 2009. DOI: [10.1561/1500000019](https://doi.org/10.1561/1500000019) | Công thức BM25, ý nghĩa của $k_1$ và $b$. Chỉ cần đọc phần trình bày BM25, không cần đọc hết |
| ⭐ | **M3-Embedding (BGE-M3)**. Chen et al., Findings of ACL 2024. [arXiv:2402.03216](https://arxiv.org/abs/2402.03216) | Mô hình dense zero-shot đa ngôn ngữ dùng làm baseline; có cả biểu diễn dense, sparse và đa vector |
| 📖 | **Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods**. Cormack et al., SIGIR 2009. DOI: [10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114) | Công thức RRF cho hybrid retrieval; bài ngắn, chỉ 2 trang |
| 📖 | **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**. Reimers & Gurevych, EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084) | Pooling để lấy embedding câu, kiến trúc siamese |
| 📖 | **Passage Re-ranking with BERT**. Nogueira & Cho, 2019. [arXiv:1901.04085](https://arxiv.org/abs/1901.04085) | Cross-encoder reranker (phần mở rộng); vì sao chính xác hơn bi-encoder nhưng chậm hơn |
| 🔍 | **BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models**. Thakur et al., NeurIPS 2021 Datasets. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663) | Cho thấy BM25 vẫn mạnh khi chuyển miền, rất hợp với phân tích kho đa miền |
| 🔍 | **Multilingual E5 Text Embeddings: A Technical Report**. Wang et al., 2024. [arXiv:2402.05672](https://arxiv.org/abs/2402.05672) | Một mô hình embedding đa ngôn ngữ khác để so sánh |

**Câu hỏi vấn đáp có thể gặp:** Vì sao in-batch negatives hiệu quả? Batch size ảnh hưởng thế nào đến contrastive loss? Khi nào BM25 thắng dense? Vì sao RRF dùng thứ hạng mà không dùng điểm số?

---

## TV3: Trần Trung Hiếu (LLM, LoRA, ảo giác, demo)

| | Bài báo | Cần nắm gì |
|---|---|---|
| ⭐ | **LoRA: Low-Rank Adaptation of Large Language Models**. Hu et al., ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Phân rã $W + BA$, vì sao hạng thấp là đủ, ý nghĩa của rank $r$ và alpha, nên gắn LoRA vào lớp nào |
| ⭐ | **QLoRA: Efficient Finetuning of Quantized LLMs**. Dettmers et al., NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 4-bit, double quantization; cách fine-tune LLM 7B trên GPU của Kaggle |
| ⭐ | **Survey of Hallucination in Natural Language Generation**. Ji et al., ACM Computing Surveys 2023. [arXiv:2202.03629](https://arxiv.org/abs/2202.03629) | Phân loại ảo giác nội tại và ngoại lai, các phương pháp đo. Chỉ cần đọc phần định nghĩa, phần đo lường và mục về QA |
| 📖 | **Ragas: Automated Evaluation of Retrieval Augmented Generation**. Es et al., EACL 2024 Demo. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) | Định nghĩa faithfulness, answer relevance, context relevance, và cách dùng LLM làm giám khảo |
| 📖 | **Lost in the Middle: How Language Models Use Long Contexts**. Liu et al., TACL 2024. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) | LLM bỏ sót thông tin nằm giữa ngữ cảnh, ảnh hưởng đến số đoạn $k$ và thứ tự đoạn trong prompt. Đây là cơ sở cho một ablation |

**Câu hỏi vấn đáp có thể gặp:** LoRA giảm bao nhiêu tham số cần huấn luyện? Vì sao lượng tử hóa 4-bit vẫn fine-tune được? Đo ảo giác bằng cách nào và độ tin cậy ra sao? Tăng $k$ có luôn tốt hơn không?

---

## Lịch đọc gợi ý

| Thời điểm | Việc |
|---|---|
| Trước khi nộp proposal | Cả nhóm đọc 2 bài chung ⭐; mỗi người đọc 3 bài ⭐ của mình |
| Tuần 2–3 | Đọc các bài 📖 khi bắt đầu cài phần tương ứng |
| Họp nhóm cuối tuần 2 | Mỗi người trình bày 5 phút về một bài của mình cho hai bạn còn lại (chuẩn bị cho câu vấn đáp về phần của bạn khác) |

---

## Ghi chú đọc bài

> Mẫu: **[Tên bài]** (người đọc, ngày) · Vấn đề: ... · Phương pháp: ... · Kết quả chính: ... · Dùng cho nhóm: ...

