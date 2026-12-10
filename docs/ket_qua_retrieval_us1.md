# Kết quả Thực nghiệm Phân hệ Truy hồi Đa miền (US1 — T072 & T080)

**Người sở hữu**: Nguyễn Bảo Duy (TV2)  
**Môi trường chạy**: Kaggle 1× GPU Tesla T4 (15 GB VRAM), `fp16`, `seed=42`  
**Git commit**: `3b00283`  
**Notebook tái tạo**: `notebooks/05_us1_retrieval_dpr_eval.ipynb`  
**Link tải trọng số Bi-encoder DPR (`checkpoints/dpr/`, ngoài Git theo Nguyên tắc II)**:  
https://drive.google.com/drive/folders/1a7Jk2Ds8etztqkeNAqWE8FhJ3CuIj8cL?usp=drive_link  
**Thông số huấn luyện Bi-encoder DPR `fp16` trên 1× T4 (`T072`)**: `final_epoch_avg_loss = 0.606321` (hữu hạn), `peak_vram_gb = 9.48 GB` (`<= 15 GB` VRAM theo SC-007), checkpoint nạp hợp lệ qua `resolve_dpr_checkpoint_layout('checkpoints/dpr')`.

---

## 1. Bảng So sánh 4 Cấp độ Truy hồi trên Tập `test` Cố định

- **Split**: `test` (`3.417` câu hỏi có `positive_ids`: `2.653` `wiki` + `764` `law`, đối chiếu khớp 100% với `data/splits/{wiki,law}_test_qids.txt`)
- **Kho truy hồi**: `121.234` chunks (`4.726` ViQuAD + `32.759` từ `5.000` bài nhiễu Wikipedia + `83.749` Zalo Legal)
- **W&B run ID**: `avd8d7rl`

| Hệ thống | Miền | Số câu | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | Latency (ms/câu) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_syllable` (Baseline) | `overall` | 3417 | 0.5298 | 0.7139 | 0.7701 | 0.8207 | 0.6620 | 11.637 |
| `bm25_syllable` (Baseline) | `law` | 764 | 0.3074 | 0.5425 | 0.6199 | 0.7166 | 0.6442 | 11.637 |
| `bm25_syllable` (Baseline) | `wiki` | 2653 | 0.5939 | 0.7633 | 0.8134 | 0.8507 | 0.6671 | 11.637 |
| `bm25_word` | `overall` | 3417 | 0.5331 | 0.7212 | 0.7777 | 0.8283 | 0.6677 | 8.053 |
| `bm25_word` | `law` | 764 | 0.3076 | 0.5594 | 0.6535 | 0.7424 | 0.6541 | 8.053 |
| `bm25_word` | `wiki` | 2653 | 0.5980 | 0.7678 | 0.8134 | 0.8530 | 0.6717 | 8.053 |
| `dense_zero_shot` (`BAAI/bge-m3`) | `overall` | 3417 | 0.5566 | 0.7577 | 0.8149 | 0.8662 | 0.6902 | 80.226 |
| `dense_zero_shot` (`BAAI/bge-m3`) | `law` | 764 | 0.3826 | 0.6407 | 0.7257 | 0.8163 | 0.7075 | 80.226 |
| `dense_zero_shot` (`BAAI/bge-m3`) | `wiki` | 2653 | 0.6067 | 0.7914 | 0.8406 | 0.8805 | 0.6852 | 80.226 |
| `dense_dpr` (`PhoBERT-base-v2`, 1 epoch) | `overall` | 3417 | 0.4447 | 0.6838 | 0.7675 | 0.8327 | 0.5926 | 52.973 |
| `dense_dpr` (`PhoBERT-base-v2`, 1 epoch) | `law` | 764 | 0.2992 | 0.5205 | 0.6271 | 0.7211 | 0.5933 | 52.973 |
| `dense_dpr` (`PhoBERT-base-v2`, 1 epoch) | `wiki` | 2653 | 0.4866 | 0.7309 | 0.8080 | 0.8649 | 0.5925 | 52.973 |
| `hybrid_rrf` (`w=0.5/0.5, k_rrf=60`) | `overall` | 3417 | 0.5800 | 0.7853 | 0.8538 | 0.8994 | 0.7269 | 92.550 |
| `hybrid_rrf` (`w=0.5/0.5, k_rrf=60`) | `law` | 764 | 0.3642 | 0.6190 | 0.7257 | 0.8035 | 0.7325 | 92.550 |
| `hybrid_rrf` (`w=0.5/0.5, k_rrf=60`) | `wiki` | 2653 | 0.6421 | 0.8332 | 0.8907 | 0.9271 | 0.7253 | 92.550 |
| `reranker` (`bge-reranker-v2-m3`, top-50) | `overall` | 3417 | **0.7405** | **0.8763** | **0.9024** | **0.9224** | **0.8593** | 1263.470 |
| `reranker` (`bge-reranker-v2-m3`, top-50) | `law` | 764 | **0.4560** | **0.6986** | **0.7633** | **0.8292** | **0.8248** | 1263.470 |
| `reranker` (`bge-reranker-v2-m3`, top-50) | `wiki` | 2653 | **0.8225** | **0.9274** | **0.9425** | **0.9493** | **0.8693** | 1263.470 |

### Phân tích trung thực (Nguyên tắc VI)
- **Đạt mục tiêu SC-002**: `Hybrid RRF` vượt rõ `BM25` trên cả hai miền (`overall Recall@10`: `0.8538` vs `0.7701`, `+8.37%`; `MRR@10`: `0.7269` vs `0.6620`, `+6.49%`). `CrossEncoderReranker` nâng mạnh tiếp lên `Recall@10 = 0.9024` và `MRR@10 = 0.8593` (`wiki R@10 = 0.9425`, `law R@10 = 0.7633`).
- **Kết quả thấp hơn baseline của `dense_dpr` (1 epoch)**: `dense_dpr` đạt `Recall@1 = 0.4447` và `MRR@10 = 0.5926` (thấp hơn `bm25_syllable` `0.5298 / 0.6620` và `bge-m3` `0.5566 / 0.6902`), dù nhỉnh hơn `bm25_syllable` ở `Recall@20` (`0.8327` vs `0.8207`) và `law Recall@10` (`0.6271` vs `0.6199`). Nguyên nhân chính:
  1. `PhoBERT-base-v2` mới được huấn luyện 1 epoch trên ~19.3k mẫu với `batch_size=16` (số in-batch negatives nhỏ) và giới hạn độ dài `max_len=256` (cắt bớt các đoạn `chunk_size=384` âm tiết).
  2. `BAAI/bge-m3` đã được tiền huấn luyện tương phản quy mô lớn đa ngôn ngữ với `max_len=512`, còn `BM25` có lợi thế khớp chính xác số hiệu điều luật/tên riêng.

---

## 2. Khảo sát 4 Trục Ablation trên Tập `val`

- **Split**: `val` (`2.334` câu hỏi có `positive_ids`: `2.094` `wiki` + `240` `law`)
- **W&B run ID**: `j5rfbrif`

### 2.1 Tách âm tiết vs Tách từ (`tokenizer`)
| Biến thể | Overall R@1 | Overall R@10 | Overall MRR@10 | Law R@10 / MRR@10 | Wiki R@10 / MRR@10 |
|---|---:|---:|---:|---:|---:|
| `bm25_tokenizer=syllable` | 0.6261 | 0.8481 | 0.7144 | 0.6747 / 0.6002 | 0.8680 / 0.7275 |
| `bm25_tokenizer=word` | **0.6420** | 0.8479 | **0.7273** | **0.6766 / 0.6277** | 0.8675 / **0.7387** |

### 2.2 Trọng số Hybrid RRF (`rrf_weights`)
| Biến thể `(w_bm25, w_dense)` | Overall R@1 | Overall R@10 | Overall MRR@10 | Law R@10 / MRR@10 | Wiki R@10 / MRR@10 |
|---|---:|---:|---:|---:|---:|
| `(0.2, 0.8)` | 0.6419 | 0.8737 | 0.7355 | **0.7757 / 0.6926** | 0.8849 / 0.7404 |
| `(0.5, 0.5)` | **0.6604** | **0.8989** | **0.7557** | 0.7456 / 0.6674 | **0.9164 / 0.7659** |
| `(0.8, 0.2)` | 0.6586 | 0.8800 | 0.7482 | 0.7224 / 0.6291 | 0.8980 / 0.7619 |

### 2.3 Số lượng ứng viên Reranker (`candidate_pool_k`)
| Biến thể | Overall R@1 | Overall R@10 | Overall R@20 | Overall MRR@10 | Latency (ms/câu) |
|---|---:|---:|---:|---:|---:|
| `candidate_pool_k=10` | 0.8194 | 0.8989 | 0.8989 | 0.8688 | 305.941 |
| `candidate_pool_k=20` | 0.8355 | 0.9336 | 0.9372 | 0.8907 | 537.202 |
| `candidate_pool_k=50` | **0.8415** | **0.9514** | **0.9596** | **0.8998** | 1264.659 |

### 2.4 Kích thước phân đoạn (`chunk_size`, cố định `chunk_overlap=50`)
| Biến thể | Overall R@1 | Overall R@10 | Overall MRR@10 | Law R@10 / MRR@10 | Wiki R@10 / MRR@10 |
|---|---:|---:|---:|---:|---:|
| `chunk_size=256` | 0.6032 | 0.8328 | 0.7034 | 0.6324 / 0.5938 | 0.8558 / 0.7160 |
| `chunk_size=384` | 0.6261 | 0.8481 | 0.7144 | 0.6747 / **0.6002** | 0.8680 / 0.7275 |
| `chunk_size=512` | **0.6308** | **0.8516** | **0.7155** | **0.6988** / 0.5963 | **0.8691 / 0.7292** |
