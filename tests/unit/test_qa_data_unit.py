"""Kiểm thử đơn vị phần dữ liệu Extractive QA của US2 (T027): căn span, cửa sổ trượt, nạp và chia ViQuAD.

Người sở hữu: Nguyễn Bảo Duy

- `src/qa/span_alignment.py` (T031): ánh xạ raw ↔ văn bản tách từ ↔ token, đáp án lệch vị trí, lệch ranh giới từ.
- `src/qa/sliding_window.py` (T032): cửa sổ trượt, nhãn (0, 0) khi đáp án ngoài cửa sổ, đủ 6 trường ở điểm giao.
- `src/qa/data_utils.py` (T033): chia Train/Val theo tiêu đề bài, chống rò rỉ.
- `src/qa/encoding.py`: bộ mã hóa chậm theo từng từ (đường dự phòng của PhoBERT).

Không tải mô hình: bộ mã hóa là hàm tách theo khoảng trắng, bộ tách từ là hàm giả lập.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.qa import data_utils as du
from src.qa import encoding as enc
from src.qa import sliding_window as sw
from src.qa import span_alignment as sa

CONTEXT = "Đại học Quốc gia Hà Nội, thành lập năm 1993."
SEG_CONTEXT = "Đại_học Quốc_gia Hà_Nội , thành lập năm 1993 ."


def fake_segmenter(text: str) -> str:
    """Giống bộ tách từ thật ở ba điểm: NFC, nối từ ghép bằng `_`, thêm dấu cách trước dấu câu."""
    text = unicodedata.normalize("NFC", text)
    for compound in ("Đại học", "Quốc gia", "Hà Nội"):
        text = text.replace(compound, compound.replace(" ", "_"))
    return re.sub(r"([,.])", r" \1", text)


def whitespace_encoder(text: str):
    """Mỗi từ cách nhau bằng khoảng trắng là một token; id = 1000 + chỉ số token để dễ đối chiếu cửa sổ."""
    matches = list(re.finditer(r"\S+", text))
    return [1000 + i for i in range(len(matches))], [(m.start(), m.end()) for m in matches]


LAYOUT = enc.PairLayout(cls_id=0, sep_id=2)  # <s> Q </s></s> C </s>


# =============================================================== căn chỉnh span (T031)
def test_fake_segmenter_matches_expected_shape():
    assert fake_segmenter(CONTEXT) == SEG_CONTEXT


def test_align_texts_maps_every_real_character_without_mismatch():
    alignment = sa.align_texts(CONTEXT, SEG_CONTEXT)
    assert alignment.mismatches == 0
    for i, ch in enumerate(CONTEXT):
        if ch.isspace():
            assert alignment.raw_to_seg[i] == -1
        else:
            assert SEG_CONTEXT[alignment.raw_to_seg[i]] == ch
    for j, ch in enumerate(SEG_CONTEXT):
        if alignment.seg_to_raw[j] >= 0:
            assert CONTEXT[alignment.seg_to_raw[j]] == ch
        else:
            assert ch in "_ "  # chỉ ký tự do bộ tách từ chèn


def test_raw_span_to_seg_and_back_roundtrip():
    alignment = sa.align_texts(CONTEXT, SEG_CONTEXT)
    start = CONTEXT.index("Hà Nội")
    seg = alignment.raw_span_to_seg(start, start + len("Hà Nội"))
    assert seg is not None and SEG_CONTEXT[seg[0] : seg[1]] == "Hà_Nội"
    back = alignment.seg_span_to_raw(*seg)
    assert back == (start, start + len("Hà Nội"))
    assert CONTEXT[back[0] : back[1]] == "Hà Nội"


def test_span_with_punctuation_gap_is_shrunk_to_real_characters():
    alignment = sa.align_texts(CONTEXT, SEG_CONTEXT)
    start = CONTEXT.index("Nội,")
    seg = alignment.raw_span_to_seg(start, start + 4)  # "Nội,"
    assert seg is not None and SEG_CONTEXT[seg[0] : seg[1]] == "Nội ,"


def test_span_of_whitespace_only_has_no_alignment():
    alignment = sa.align_texts("a  b", "a b")
    assert alignment.raw_span_to_seg(1, 3) is None
    assert alignment.seg_span_to_raw(1, 2) is None


def test_decomposed_unicode_is_aligned_by_cluster():
    raw = "Ha\u0300 Nội"  # "à" tổ hợp (a + dấu huyền), bộ tách từ trả về NFC
    segmented = fake_segmenter(raw)
    assert segmented == "Hà_Nội"
    alignment = sa.align_texts(raw, segmented)
    assert alignment.mismatches == 0
    assert alignment.raw_span_to_seg(0, 3) == (0, 2)  # "Ha\u0300" → "Hà"
    assert alignment.seg_span_to_raw(0, 2) == (0, 3)  # cắt trọn cả dấu kết hợp


def test_literal_underscore_in_raw_text_is_kept_as_real_character():
    alignment = sa.align_texts("a_b c", "a_b c")
    assert alignment.mismatches == 0
    assert alignment.raw_span_to_seg(0, 3) == (0, 3)


def test_changed_character_is_counted_but_alignment_continues():
    alignment = sa.align_texts("abc def", "aXc def")  # bộ tách từ đổi "b" thành "X"
    assert alignment.mismatches == 1
    seg = alignment.raw_span_to_seg(4, 7)
    assert seg is not None and "aXc def"[seg[0] : seg[1]] == "def"


def test_dropped_raw_character_resyncs_and_counts_mismatch():
    alignment = sa.align_texts("ab\u200bc def", "abc def")  # ký tự zero-width bị bỏ
    assert alignment.mismatches >= 1
    seg = alignment.raw_span_to_seg(5, 8)
    assert seg is not None and "abc def"[seg[0] : seg[1]] == "def"


def test_mid_word_detection():
    alignment = sa.align_texts(CONTEXT, SEG_CONTEXT)
    start = CONTEXT.index("Hà")
    seg = alignment.raw_span_to_seg(start, start + 2)  # chỉ "Hà" của "Hà_Nội"
    assert seg is not None
    assert not alignment.starts_mid_word(seg[0])
    assert alignment.ends_mid_word(seg[1])
    full = alignment.raw_span_to_seg(start, start + len("Hà Nội"))
    assert full is not None and not alignment.ends_mid_word(full[1])


def test_char_span_to_token_span():
    offsets = [None, (0, 3), (4, 8), (9, 12), None]
    assert sa.char_span_to_token_span(offsets, 4, 8) == (2, 2, True)
    assert sa.char_span_to_token_span(offsets, 5, 8) == (2, 2, False)  # cắt giữa token
    assert sa.char_span_to_token_span(offsets, 0, 12) == (1, 3, True)
    assert sa.char_span_to_token_span(offsets, 6, 10) == (2, 3, False)
    assert sa.char_span_to_token_span(offsets, 20, 25) is None
    assert sa.char_span_to_token_span(offsets, 5, 5) is None


def test_locate_answer_statuses():
    start = CONTEXT.index("1993")
    assert sa.locate_answer(CONTEXT, "1993", start) == ((start, start + 4), sa.STATUS_OK)
    relocated = sa.locate_answer(CONTEXT, "1993", 0)  # nhãn lệch vị trí
    assert relocated == ((start, start + 4), sa.STATUS_RELOCATED)
    assert sa.locate_answer(CONTEXT, "Huế", 0) is None
    assert sa.locate_answer(CONTEXT, "", 0) is None


def test_align_answer_without_and_with_segmentation():
    start = CONTEXT.index("Hà Nội")
    plain = sa.align_answer(CONTEXT, "Hà Nội", start)
    assert plain.status == sa.STATUS_OK and plain.seg_span == plain.raw_span == (start, start + 6)

    alignment = sa.align_texts(CONTEXT, SEG_CONTEXT)
    segmented = sa.align_answer(CONTEXT, "Hà Nội", start, alignment)
    assert segmented.seg_span is not None and SEG_CONTEXT[slice(*segmented.seg_span)] == "Hà_Nội"
    assert segmented.mid_word is False
    mid = sa.align_answer(CONTEXT, "Hà", start, alignment)
    assert mid.mid_word is True
    assert sa.align_answer(CONTEXT, "Huế", 0, alignment).status == sa.STATUS_UNALIGNED


# =============================================================== bộ mã hóa chậm (encoding.py)
class FakeSlowTokenizer:
    is_fast = False
    unk_token = "<unk>"
    PIECES = {"chào": ["ch@@", "ào"], "Hà_Nội": ["Hà_Nội"], "xyz": ["<unk>"]}
    IDS = {"ch@@": 5, "ào": 6, "Hà_Nội": 7, "<unk>": 3}

    def tokenize(self, word):
        return list(self.PIECES[word])

    def convert_tokens_to_ids(self, pieces):
        return [self.IDS[p] for p in pieces]


def test_slow_encoder_computes_subword_offsets_per_word():
    encoder = enc.make_encoder(FakeSlowTokenizer())
    ids, offsets = encoder("chào Hà_Nội xyz")
    assert ids == [5, 6, 7, 3]
    assert offsets == [(0, 2), (2, 4), (5, 11), (12, 15)]


def test_layout_from_tokenizer_falls_back_to_bos_eos():
    layout = enc.layout_from_tokenizer(
        SimpleNamespace(cls_token_id=None, sep_token_id=None, bos_token_id=0, eos_token_id=2)
    )
    assert (layout.cls_id, layout.sep_id, layout.num_special) == (0, 2, 4)
    with pytest.raises(ValueError):
        enc.layout_from_tokenizer(SimpleNamespace(cls_token_id=None, sep_token_id=None, bos_token_id=None, eos_token_id=None))


# =============================================================== cửa sổ trượt (T032)
LONG_CONTEXT = " ".join(f"w{i}" for i in range(20))
LONG_QUESTION = "câu hỏi mẫu"  # 3 token


def long_sample(answer: str | None = "w9 w10", impossible: bool = False) -> dict:
    sample = {"qid": "q1", "question": LONG_QUESTION, "context": LONG_CONTEXT, "is_impossible": impossible}
    if answer is not None and not impossible:
        sample["answers"] = [answer]
        sample["answer_starts"] = [LONG_CONTEXT.index(answer)]
    else:
        sample["answers"], sample["answer_starts"] = [], []
    return sample


def test_window_starts_overlap_and_validation():
    assert sw.window_starts(20, 6, 2) == [0, 4, 8, 12, 16]
    assert sw.window_starts(6, 6, 2) == [0]
    assert sw.window_starts(5, 6, 2) == [0]
    assert sw.window_starts(0, 6, 2) == [0]
    with pytest.raises(ValueError):
        sw.window_starts(20, 6, 6)  # stride phải < sức chứa
    with pytest.raises(ValueError):
        sw.window_starts(20, 0, 0)


def test_features_have_six_fields_and_respect_max_len():
    features = sw.build_features(long_sample(), whitespace_encoder, LAYOUT, max_len=13, stride=2)
    assert len(features) == 5
    for feature in features:
        assert tuple(feature) == sw.FEATURE_KEYS
        length = len(feature["input_ids"])
        assert length <= 13
        assert len(feature["attention_mask"]) == len(feature["offset_mapping"]) == length
        assert feature["example_id"] == "q1"
        assert feature["input_ids"][0] == LAYOUT.cls_id and feature["input_ids"][-1] == LAYOUT.sep_id


def test_offsets_are_none_outside_context_and_raw_char_inside():
    feature = sw.build_features(long_sample(), whitespace_encoder, LAYOUT, max_len=13, stride=2)[2]  # token 8..13
    offsets = feature["offset_mapping"]
    assert all(o is None for o in offsets[:6]) and offsets[-1] is None  # <s> Q </s></s> và </s> cuối
    assert LONG_CONTEXT[offsets[6][0] : offsets[6][1]] == "w8"
    assert LONG_CONTEXT[offsets[-2][0] : offsets[-2][1]] == "w13"
    assert feature["input_ids"][6:-1] == [1000 + i for i in range(8, 14)]


def test_label_is_zero_when_answer_outside_window_and_shifted_inside():
    features = sw.build_features(long_sample("w9 w10"), whitespace_encoder, LAYOUT, max_len=13, stride=2)
    labels = [(f["start_positions"], f["end_positions"]) for f in features]
    assert labels == [(0, 0), (0, 0), (7, 8), (0, 0), (0, 0)]  # chỉ cửa sổ 8..13 chứa trọn "w9 w10"
    window = features[2]
    start, end = window["start_positions"], window["end_positions"]
    answer = LONG_CONTEXT[window["offset_mapping"][start][0] : window["offset_mapping"][end][1]]
    assert answer == "w9 w10"


def test_answer_split_between_windows_is_labeled_zero_everywhere_it_does_not_fit():
    # "w3 w4 w5 w6 w7 w8" (6 token) bắt đầu ở 3: cửa sổ [0,6) thiếu w6.., cửa sổ [4,10) thiếu w3
    sample = long_sample("w3 w4 w5 w6 w7 w8")
    features = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=13, stride=2)
    assert [(f["start_positions"], f["end_positions"]) for f in features] == [(0, 0)] * 5


def test_impossible_and_missing_answers_are_labeled_zero():
    for sample in (long_sample(impossible=True), long_sample(answer=None)):
        stats: Counter = Counter()
        features = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=13, stride=2, stats=stats)
        assert all((f["start_positions"], f["end_positions"]) == (0, 0) for f in features)
        assert stats == Counter({"no_answer": 1})


def test_unaligned_answer_is_counted_and_labeled_zero():
    sample = long_sample("w9 w10")
    sample["answers"] = ["không có trong văn bản"]
    stats: Counter = Counter()
    features = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=13, stride=2, stats=stats)
    assert stats == Counter({"unaligned": 1})
    assert all((f["start_positions"], f["end_positions"]) == (0, 0) for f in features)


def test_question_is_truncated_and_short_context_gives_one_window():
    sample = {"qid": "q2", "question": "một hai ba bốn năm sáu", "context": "a b c", "answers": ["b"],
              "answer_starts": [2], "is_impossible": False}
    (feature,) = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=64, stride=8, question_max_len=2)
    assert feature["input_ids"][:5] == [0, 1000, 1001, 2, 2]  # <s> + 2 token câu hỏi + </s></s>
    assert (feature["start_positions"], feature["end_positions"]) == (6, 6)  # "b" là token ngữ cảnh thứ hai
    assert len(feature["input_ids"]) == 5 + 3 + 1


def test_empty_context_still_yields_one_feature():
    sample = {"qid": "q3", "question": "hỏi gì", "context": "", "answers": [], "answer_starts": [],
              "is_impossible": True}
    (feature,) = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=16, stride=4)
    assert (feature["start_positions"], feature["end_positions"]) == (0, 0)


def test_word_segmented_features_use_raw_offsets_and_align_labels():
    start = CONTEXT.index("Hà Nội")
    sample = {"qid": "q4", "question": "Ở đâu", "context": CONTEXT, "answers": ["Hà Nội"],
              "answer_starts": [start], "is_impossible": False}
    stats: Counter = Counter()
    (feature,) = sw.build_features(
        sample, whitespace_encoder, LAYOUT, max_len=64, stride=8, segmenter=fake_segmenter, stats=stats
    )
    assert stats == Counter({"ok": 1})
    # <s> + 2 token câu hỏi + 2 </s> = 5 token trước ngữ cảnh; "Hà_Nội" là token ngữ cảnh thứ ba (chỉ số 2)
    assert (feature["start_positions"], feature["end_positions"]) == (7, 7)
    offsets = feature["offset_mapping"]
    assert CONTEXT[offsets[7][0] : offsets[7][1]] == "Hà Nội"  # offset tính trên ngữ cảnh GỐC chưa tách từ
    comma = offsets[8]
    assert CONTEXT[comma[0] : comma[1]] == ","


def test_word_segmented_mid_word_answer_expands_to_whole_word_and_is_recorded():
    start = CONTEXT.index("Hà")
    sample = {"qid": "q5", "question": "Ở đâu", "context": CONTEXT, "answers": ["Hà"],
              "answer_starts": [start], "is_impossible": False}
    stats: Counter = Counter()
    (feature,) = sw.build_features(
        sample, whitespace_encoder, LAYOUT, max_len=64, stride=8, segmenter=fake_segmenter, stats=stats
    )
    assert stats == Counter({"ok_mid_word": 1})
    assert (feature["start_positions"], feature["end_positions"]) == (7, 7)


def test_wrong_answer_start_is_relocated():
    sample = {"qid": "q6", "question": "Năm nào", "context": CONTEXT, "answers": ["thành lập"],
              "answer_starts": [0], "is_impossible": False}  # nhãn lệch: thực tế ở giữa câu
    stats: Counter = Counter()
    (feature,) = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=64, stride=8, stats=stats)
    assert stats == Counter({"relocated": 1})
    offsets = feature["offset_mapping"]
    start, end = feature["start_positions"], feature["end_positions"]
    assert (start, end) == (11, 12)  # 5 token đặc biệt/câu hỏi + token ngữ cảnh thứ 6 và 7
    assert CONTEXT[offsets[start][0] : offsets[end][1]] == "thành lập"


def test_build_dataset_features_encodes_each_context_once_and_returns_contexts():
    calls: list[str] = []

    def counting_encoder(text: str):
        calls.append(text)
        return whitespace_encoder(text)

    samples = [
        {"qid": "a", "question": "hỏi một", "context": "x y z", "answers": ["y"], "answer_starts": [2], "is_impossible": False},
        {"qid": "b", "question": "hỏi hai", "context": "x y z", "answers": [], "answer_starts": [], "is_impossible": True},
    ]
    features, contexts, stats = sw.build_dataset_features(samples, counting_encoder, LAYOUT, max_len=32, stride=4)
    assert contexts == {"a": "x y z", "b": "x y z"}
    assert calls.count("x y z") == 1  # ngữ cảnh chung chỉ mã hóa một lần
    assert stats == Counter({"ok": 1, "no_answer": 1})
    assert sw.count_windows(features) == Counter({"a": 1, "b": 1})


# =============================================================== nạp và chia ViQuAD (T033)
def make_row(i: int, title: str, impossible: bool = False, answers=None) -> dict:
    context = f"Nội dung bài {title} số {i}."
    if answers is None:
        answers = {"text": [] if impossible else ["Nội dung"], "answer_start": [] if impossible else [0]}
    return {"id": f"q{i}", "title": title, "context": context, "question": f"Câu hỏi {i}?",
            "answers": answers, "is_impossible": impossible}


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_viquad_row_to_sample_fields():
    sample = du.viquad_row_to_sample(make_row(1, "Hà Nội"))
    assert sample["qid"] == "q1" and sample["domain"] == "wiki" and sample["positive_ids"] == []
    assert sample["answers"] == ["Nội dung"] and sample["answer_starts"] == [0]
    impossible = du.viquad_row_to_sample(make_row(2, "Hà Nội", impossible=True))
    assert impossible["is_impossible"] is True and impossible["answers"] == [] and impossible["answer_starts"] == []
    with pytest.raises(ValueError):
        du.viquad_row_to_sample({**make_row(3, "Huế"), "answers": None})
    with pytest.raises(ValueError):
        du.viquad_row_to_sample(make_row(4, "Huế", answers={"text": ["a", "b"], "answer_start": [0]}))


def test_load_viquad_samples_rejects_duplicate_qid(tmp_path):
    rows = [make_row(1, "A"), make_row(1, "B")]
    write_jsonl(tmp_path / "train.jsonl", rows)
    with pytest.raises(ValueError, match="trùng"):
        du.load_viquad_samples(tmp_path / "train.jsonl")


def make_corpus_dirs(tmp_path: Path, n_titles: int = 10) -> dict:
    train_rows = [make_row(100 * t + j, f"Bài {t}") for t in range(n_titles) for j in range(3)]
    test_rows = [make_row(10000 + j, f"Bài test {j}") for j in range(4)]
    write_jsonl(tmp_path / "raw" / "train.jsonl", train_rows)
    write_jsonl(tmp_path / "raw" / "validation.jsonl", test_rows)
    return {"raw_dir": "raw", "train_file": "train.jsonl", "test_file": "validation.jsonl"}


def test_split_train_val_by_title_has_no_shared_article(tmp_path):
    cfg = make_corpus_dirs(tmp_path)
    samples = du.load_viquad_samples(tmp_path / "raw" / "train.jsonl")
    train, val = du.split_train_val(samples, ["Bài 2", "Bài 7"])
    assert {s["title"] for s in val} == {"Bài 2", "Bài 7"} and len(val) == 6
    assert not {s["title"] for s in train} & {s["title"] for s in val}
    assert len(train) + len(val) == len(samples)
    assert cfg["train_file"] == "train.jsonl"


def test_split_train_val_rejects_titles_not_in_data():
    samples = [du.viquad_row_to_sample(make_row(1, "A")), du.viquad_row_to_sample(make_row(2, "B"))]
    with pytest.raises(ValueError):
        du.split_train_val(samples, ["Không có bài này"])
    with pytest.raises(ValueError):
        du.split_train_val(samples, ["A", "B"])  # train rỗng


def test_load_viquad_splits_reads_fixed_val_titles_and_reports(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_val_titles_path": "splits/val.txt", "wiki_test_qids_path": "splits/test.txt"}
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "val.txt").write_text("Bài 1\nBài 4\n", encoding="utf-8")
    (tmp_path / "splits" / "test.txt").write_text("\n".join(f"q{10000 + j}" for j in range(4)) + "\n", encoding="utf-8")
    splits = du.load_viquad_splits(cfg, root=tmp_path)
    assert {s["title"] for s in splits.val} == {"Bài 1", "Bài 4"}
    assert len(splits.train) == 24 and len(splits.test) == 4
    assert splits.report["val_titles_source"] == "splits/val.txt"
    assert splits.report["num_val_titles"] == 2 and splits.report["test_train_shared_titles"] == 0


def test_load_viquad_splits_computes_val_in_memory_without_writing(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_val_titles_path": "splits/absent.txt"}
    first = du.load_viquad_splits(cfg, seed=42, root=tmp_path)
    second = du.load_viquad_splits(cfg, seed=42, root=tmp_path)
    assert [s["qid"] for s in first.val] == [s["qid"] for s in second.val]  # tất định
    assert len({s["title"] for s in first.val}) == 1  # max(1, int(10 * 0.1))
    assert not (tmp_path / "splits").exists()  # không ghi ra data/splits
    assert "bộ nhớ" in first.report["val_titles_source"]


def test_load_viquad_splits_rejects_mismatching_test_qid_list(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_test_qids_path": "test.txt", "wiki_val_titles_path": "val.txt"}
    (tmp_path / "val.txt").write_text("Bài 1\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("q10000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="khác"):
        du.load_viquad_splits(cfg, root=tmp_path)


def test_check_no_leakage_detects_shared_qid_and_title():
    a = du.viquad_row_to_sample(make_row(1, "A"))
    b = du.viquad_row_to_sample(make_row(2, "B"))
    c = du.viquad_row_to_sample(make_row(3, "C"))
    overlap = du.check_no_leakage([a], [b], [c])
    assert overlap == {
        "test_train_shared_titles": 0,
        "test_val_shared_titles": 0,
        "test_train_shared_contexts": 0,
        "test_val_shared_contexts": 0,
    }
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [a], [c])  # Train và Val cùng qid
    shared_title = {**du.viquad_row_to_sample(make_row(9, "A"))}
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [shared_title], [c])  # Train và Val chung tiêu đề


def test_check_no_leakage_allows_independent_test_qid_but_blocks_test_title_or_context_overlap():
    a = du.viquad_row_to_sample(make_row(1, "Bài Train"))
    b = du.viquad_row_to_sample(make_row(2, "Bài Val"))
    # UIT-ViQuAD 2.0 đánh số id độc lập giữa train.jsonl và validation.jsonl: cùng qid khác bài/ngữ cảnh là hợp lệ.
    same_qid_test = du.viquad_row_to_sample(make_row(1, "Bài Test Khác"))
    overlap = du.check_no_leakage([a], [b], [same_qid_test])
    assert overlap["test_train_shared_titles"] == 0 and overlap["test_train_shared_contexts"] == 0

    # Nhưng chung tiêu đề hoặc ngữ cảnh với test phải bị chặn.
    shared_title_test = du.viquad_row_to_sample(make_row(99, "Bài Train"))
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [b], [shared_title_test])
    shared_val_title_test = du.viquad_row_to_sample(make_row(98, "Bài Val"))
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [b], [shared_val_title_test])

    shared_ctx_test = {**du.viquad_row_to_sample(make_row(97, "Tiêu đề khác")), "context": a["context"]}
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [b], [shared_ctx_test])
    shared_val_ctx_test = {**du.viquad_row_to_sample(make_row(96, "Tiêu đề khác nữa")), "context": b["context"]}
    with pytest.raises(AssertionError):
        du.check_no_leakage([a], [b], [shared_val_ctx_test])


@pytest.mark.parametrize("raw_form,answer_form", [("NFD", "NFC"), ("NFC", "NFD")])
@pytest.mark.parametrize("segmented", [False, True])
def test_unicode_answer_survives_alignment_and_feature_labels(raw_form, answer_form, segmented):
    context = unicodedata.normalize(raw_form, "Ở Hà Nội trời đẹp.")
    answer = unicodedata.normalize(answer_form, "Hà Nội")
    start = context.index("H")
    raw_answer = unicodedata.normalize(raw_form, "Hà Nội")
    assert sa.locate_answer(context, answer, start) == ((start, start + len(raw_answer)), sa.STATUS_OK)
    sample = {"qid": "unicode", "question": "ở đâu", "context": context, "answers": [answer],
              "answer_starts": [start], "is_impossible": False}
    stats = Counter()
    features = sw.build_features(sample, whitespace_encoder, LAYOUT, max_len=32, stride=4,
                                 segmenter=fake_segmenter if segmented else None, stats=stats)
    assert stats == Counter({"ok": 1})
    for feature in features:
        first, last = feature["start_positions"], feature["end_positions"]
        assert first > 0 and last >= first
        offsets = feature["offset_mapping"]
        extracted = context[offsets[first][0]:offsets[last][1]]
        assert extracted == raw_answer


def test_unicode_relocation_uses_nearest_original_character_position():
    raw = "Hà Nội | Ha\u0300 No\u0323\u0302i"
    target_start = raw.index("Ha\u0300")
    assert sa.locate_answer(raw, "Hà Nội", target_start + 1) == ((target_start, len(raw)), sa.STATUS_RELOCATED)
    assert sa.locate_answer("q\u0301", "q", -1) is None  # không bỏ dấu để tạo một đáp án khác
    assert sa.locate_answer(raw, "Huế", 0) is None


def test_leakage_qid_guard_is_independent_of_title_and_context():
    a = du.viquad_row_to_sample(make_row(1, "Train"))
    b = du.viquad_row_to_sample(make_row(2, "Val"))
    c = du.viquad_row_to_sample(make_row(3, "Test"))
    with pytest.raises(AssertionError, match="qid"):
        du.check_no_leakage([a], [{**b, "qid": a["qid"]}], [c])
    # ID của validation gốc độc lập cả với train lẫn val.
    du.check_no_leakage([a], [b], [{**c, "qid": b["qid"]}])


@pytest.mark.parametrize("left,right", [(0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("field", ["title", "context"])
def test_leakage_blocks_normalized_overlap_for_every_pair(left, right, field):
    parts = [[du.viquad_row_to_sample(make_row(i, f"Article {i}"))] for i in range(3)]
    parts[left][0][field] = "  Hà   Nội "
    parts[right][0][field] = unicodedata.normalize("NFD", "Hà\tNội")
    with pytest.raises(AssertionError):
        du.check_no_leakage(*parts)


def test_loader_preserves_independent_ids_and_original_validation(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_val_titles_path": "val.txt", "wiki_test_qids_path": "test.txt",
                                       "strict_splits": True}
    (tmp_path / "val.txt").write_text("Bài 1\n", encoding="utf-8")
    test_rows = [make_row(0, "Test A"), make_row(100, "Test B")]
    write_jsonl(tmp_path / "raw" / "validation.jsonl", test_rows)
    (tmp_path / "test.txt").write_text("q0\nq100\n", encoding="utf-8")
    splits = du.load_viquad_splits(cfg, root=tmp_path)
    assert splits.test == [du.viquad_row_to_sample(row) for row in test_rows]
    assert {s["qid"] for s in splits.test} & {s["qid"] for s in splits.train} == {"q0"}
    assert {s["qid"] for s in splits.test} & {s["qid"] for s in splits.val} == {"q100"}
    assert len(splits.train) + len(splits.val) == 30


@pytest.mark.parametrize("key", ["wiki_val_titles_path", "wiki_test_qids_path"])
@pytest.mark.parametrize("provided", [False, True])
def test_strict_loader_requires_both_fixed_lists(tmp_path, key, provided):
    cfg = make_corpus_dirs(tmp_path) | {"strict_splits": True,
                                       "wiki_val_titles_path": "val.txt", "wiki_test_qids_path": "test.txt"}
    (tmp_path / "val.txt").write_text("Bài 1\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("\n".join(f"q{10000+j}" for j in range(4)), encoding="utf-8")
    if provided:
        cfg[key] = "missing.txt"
    else:
        del cfg[key]
    with pytest.raises((ValueError, FileNotFoundError), match=key):
        du.load_viquad_splits(cfg, root=tmp_path)


def test_configured_test_list_cannot_silently_disappear_in_development(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_test_qids_path": "missing.txt"}
    with pytest.raises(FileNotFoundError, match="wiki_test_qids_path"):
        du.load_viquad_splits(cfg, root=tmp_path)


def test_partial_stale_val_list_is_rejected(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"wiki_val_titles_path": "val.txt"}
    (tmp_path / "val.txt").write_text("Bài 1\nKhông tồn tại\n", encoding="utf-8")
    with pytest.raises(ValueError):
        du.load_viquad_splits(cfg, root=tmp_path)


def test_development_fallback_requires_explicit_opt_out_and_never_writes_lists(tmp_path):
    cfg = make_corpus_dirs(tmp_path) | {"strict_splits": False,
                                       "wiki_val_titles_path": "splits/not-yet-built.txt",
                                       "wiki_test_qids_path": None}
    first = du.load_viquad_splits(cfg, seed=42, root=tmp_path)
    second = du.load_viquad_splits(cfg, seed=42, root=tmp_path)
    assert first.val == second.val and not first.report["strict_splits"]
    assert not (tmp_path / "splits").exists()


@pytest.mark.parametrize("key", ["wiki_val_titles_path", "wiki_test_qids_path"])
def test_loader_rejects_duplicate_fixed_list_entries(tmp_path, key):
    cfg = make_corpus_dirs(tmp_path) | {"strict_splits": True,
                                       "wiki_val_titles_path": "val.txt", "wiki_test_qids_path": "test.txt"}
    (tmp_path / "val.txt").write_text("Bài 1\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("\n".join(f"q{10000+j}" for j in range(4)), encoding="utf-8")
    path = tmp_path / cfg[key]
    path.write_text(path.read_text(encoding="utf-8") + "\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        du.load_viquad_splits(cfg, root=tmp_path)


@pytest.mark.parametrize("invalid", ["false", 1, None])
def test_loader_rejects_nonboolean_strict_splits(tmp_path, invalid):
    cfg = make_corpus_dirs(tmp_path) | {"strict_splits": invalid}
    with pytest.raises(ValueError, match="strict_splits"):
        du.load_viquad_splits(cfg, root=tmp_path)


@pytest.mark.parametrize("content", ["", "x\nx\n", "Hà Nội\nHa\u0300 No\u0323\u0302i\n"])
def test_fixed_lists_reject_empty_or_normalized_duplicates(tmp_path, content):
    path = tmp_path / "ids.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        du.load_id_list(path)


def test_fast_encoder_offsets_flow_through_windows_to_original_span():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"<unk>": 0, "Hà": 1, "Nội": 2, "đẹp": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    encoder = enc.make_encoder(tokenizer)
    ids, offsets = encoder("Hà Nội đẹp")
    assert ids == [1, 2, 3] and offsets == [(0, 2), (3, 6), (7, 10)]
    sample = {"qid": "fast", "question": "đâu", "context": "Hà Nội đẹp", "answers": ["Hà Nội"],
              "answer_starts": [0], "is_impossible": False}
    feature, = sw.build_features(sample, encoder, LAYOUT, max_len=32, stride=4)
    first, last = feature["start_positions"], feature["end_positions"]
    offsets = feature["offset_mapping"]
    assert sample["context"][offsets[first][0]:offsets[last][1]] == "Hà Nội"


def test_slow_phobert_bpe_offsets_flow_through_segmented_features():
    # Tách từ -> BPE nhiều mảnh -> offset trên ngữ cảnh gốc, không tải model.
    class BpeTokenizer(FakeSlowTokenizer):
        PIECES = {"chào": ["ch@@", "ào"], "Hà_Nội": ["Hà@@", "_N@@", "ội"], "xyz": ["<unk>"]}
        IDS = {"ch@@": 5, "ào": 6, "Hà@@": 7, "_N@@": 8, "ội": 9, "<unk>": 3}

    sample = {"qid": "slow", "question": "xyz", "context": "chào Hà Nội xyz", "answers": ["Hà Nội"],
              "answer_starts": [5], "is_impossible": False}
    feature, = sw.build_features(sample, enc.make_encoder(BpeTokenizer()), LAYOUT, max_len=32, stride=4,
                                 segmenter=fake_segmenter)
    first, last = feature["start_positions"], feature["end_positions"]
    assert feature["input_ids"][first:last+1] == [7, 8, 9]
    offsets = feature["offset_mapping"]
    assert sample["context"][offsets[first][0]:offsets[last][1]] == "Hà Nội"
