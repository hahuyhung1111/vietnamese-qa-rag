"""Kiểm thử phần định dạng nội dung cho bản Chainlit thử nghiệm (`src/demo/chainlit_view.py`), không cần Chainlit.

Người sở hữu: Hà Huy Hưng
"""

from __future__ import annotations

from src.demo import chainlit_view as cv


def _result(**kw):
    base = {
        "question": "Sông Hồng bắt nguồn từ đâu?", "answer": "Vân Nam, Trung Quốc [1].", "cited_ids": ["c1"],
        "latency_sec": 2.5, "notices": [], "mock_components": [], "error": None, "status": "answer",
        "settings": {"domain_filter": "all", "retriever_mode": "hybrid", "reader_mode": "generative", "top_k": 2},
        "contexts": [
            {"id": "c1", "title": "Sông Hồng", "text": "Sông Hồng bắt nguồn từ Vân Nam.", "domain": "wiki",
             "source": "viquad", "rank": 1, "score": 3.14159, "cited": True},
            {"id": "c2", "title": "Phở", "text": "Phở là món ăn.", "domain": "wiki", "source": "wikipedia",
             "rank": 2, "score": 0.5, "cited": False},
        ],
    }
    base.update(kw)
    return base


def test_source_name_matches_citation_marker():
    # Chainlit biến chỗ nào trong câu trả lời trùng tên thẻ thành link mở khung bên: tên thẻ chính là "[n]".
    assert cv.source_name(1) == "[1]"


def test_source_elements_one_per_context_with_metadata_and_text():
    elements = cv.source_elements(_result())
    assert [e["name"] for e in elements] == ["[1]", "[2]"]
    first = elements[0]["content"]
    for text in ("Sông Hồng", "c1", "wiki", "viquad", "3.1416", "Sông Hồng bắt nguồn từ Vân Nam.", "Được trích dẫn"):
        assert text in first
    assert "Được trích dẫn" not in elements[1]["content"]
    assert all(e["display"] == "side" for e in elements)


def test_retrieval_step_summary():
    text = cv.retrieval_step_text(_result())
    assert "2 đoạn" in text and "hybrid" in text and "all" in text


def test_answer_step_summary():
    text = cv.answer_step_text(_result())
    assert "generative" in text and "1 đoạn được trích" in text and "2.50 giây" in text


def test_answer_markdown_keeps_citations_and_lists_all_sources():
    md = cv.answer_markdown(_result())
    assert md.startswith("Vân Nam, Trung Quốc [1].")
    # dòng nguồn cuối có đủ tên thẻ, nên đoạn không được trích vẫn mở được ở khung bên
    assert "[1] Sông Hồng" in md and "[2] Phở" in md
    assert "2.50 giây" in md


def test_answer_markdown_refusal_and_error():
    md = cv.answer_markdown(_result(status="refusal", cited_ids=[], answer="Không tìm thấy thông tin trong tài liệu."))
    assert "từ chối" in md.lower()
    md = cv.answer_markdown(_result(status="error", error="Lỗi X", answer="", contexts=[]))
    assert "Lỗi X" in md and "Nguồn" not in md


def test_answer_markdown_empty_question():
    assert cv.answer_markdown(_result(status="empty", answer="Vui lòng nhập câu hỏi.", contexts=[])) \
        == "Vui lòng nhập câu hỏi."


def test_answer_markdown_small_talk_is_just_the_reply():
    assert cv.answer_markdown(_result(status="smalltalk", answer="Chào bạn!", contexts=[], cited_ids=[])) \
        == "Chào bạn!"


def test_welcome_message_mentions_mock_components():
    assert "giả lập" in cv.welcome_markdown(["kho tài liệu"])
    assert "giả lập" not in cv.welcome_markdown([])


# ---------------------------------------------------------------- câu hỏi mẫu bấm sẵn
def test_example_actions_one_button_per_question():
    actions = cv.example_actions(["Câu một?", "Câu hai?"])
    assert [a["label"] for a in actions] == ["Câu một?", "Câu hai?"]
    assert [a["payload"] for a in actions] == [{"question": "Câu một?"}, {"question": "Câu hai?"}]
    assert all(a["name"] == cv.EXAMPLE_ACTION for a in actions)


def test_example_questions_from_config_strips_and_falls_back():
    assert cv.example_questions({"example_questions": ["  Câu một?  ", "", "Câu hai?"]}, ("Mặc định?",)) == [
        "Câu một?", "Câu hai?"]
    assert cv.example_questions({}, ("Mặc định?",)) == ["Mặc định?"]


def test_demo_config_has_example_questions():
    from src.runtime import load_config

    questions = cv.example_questions(load_config("configs/demo.yaml"), ())
    assert len(questions) == 9 and all(q.endswith("?") or q == "Xin chào" for q in questions)
    assert not any("nghĩa vụ Công an" in q for q in questions)  # đáp án theo NĐ 129/2015 đã bị thay thế
    assert "Di chúc gồm nhiều trang thì có bắt buộc mỗi trang phải có chữ ký không?" in questions
    assert "Mức lương trung bình của người lao động ở Pháp năm 2002 là bao nhiêu?" in questions
    assert "Công trình nào nằm dưới đỉnh Montmartre?" in questions


def test_follow_up_questions_continue_after_the_asked_one():
    qs = ["A?", "B?", "C?", "D?", "E?"]
    assert cv.follow_up_questions(qs, "B?", limit=3) == ["C?", "D?", "E?"]
    assert cv.follow_up_questions(qs, "D?", limit=3) == ["E?", "A?", "B?"]  # hết danh sách thì quay về đầu


def test_follow_up_questions_for_typed_question_start_from_top():
    qs = ["A?", "B?", "C?", "D?"]
    assert cv.follow_up_questions(qs, "Câu tự gõ?", limit=3) == ["A?", "B?", "C?"]
    assert cv.follow_up_questions(qs, "  B?  ", limit=10) == ["C?", "D?", "A?"]  # không gợi ý lại câu vừa hỏi
    assert cv.follow_up_questions([], "A?", limit=3) == []
