from shopassist.agent import Result
from shopassist.app import append_redacted_turn, show_handoff_button, status_label


def test_handoff_button_only_hidden_after_handoff():
    assert not show_handoff_button(None)
    assert show_handoff_button("ANSWERED")
    assert show_handoff_button("ABSTAIN")
    assert not show_handoff_button("HANDOFF")


def test_status_labels_are_user_facing():
    assert status_label("HANDOFF") == "已建立模擬轉接"
    assert status_label("other") == "other"


def test_transcript_stores_result_query_not_raw_email():
    messages = []
    result = Result(variant="C_shopassist", query="寄到 [EMAIL]", answer="收到")
    append_redacted_turn(messages, "寄到 person@example.com", result)
    assert messages[0]["content"] == result.query
    assert "person@example.com" not in repr(messages)

