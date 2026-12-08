from shopassist.generation import Meta
from shopassist.grounding import extract_numbers, grounding_check
from shopassist.types import Chunk, Hit


def hit(chunk_id="returns_policy#s01", text="消費者可在收到商品後 7 日內解除契約。"):
    chunk = Chunk(chunk_id, "returns_policy", "1.0", "退換貨", "七日猶豫期", text)
    return Hit(chunk, 1, 0.1, 1.0, 0.9)


def test_fr07_arabic_and_chinese_number_forms_match():
    result = grounding_check("收到後七日內可解除契約。", Meta(True, ["returns_policy#s01"], parsed=True), [hit()], "")
    assert result.passed
    assert extract_numbers("退款期限為 1,000 元，另有 15 日") == {"1000", "15"}


def test_fr07_rejects_citation_outside_top_k_and_missing_citation():
    invalid = grounding_check("可在 7 日內解除契約。", Meta(True, ["other#s01"]), [hit()], "")
    missing = grounding_check("可在 7 日內解除契約。", Meta(True, []), [hit()], "")
    assert not invalid.passed and invalid.reason == "citation_invalid"
    assert not missing.passed and missing.reason == "no_citation"


def test_fr07_rejects_unsupported_number_but_question_number_is_allowed():
    meta = Meta(True, ["returns_policy#s01"], parsed=True)
    unsupported = grounding_check("可在 30 日內解除契約。", meta, [hit()], "")
    allowed_from_question = grounding_check("可在 30 日內解除契約。", meta, [hit()], "30 日內收到商品")
    strict_handoff_note = grounding_check("可在 30 日內解除契約。", meta, [hit()], None)

    assert unsupported.unsupported_numbers == ["30"]
    assert allowed_from_question.passed
    assert not strict_handoff_note.passed


def test_fr07_chunk_ids_and_list_markers_are_not_policy_numbers():
    assert extract_numbers("[returns_policy#s07]\n1. 第一項") == set()
