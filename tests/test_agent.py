import numpy as np
import pytest

from shopassist.agent import Agent, Switches
from shopassist.gates import Thresholds
from shopassist.handoff import TicketStore
from shopassist.kb_loader import load_kb
from shopassist.llm.base import LLMError, LLMResponse
from shopassist.llm.mock import RuleMock, ScriptedMock
from shopassist.retriever import HybridRetriever
from shopassist.types import Status


class FakeEmbedder:
    def encode(self, texts):
        values = []
        for text in texts:
            text = text.lower()
            returns = sum(text.count(term) for term in ("退貨", "退換", "退款", "猶豫期"))
            shipping = sum(text.count(term) for term in ("配送", "運費", "物流"))
            values.append([returns + 0.2, shipping + 0.2, 1.0])
        array = np.asarray(values, dtype=float)
        return array / np.linalg.norm(array, axis=1, keepdims=True)


@pytest.fixture
def retriever():
    return HybridRetriever(load_kb("kb"), mode="hybrid", k=5, embedder=FakeEmbedder())


def test_fr04_score_gate_blocks_llm_call(retriever):
    mock = ScriptedMock(["should not be consumed"])
    agent = Agent(
        "C_shopassist",
        retriever,
        mock,
        thresholds=Thresholds(dense_hi=1.01, dense_lo=1.0, coverage_min=1.0),
    )

    result = agent.answer("退貨期限是幾天")

    assert result.status == Status.ABSTAIN.value
    assert mock.calls == []


def test_fr06_can_answer_false_or_null_abstains(retriever):
    replies = (
        '答案 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":false,"citations":["returns_policy#s01"]}',
        "答案 [returns_policy#s01]",
        '答案 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":"true","citations":["returns_policy#s01"]}',
    )
    for variant in Agent.VARIANTS:
        for reply in replies:
            mock = ScriptedMock([reply])
            result = Agent(variant, retriever, mock).answer("退貨期限是幾天")
            assert result.status == Status.ABSTAIN.value
            assert result.answer


def test_fr07_bad_citation_or_unsupported_number_abstains(retriever):
    replies = [
        '答案 [elsewhere#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["elsewhere#s01"]}',
        '退貨可以在 30 日內辦理 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["returns_policy#s01"]}',
    ]
    for reply in replies:
        result = Agent("C_shopassist", retriever, ScriptedMock([reply])).answer("退貨期限是幾天")
        assert result.status == Status.ABSTAIN.value


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("退貨期限是幾天", Status.ANSWERED),
        ("退款幾天會到信用卡帳單", Status.ABSTAIN),
        ("我買的耳機還能退嗎", Status.CLARIFY),
        ("幫我查訂單", Status.HANDOFF),
    ],
)
def test_fr03_stage2_example_scenarios(retriever, query, status, tmp_path):
    mock = RuleMock()
    result = Agent("C_shopassist", retriever, mock, tickets=TicketStore(tmp_path / "tickets.jsonl")).answer(query)

    assert result.status == status.value
    if status is Status.CLARIFY:
        assert mock.calls == []
    if status is Status.HANDOFF:
        assert "模擬轉接，未通知任何真人客服。" in result.answer
        assert result.ticket["status"] == "SIMULATED_PENDING"


def test_fr10_sensitive_data_gets_fixed_reply_and_is_never_sent_to_llm(retriever):
    mock = ScriptedMock([])
    result = Agent("C_shopassist", retriever, mock).answer("我的卡號是 4111 1111 1111 1111")

    assert result.status == Status.ANSWERED.value
    assert "4111" not in result.query
    assert mock.calls == []


def test_nfr04_all_variants_send_only_redacted_question(retriever):
    reply = '已收到 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["returns_policy#s01"]}'
    for variant in ("A_llm_only", "B_rag_basic"):
        mock = ScriptedMock([reply])
        result = Agent(variant, retriever, mock).answer("聯絡 alan@example.com")
        assert "alan@example.com" not in result.query
        assert "alan@example.com" not in mock.calls[0].user


def test_fr13_variants_a_and_b_skip_intent_and_gates(retriever):
    reply = '我會查詢帳單 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["returns_policy#s01"]}'
    for variant in ("A_llm_only", "B_rag_basic"):
        mock = ScriptedMock([reply])
        result = Agent(variant, retriever, mock).answer("幫我查訂單")
        assert result.status == Status.ANSWERED.value
        assert len(mock.calls) == 1
        assert result.gate == {}


def test_fr15_disabling_score_gate_allows_generation(retriever):
    mock = RuleMock()
    agent = Agent(
        "C_shopassist",
        retriever,
        mock,
        thresholds=Thresholds(dense_hi=1.01, dense_lo=1.0, coverage_min=1.0),
        switches=Switches(score_gate=False),
    )

    result = agent.answer("退貨期限是幾天")
    assert result.gate["passed"] is False
    assert mock.calls
    assert result.status == Status.ANSWERED.value


def test_fr15_sufficiency_and_grounding_switches_control_status(retriever):
    chunk_id = retriever.retrieve("退貨期限是幾天").hits[0].chunk.chunk_id
    insufficient = f'政策 [{chunk_id}]\n<<ANSWER_META>>{{"can_answer":false,"citations":["{chunk_id}"]}}'
    result = Agent(
        "C_shopassist", retriever, ScriptedMock([insufficient]), switches=Switches(sufficiency_gate=False)
    ).answer("退貨期限是幾天")
    assert result.status == Status.ANSWERED.value

    invalid_citation = '政策 [wrong#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["wrong#s01"]}'
    blocked = Agent("C_shopassist", retriever, ScriptedMock([invalid_citation])).answer("退貨期限是幾天")
    allowed = Agent(
        "C_shopassist", retriever, ScriptedMock([invalid_citation]), switches=Switches(grounding_check=False)
    ).answer("退貨期限是幾天")
    assert blocked.status == Status.ABSTAIN.value
    assert allowed.status == Status.ANSWERED.value


def test_fr15_disabling_intent_rules_routes_to_retrieval(retriever):
    mock = RuleMock()
    result = Agent(
        "C_shopassist", retriever, mock, switches=Switches(intent_rules=False)
    ).answer("幫我查訂單")

    assert result.route == "RETRIEVE"
    assert mock.calls


def test_nfr03_status_depends_on_structured_metadata_not_refusal_wording(retriever):
    answers = [
        '我不知道，但政策寫 7 日 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["returns_policy#s01"]}',
        '我可以說明，政策寫 7 日 [returns_policy#s01]\n<<ANSWER_META>>{"can_answer":true,"citations":["returns_policy#s01"]}',
    ]
    statuses = [
        Agent("C_shopassist", retriever, ScriptedMock([answer])).answer("退貨期限 7 日")
        .status
        for answer in answers
    ]
    assert statuses == [Status.ANSWERED.value, Status.ANSWERED.value]


def test_llm_failure_becomes_structured_abstention(retriever):
    result = Agent("A_llm_only", retriever, ScriptedMock([LLMError("offline")])).answer("退貨期限")

    assert result.status == Status.ABSTAIN.value
    assert result.error == "offline"
    assert result.model == "rule_based"


def test_rule_mock_variant_a_has_no_evidence_and_abstains(retriever):
    mock = RuleMock()
    result = Agent("A_llm_only", retriever, mock).answer("退貨期限")
    assert result.status == Status.ABSTAIN.value
    assert "<evidence" not in mock.calls[0].user


def test_rule_mock_variant_c_returns_cited_response(retriever):
    result = Agent("C_shopassist", retriever, RuleMock()).answer("退貨期限是幾天")
    assert result.status == Status.ANSWERED.value
    assert result.cited
    assert result.grounding["citation_valid"] is True
    assert result.model == "rule-mock-1"
    assert result.latency_ms >= 0


def test_status_assignment_has_one_owner():
    from pathlib import Path

    source = Path("src/shopassist/agent.py").read_text(encoding="utf-8")
    assignments = [line for line in source.splitlines() if "result.status =" in line]
    assert assignments == ["        result.status = status.value"]
