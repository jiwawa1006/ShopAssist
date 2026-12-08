import json

from shopassist.agent import Agent, Result, Switches
from shopassist.handoff import TicketStore
from shopassist.kb_loader import load_kb
from shopassist.llm.base import LLMError
from shopassist.llm.mock import RuleMock, ScriptedMock
from shopassist.retriever import HybridRetriever
from shopassist.types import Status


def test_ticket_store_appends_redacted_local_records(tmp_path):
    path = tmp_path / "tickets.jsonl"
    store = TicketStore(path)
    first = store.create("USER_REQUEST", "請聯絡 alan@example.com", "詢問聯絡方式", ["support_service#s01"])
    second = store.create("ORDER_LOOKUP", "幫我查訂單", "需要訂單查詢", [])

    assert first["ticket_id"].startswith("SIM-")
    assert second["ticket_id"].endswith("0002")
    assert "alan@example.com" not in first["question"]
    assert "alan@example.com" not in first["summary"]
    assert first["status"] == "SIMULATED_PENDING"
    assert [row["ticket_id"] for row in store.list_tickets()] == [first["ticket_id"], second["ticket_id"]]
    assert all(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())


def test_handoff_still_creates_ticket_when_note_provider_fails(tmp_path):
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)
    llm = ScriptedMock([LLMError("offline")])
    result = Agent(
        "C_shopassist", retriever, llm, switches=Switches(score_gate=False),
        tickets=TicketStore(tmp_path / "tickets.jsonl"),
    ).answer("幫我查訂單")

    assert result.status == Status.HANDOFF.value
    assert result.ticket["reason"] == "ORDER_LOOKUP"
    assert "模擬轉接，未通知任何真人客服。" in result.answer
    assert result.error == "offline"
    assert len(TicketStore(tmp_path / "tickets.jsonl").list_tickets()) == 1


def test_handoff_note_is_grounded_and_bounded(tmp_path):
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)
    result = Agent(
        "C_shopassist", retriever, RuleMock(), switches=Switches(score_gate=False),
        tickets=TicketStore(tmp_path / "tickets.jsonl"),
    ).answer("我要真人客服，退貨期限是幾天")

    assert result.status == Status.HANDOFF.value
    assert result.ticket
    assert result.cited
    assert sum("\u3400" <= char <= "\u9fff" for char in result.answer.split("模擬案件編號")[0]) <= 100
    assert "模擬轉接，未通知任何真人客服。" in result.answer


def test_escalation_reuses_redacted_query_and_retrieval(tmp_path):
    retriever = HybridRetriever(load_kb("kb"), mode="bm25", k=5)
    tickets = TicketStore(tmp_path / "tickets.jsonl")
    agent = Agent("C_shopassist", retriever, RuleMock(), tickets=tickets)
    previous = Result(
        variant="C_shopassist",
        query="我的信箱是 [EMAIL]，不知道政策",
        status=Status.ABSTAIN.value,
        retrieval=[{"chunk_id": "returns_policy#s01"}],
    )

    result = agent.escalate(previous)

    assert result.ticket["reason"] == "LOW_EVIDENCE_ESCALATION"
    assert result.query == previous.query
    assert result.ticket["source_ids"] == ["returns_policy#s01"]
    assert result.status == Status.HANDOFF.value

