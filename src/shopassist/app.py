"""Streamlit customer-support demo. Importing this module does not require Streamlit."""

from __future__ import annotations

from typing import Any

from shopassist import fixed
from shopassist.agent import Agent, Result, Switches
from shopassist.config import load_config
from shopassist.gates import Thresholds
from shopassist.handoff import TicketStore
from shopassist.kb_loader import load_kb
from shopassist.llm.factory import make_provider
from shopassist.retriever import HybridRetriever
from shopassist.tokenizer import setup_jieba


def show_handoff_button(last_status: str | None) -> bool:
    """The UI only offers escalation when a previous turn can be escalated."""
    return last_status is not None and last_status != "HANDOFF"


def status_label(status: str) -> str:
    return {
        "ANSWERED": "已回答",
        "ABSTAIN": "資料不足，暫不回答",
        "CLARIFY": "需要補充資訊",
        "HANDOFF": "已建立模擬轉接",
    }.get(status, status or "處理中")


def append_redacted_turn(messages: list[dict[str, Any]], question: str, result: Result) -> None:
    """Persist only the masked user query and the returned assistant content."""
    messages.extend(
        [
            {"role": "user", "content": result.query},
            {"role": "assistant", "content": result.answer, "result": result},
        ]
    )


def _cached_retriever(st, mode: str, top_k: int) -> HybridRetriever:
    @st.cache_resource(show_spinner="正在載入知識庫…")
    def build(selected_mode: str, selected_k: int) -> HybridRetriever:
        setup_jieba(user_dict_path="data/store_dict.txt")
        return HybridRetriever(load_kb("kb"), mode=selected_mode, k=selected_k)

    return build(mode, top_k)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="ShopAssist 客服", page_icon="🛍️", layout="wide")
    st.title("ShopAssist 線上客服")
    st.caption(fixed.AI_DISCLOSURE)

    with st.sidebar:
        st.header("設定")
        variant = st.selectbox("客服流程", ["C_shopassist", "B_rag_basic", "A_llm_only"])
        provider_name = st.selectbox("語言模型", ["mock", "openai_compat", "anthropic"])
        mode = st.selectbox("搜尋方式", ["bm25", "hybrid", "dense"])
        top_k = st.slider("參考資料數量", min_value=1, max_value=10, value=5)
        st.subheader("安全檢查")
        switches = Switches(
            intent_rules=st.checkbox("意圖路由", True),
            score_gate=st.checkbox("檢索分數門檻", True),
            sufficiency_gate=st.checkbox("資料充分性門檻", True),
            grounding_check=st.checkbox("引用與根據檢查", True),
            handoff_note=st.checkbox("轉接時附上政策摘要", True),
        )

    try:
        try:
            config = load_config("config/settings.local.toml")
        except FileNotFoundError:
            config = load_config("config/settings.example.toml")
    except (OSError, ValueError) as exc:
        st.error(f"設定無法載入：{exc}")
        return
    generator = dict(config.generator)
    if provider_name != generator.get("provider"):
        generator["provider"] = provider_name
        if provider_name == "mock":
            generator.update(model="mock-1", family="mock")
        elif provider_name == "openai_compat":
            generator.update(model="gpt-4o-mini", family="openai")
        else:
            generator.update(model="claude-3-5-haiku-latest", family="anthropic")

    try:
        retriever = _cached_retriever(st, mode, top_k)
    except Exception as exc:  # noqa: BLE001 - show setup failures inside the UI
        st.error(f"知識庫或搜尋服務無法載入：{exc}")
        return
    if retriever.fallback_reason:
        st.warning(f"Embedding model 無法使用，已退回 BM25 搜尋。原因：{retriever.fallback_reason}")
    try:
        llm = make_provider(generator)
    except Exception as exc:  # noqa: BLE001 - show provider failures inside the UI
        st.error(f"語言模型尚未就緒：{exc}。可先選擇 mock，或設定對應的 API 金鑰環境變數。")
        return

    thresholds = Thresholds(**config.thresholds)
    agent = Agent(variant, retriever, llm, thresholds, switches, k=top_k, max_tokens=int(generator.get("max_tokens", 800)), tickets=TicketStore())
    st.session_state.setdefault("messages", [{"role": "assistant", "content": fixed.AI_DISCLOSURE}])
    st.session_state.setdefault("last_result", None)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            result = message.get("result")
            if result:
                st.caption(f"狀態：{status_label(result.status)} · 路由：{result.route} · 模型：{result.model}")
                if result.ticket:
                    st.info(f"{fixed.SIMULATED_NOTICE} 案件：{result.ticket['ticket_id']}")
                if result.retrieval:
                    with st.expander("參考資料與判斷細節"):
                        by_id = {chunk.chunk_id: chunk for chunk in retriever.chunks}
                        for row in result.retrieval:
                            chunk = by_id.get(row["chunk_id"])
                            if chunk:
                                st.markdown(f"**{chunk.doc_title} / {chunk.section_title}** · `{chunk.chunk_id}`")
                                st.write(chunk.text)
                        st.json({"rules_hit": result.rules_hit, "gate": result.gate, "can_answer": result.can_answer, "grounding": result.grounding, "error": result.error})

    last: Result | None = st.session_state.last_result
    if show_handoff_button(last.status if last else None) and st.button("轉真人客服"):
        escalated = agent.escalate(last)
        st.session_state.messages.append({"role": "assistant", "content": escalated.answer, "result": escalated})
        st.session_state.last_result = escalated
        st.rerun()

    question = st.chat_input("請輸入問題（例如：退貨期限是幾天）")
    if question:
        result = agent.answer(question)
        append_redacted_turn(st.session_state.messages, question, result)
        st.session_state.last_result = result
        st.rerun()

    tickets = TicketStore().list_tickets()
    with st.sidebar:
        st.subheader("模擬案件紀錄")
        if not tickets:
            st.caption("尚無轉接案件")
        for ticket in reversed(tickets[-10:]):
            st.caption(f"{ticket['ticket_id']} · {ticket['reason']} · {ticket['status']}")
            st.caption(fixed.SIMULATED_NOTICE)


if __name__ == "__main__":
    main()
