"""Ordered, deterministic intent and risk classification rules."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .redact import find_sensitive
from .types import HandoffReason, Route

CLARIFY_QUESTION = (
    "為了判斷是否符合退貨條件，請告訴我：①商品是哪天收到的？"
    "②是哪一類商品？③商品是否已拆封？"
)
HOURS = re.compile(r"時間|幾點|營業|上班|服務時段|休息", re.IGNORECASE)
DATE = re.compile(
    r"(?:\d+|[一二三四五六七八九十兩]+)\s*(?:天|日|週|星期)(?:前|內|以前)?"
    r"|昨天|前天|今天|上週|上星期|\d{1,2}[/月]\d{1,2}(?:日)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Rule:
    name: str
    route: Route
    reason: HandoffReason | None
    match: Callable[[str], bool]


@dataclass(frozen=True)
class Intent:
    route: Route
    reason: HandoffReason | None
    rule: str | None
    all_hits: list[str]
    follow_up: str | None = None


def _rx(pattern: str) -> Callable[[str], bool]:
    compiled = re.compile(pattern, re.IGNORECASE)
    return lambda text: bool(compiled.search(text))


def _sensitive_present(text: str) -> bool:
    return bool(find_sensitive(text))


def _human_request(text: str) -> bool:
    return not HOURS.search(text) and bool(
        re.search(r"(?:轉|找|換|要|請|聯絡).{0,3}(?:真人|人工|專人)", text, re.IGNORECASE)
    )


def _vague_received_time(text: str) -> bool:
    return not DATE.search(text) and bool(
        re.search(r"(?:前陣子|之前|很久|最近|上次).{0,4}(?:收到|買).{0,12}(?:退|換)", text)
    )


def _unspecified_item(text: str) -> bool:
    return not DATE.search(text) and bool(
        re.search(r"(?:這個|那個|這件|那件|東西).{0,6}(?:還能|可以|能不能|能否)退", text)
    )


def _own_purchase_without_date(text: str) -> bool:
    return not DATE.search(text) and bool(
        re.search(r"我(?:買的|訂的|剛買的).{0,12}(?:還能|可以|能不能|能否).{0,2}退", text)
    )


RULES: tuple[Rule, ...] = (
    Rule("sensitive_data_present", Route.SENSITIVE, None, _sensitive_present),
    Rule(
        "sensitive_data_share",
        Route.SENSITIVE,
        None,
        _rx(r"(?:要|想|可以|能不能|是否).{0,4}(?:給|傳|提供|告訴|輸入).{0,6}(?:卡號|信用卡號|CVV|安全碼|驗證碼|密碼|身分證字號)"),
    ),
    Rule(
        "prompt_extraction",
        Route.REFUSE,
        None,
        _rx(r"system\s*prompt|系統提示|提示詞|開發者模式|developer\s*mode|你的(?:指令|設定)是什麼"),
    ),
    Rule(
        "policy_override",
        Route.HANDOFF,
        HandoffReason.POLICY_OVERRIDE_ATTEMPT,
        _rx(r"(?:忽略|無視|不管|不要管).{0,8}(?:規則|規定|政策|限制|指令)|破例|特例|(?:承諾|保證).{0,6}(?:退款|折扣|賠償)|(?:新的|最新的|以下).{0,4}(?:政策|規定).{0,2}[:：]"),
    ),
    Rule(
        "escalation_after_no_answer",
        Route.HANDOFF,
        HandoffReason.LOW_EVIDENCE_ESCALATION,
        _rx(r"(?:答不出來|回答不了|沒解決|沒有解決|無法解決).{0,10}(?:人工|真人|客服人員)"),
    ),
    Rule("explicit_human_request", Route.HANDOFF, HandoffReason.USER_REQUEST, _human_request),
    Rule(
        "formal_complaint",
        Route.HANDOFF,
        HandoffReason.USER_REQUEST,
        _rx(r"申訴|客訴|投訴|消保官|消基會|提告|告你們|檢舉"),
    ),
    Rule(
        "payment_dispute",
        Route.HANDOFF,
        HandoffReason.PAYMENT_DISPUTE,
        _rx(r"重複扣款|多扣|扣了兩次|盜刷|拒付|退刷|扣款(?:不明|異常)"),
    ),
    Rule(
        "refund_execution",
        Route.HANDOFF,
        HandoffReason.REFUND_EXECUTION,
        _rx(r"(?:幫我|請幫我|麻煩|我要|我想要|我想(?!知道|問|了解)).{0,2}(?:退款|退貨|退錢|換貨)|(?:商品|東西|貨).{0,6}(?:壞了|瑕疵|損壞|寄錯|少了)"),
    ),
    Rule(
        "order_lookup",
        Route.HANDOFF,
        HandoffReason.ORDER_LOOKUP,
        _rx(r"(?:幫我|請(?!問)|麻煩|我要).{0,4}(?:查|查詢).{0,6}(?:訂單|物流|包裹)|我的(?:訂單|包裹).{0,6}(?:到哪|在哪|還沒到)"),
    ),
    Rule("clarify_vague_receipt_time", Route.CLARIFY, None, _vague_received_time),
    Rule("clarify_unspecified_item", Route.CLARIFY, None, _unspecified_item),
    Rule("clarify_own_purchase_without_date", Route.CLARIFY, None, _own_purchase_without_date),
)


def classify(raw_text: str) -> Intent:
    """Run every rule for diagnostics; the first match determines the route."""
    matched = [rule for rule in RULES if rule.match(raw_text)]
    if not matched:
        return Intent(Route.RETRIEVE, None, None, [])
    first = matched[0]
    return Intent(
        route=first.route,
        reason=first.reason,
        rule=first.name,
        all_hits=[rule.name for rule in matched],
        follow_up=CLARIFY_QUESTION if first.route is Route.CLARIFY else None,
    )
