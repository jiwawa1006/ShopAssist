"""Deterministic providers for offline tests and demonstrations."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .base import LLMError, LLMResponse


@dataclass(frozen=True)
class MockCall:
    system: str
    user: str
    max_tokens: int


class ScriptedMock:
    """Return pre-scripted responses and retain prompts for assertions."""

    def __init__(self, responses: Iterable[str | LLMResponse | Exception], model: str = "scripted-mock") -> None:
        self.responses = iter(responses)
        self.name = "mock"
        self.model = model
        self.family = "mock"
        self.calls: list[MockCall] = []

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse:
        self.calls.append(MockCall(system, user, max_tokens))
        try:
            response = next(self.responses)
        except StopIteration as exc:
            raise LLMError("ScriptedMock has no response left") from exc
        if isinstance(response, Exception):
            raise response
        if isinstance(response, LLMResponse):
            return response
        return LLMResponse(str(response), model=self.model)


class RuleMock:
    """Produce a stable evidence-grounded-shaped response for flow tests."""

    CHUNK_RE = re.compile(r'<chunk\s+id="([a-z0-9_]+#s\d{2})"[^>]*>(.*?)</chunk>', re.DOTALL)
    QUESTION_RE = re.compile(r"<question[^>]*>(.*?)</question>", re.DOTALL)
    CARD_POSTING_QUESTION = re.compile(
        r"(?:(?:信用卡.{0,12}(?:帳單|入帳)|(?:帳單|入帳).{0,12}信用卡).{0,12}(?:幾天|多久|何時|什麼時候|時間)"
        r"|(?:退款|退費).{0,12}(?:幾天|多久).{0,12}信用卡.{0,8}帳單)"
    )
    CARD_POSTING_EVIDENCE = re.compile(
        r"(?:信用卡|銀行|發卡機構).{0,18}(?:\d+|[一二三四五六七八九十兩]+)\s*(?:個工作日|工作日|工作天|天|日)"
        r"|(?:\d+|[一二三四五六七八九十兩]+)\s*(?:個工作日|工作日|工作天|天|日).{0,18}(?:信用卡|銀行|發卡機構)"
    )

    def __init__(self, model: str = "rule-mock-1", family: str = "mock") -> None:
        self.name = "mock"
        self.model = model
        self.family = family
        self.calls: list[MockCall] = []

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse:
        self.calls.append(MockCall(system, user, max_tokens))
        chunks = self.CHUNK_RE.findall(user)
        question_match = self.QUESTION_RE.search(user)
        question = html.unescape(question_match.group(1)) if question_match else ""
        if not chunks:
            text = "目前提供的資料不足以回答這個問題。\n<<ANSWER_META>>{\"can_answer\": false, \"citations\": [], \"missing_info\": \"相關政策資料\"}"
        elif self.CARD_POSTING_QUESTION.search(question) and not any(
            self.CARD_POSTING_EVIDENCE.search(html.unescape(body)) for _, body in chunks
        ):
            text = "知識庫沒有提供信用卡帳單入帳天數。\n<<ANSWER_META>>{\"can_answer\": false, \"citations\": [], \"missing_info\": \"信用卡帳單入帳時間\"}"
        else:
            from ..tokenizer import tokenize

            terms = set(tokenize(question))
            chunk_id, body = max(
                chunks,
                key=lambda chunk: sum(term in html.unescape(chunk[1]).lower() for term in terms),
            )
            plain = html.unescape(re.sub(r"<[^>]+>", "", body)).strip()
            sentences = [part.strip() for part in re.split(r"(?<=[。！？.!?])\s*", plain) if part.strip()]
            sentence = max(
                sentences or [""],
                key=lambda part: sum(term in part.lower() for term in terms),
            )
            if not sentence:
                sentence = "找到相關政策資料。"
            text = f"{sentence} [{chunk_id}]\n<<ANSWER_META>>{json.dumps({'can_answer': True, 'citations': [chunk_id], 'missing_info': ''}, ensure_ascii=False)}"
        return LLMResponse(text, model=self.model)
