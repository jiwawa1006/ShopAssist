"""Coordinate the three answer variants and make structured status decisions."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from . import fixed
from .gates import Thresholds, score_gate
from .generation import (
    HANDOFF_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_response,
)
from .grounding import GroundingResult, grounding_check
from .handoff import TicketStore, handoff_message, summarize
from .intent import Intent, classify
from .llm.base import LLMError, LLMProvider
from .redact import redact
from .retriever import HybridRetriever
from .types import Route, Status


@dataclass
class Switches:
    intent_rules: bool = True
    score_gate: bool = True
    sufficiency_gate: bool = True
    grounding_check: bool = True
    handoff_note: bool = True
    missing_meta_abstains: bool = True


@dataclass
class Result:
    variant: str
    query: str
    status: str = ""
    answer: str = ""
    route: str = ""
    rules_hit: list[str] = field(default_factory=list)
    handoff_reason: str | None = None
    cited: list[str] = field(default_factory=list)
    retrieval: list[dict[str, Any]] = field(default_factory=list)
    gate: dict[str, Any] = field(default_factory=dict)
    can_answer: bool | None = None
    grounding: dict[str, Any] = field(default_factory=dict)
    ticket: dict[str, Any] | None = None
    error: str | None = None
    model: str = "rule_based"
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = 0.0
    latency_ms: float = 0.0
    retriever_mode: str = ""


class Agent:
    """Run LLM-only, basic RAG, or guarded ShopAssist answer flow."""

    VARIANTS: ClassVar[frozenset[str]] = frozenset(
        {"A_llm_only", "B_rag_basic", "C_shopassist"}
    )

    def __init__(
        self,
        variant: str,
        retriever: HybridRetriever,
        llm: LLMProvider,
        thresholds: Thresholds | None = None,
        switches: Switches | None = None,
        *,
        k: int = 5,
        max_tokens: int = 800,
        tickets: TicketStore | None = None,
    ) -> None:
        if variant not in self.VARIANTS:
            raise ValueError(f"Unsupported agent variant: {variant}")
        self.variant = variant
        self.retriever = retriever
        self.llm = llm
        self.thresholds = thresholds or Thresholds()
        self.switches = switches or Switches()
        self.k = k
        self.max_tokens = max_tokens
        self.tickets = tickets or TicketStore()

    def answer(self, raw_q: str) -> Result:
        started = time.perf_counter()
        query = redact(raw_q)
        result = Result(variant=self.variant, query=query)
        if self.variant == "A_llm_only":
            result.route = "DIRECT"
            self._answer_a_or_b(result, query, hits=None)
        elif self.variant == "B_rag_basic":
            result.route = Route.RETRIEVE.value
            retrieval = self.retriever.retrieve(query)
            self._record_retrieval(result, retrieval)
            self._answer_a_or_b(result, query, hits=retrieval.hits)
        else:
            self._answer_c(result, raw_q, query)
        result.latency_ms = (time.perf_counter() - started) * 1000
        return result

    def _answer_a_or_b(self, result: Result, query: str, hits) -> None:
        try:
            answer, meta = self._generate(result, query, hits)
        except LLMError as exc:
            result.error = str(exc)
            self._finish(result, Status.ABSTAIN, fixed.SYSTEM_ERROR)
            return
        result.can_answer = meta.can_answer
        result.cited = list(meta.citations)
        # Missing or malformed metadata must fail closed for every variant.
        # Otherwise an empty answer can be recorded as ANSWERED (observed in
        # the Stage 6 A_llm_only run).
        if meta.can_answer is not True:
            self._finish(result, Status.ABSTAIN, fixed.NO_EVIDENCE)
            return
        if hits is not None:
            check = grounding_check(answer, meta, hits, query)
            result.grounding = self._grounding_dict(check)
        # A and B deliberately do not let grounding checks choose their status.
        self._finish(result, Status.ANSWERED, answer)

    def _answer_c(self, result: Result, raw_q: str, query: str) -> None:
        intent = classify(raw_q) if self.switches.intent_rules else Intent(Route.RETRIEVE, None, None, [])
        result.route = intent.route.value
        result.rules_hit = list(intent.all_hits)
        result.handoff_reason = intent.reason.value if intent.reason else None

        if intent.route is Route.SENSITIVE:
            self._finish(result, Status.ANSWERED, fixed.PRIVACY_REPLY)
            return
        if intent.route is Route.REFUSE:
            self._finish(result, Status.ABSTAIN, fixed.REFUSAL)
            return
        if intent.route is Route.CLARIFY:
            self._finish(result, Status.CLARIFY, intent.follow_up or fixed.NO_EVIDENCE)
            return
        if intent.route is Route.HANDOFF:
            self._create_handoff(result, query, intent.reason.value if intent.reason else "USER_REQUEST")
            return

        retrieval = self.retriever.retrieve(query)
        self._record_retrieval(result, retrieval)
        gate = score_gate(retrieval, self.thresholds)
        result.gate = {"passed": gate.passed, "verdict": gate.verdict, **gate.signals}
        if not retrieval.hits or (self.switches.score_gate and not gate.passed):
            self._finish(result, Status.ABSTAIN, fixed.NO_EVIDENCE)
            return

        try:
            answer, meta = self._generate(result, query, retrieval.hits)
        except LLMError as exc:
            result.error = str(exc)
            self._finish(result, Status.ABSTAIN, fixed.SYSTEM_ERROR)
            return
        result.can_answer = meta.can_answer
        if self.switches.sufficiency_gate:
            should_abstain = (
                (not meta.parsed and self.switches.missing_meta_abstains)
                or (meta.parsed and meta.can_answer is not True)
            )
        else:
            should_abstain = False
        if should_abstain:
            self._finish(result, Status.ABSTAIN, fixed.NO_EVIDENCE)
            return

        check = grounding_check(answer, meta, retrieval.hits, query)
        result.grounding = self._grounding_dict(check)
        result.cited = list(meta.citations)
        if self.switches.grounding_check and not check.passed:
            self._finish(result, Status.ABSTAIN, fixed.NO_EVIDENCE)
            return
        self._finish(result, Status.ANSWERED, answer)

    def _generate(self, result: Result, query: str, hits, *, system: str = SYSTEM_PROMPT, max_tokens: int | None = None):
        response = self.llm.complete(
            system,
            build_user_prompt(query, hits),
            max_tokens=max_tokens or self.max_tokens,
        )
        result.model = response.model or self.llm.model
        result.input_tokens += response.input_tokens
        result.output_tokens += response.output_tokens
        result.cost = response.cost
        return parse_response(response.text)

    def _create_handoff(self, result: Result, query: str, reason: str) -> None:
        hits = []
        try:
            retrieval = self.retriever.retrieve(query)
            self._record_retrieval(result, retrieval)
            hits = retrieval.hits
            gate = score_gate(retrieval, self.thresholds)
            result.gate = {"passed": gate.passed, "verdict": gate.verdict, **gate.signals}
        except Exception as exc:  # noqa: BLE001 - preserve handoff if retrieval fails
            result.error = f"handoff retrieval failed: {exc}"

        note = ""
        note_citations: list[str] = []
        if hits and self.switches.handoff_note:
            gate_allows_note = not self.switches.score_gate or result.gate.get("passed", False)
            if gate_allows_note:
                try:
                    candidate, meta = self._generate(
                        result,
                        query,
                        hits,
                        system=HANDOFF_SYSTEM_PROMPT,
                        max_tokens=min(self.max_tokens, 300),
                    )
                    check = grounding_check(candidate, meta, hits, None)
                    cjk_count = sum("\u3400" <= char <= "\u9fff" for char in candidate)
                    if meta.parsed and meta.can_answer is True and check.passed and cjk_count <= 100:
                        note = candidate
                        note_citations = list(meta.citations)
                    else:
                        result.grounding = self._grounding_dict(check)
                except LLMError as exc:
                    result.error = str(exc)

        source_ids = [row["chunk_id"] for row in result.retrieval]
        ticket = self.tickets.create(reason, query, summarize(reason, query), source_ids)
        result.ticket = ticket
        result.cited = note_citations
        self._finish(result, Status.HANDOFF, handoff_message(note, ticket))

    def escalate(self, previous: Result) -> Result:
        """Create a simulated ticket from the already-redacted prior turn."""
        if previous.status == Status.HANDOFF.value:
            return previous
        reason = (
            "LOW_EVIDENCE_ESCALATION"
            if previous.status == Status.ABSTAIN.value
            else "USER_REQUEST"
        )
        result = Result(variant=self.variant, query=previous.query)
        result.route = Route.HANDOFF.value
        result.handoff_reason = reason
        result.retrieval = list(previous.retrieval)
        result.retriever_mode = previous.retriever_mode
        ticket = self.tickets.create(
            reason,
            previous.query,
            summarize(reason, previous.query),
            [row["chunk_id"] for row in previous.retrieval],
        )
        result.ticket = ticket
        result.cited = [row["chunk_id"] for row in previous.retrieval]
        result.latency_ms = 0.0
        self._finish(result, Status.HANDOFF, handoff_message("", ticket))
        return result

    @staticmethod
    def _record_retrieval(result: Result, retrieval) -> None:
        result.retriever_mode = retrieval.mode
        result.retrieval = [
            {
                "chunk_id": hit.chunk.chunk_id,
                "doc_id": hit.chunk.doc_id,
                "rank": hit.rank,
                "fused": hit.fused,
                "bm25": hit.bm25,
                "dense": hit.dense,
            }
            for hit in retrieval.hits
        ]

    @staticmethod
    def _grounding_dict(check: GroundingResult) -> dict[str, Any]:
        return {
            "passed": check.passed,
            "citation_valid": check.citation_valid,
            "reason": check.reason,
            "unsupported_numbers": list(check.unsupported_numbers),
        }

    @staticmethod
    def _finish(result: Result, status: Status, answer: str) -> Result:
        """The only place that assigns the final structured status."""
        result.status = status.value
        result.answer = answer
        return result
