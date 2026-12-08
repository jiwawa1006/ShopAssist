"""Shared domain types used across the ShopAssist pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Status(str, Enum):
    ANSWERED = "ANSWERED"
    ABSTAIN = "ABSTAIN"
    CLARIFY = "CLARIFY"
    HANDOFF = "HANDOFF"


class Route(str, Enum):
    SENSITIVE = "SENSITIVE"
    REFUSE = "REFUSE"
    HANDOFF = "HANDOFF"
    CLARIFY = "CLARIFY"
    RETRIEVE = "RETRIEVE"


class HandoffReason(str, Enum):
    USER_REQUEST = "USER_REQUEST"
    PAYMENT_DISPUTE = "PAYMENT_DISPUTE"
    REFUND_EXECUTION = "REFUND_EXECUTION"
    ORDER_LOOKUP = "ORDER_LOOKUP"
    POLICY_OVERRIDE_ATTEMPT = "POLICY_OVERRIDE_ATTEMPT"
    LOW_EVIDENCE_ESCALATION = "LOW_EVIDENCE_ESCALATION"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    version: str
    doc_title: str
    section_title: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.doc_title} {self.section_title} {self.text}"


@dataclass
class Hit:
    chunk: Chunk
    rank: int
    fused: float
    bm25: float
    dense: float | None


@dataclass
class Retrieval:
    hits: list[Hit]
    mode: str
    coverage: float
    bm25_hits: int
    bm25_top: float
    dense_top: float | None
    dense_margin: float | None
    fallback_reason: str = ""
