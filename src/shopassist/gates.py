"""Pre-generation evidence scoring and post-generation sufficiency gates."""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import Retrieval


@dataclass(frozen=True)
class Thresholds:
    dense_hi: float = 0.60
    dense_lo: float = 0.55
    coverage_min: float = 0.40


@dataclass(frozen=True)
class GateResult:
    passed: bool
    verdict: str
    signals: dict[str, float | int | str | None] = field(default_factory=dict)


def score_gate(retrieval: Retrieval, thresholds: Thresholds) -> GateResult:
    signals: dict[str, float | int | str | None] = {
        "dense_top": retrieval.dense_top,
        "dense_margin": retrieval.dense_margin,
        "bm25_top": retrieval.bm25_top,
        "bm25_hits": retrieval.bm25_hits,
        "coverage": retrieval.coverage,
        "mode": retrieval.mode,
    }
    if not retrieval.hits:
        return GateResult(False, "FAIL:no_results", signals)
    if retrieval.dense_top is None:
        passed = retrieval.bm25_hits >= 1 and retrieval.coverage >= thresholds.coverage_min
        return GateResult(passed, "PASS:bm25" if passed else "FAIL:bm25", signals)
    if retrieval.dense_top >= thresholds.dense_hi:
        return GateResult(True, "PASS:dense_hi", signals)
    if retrieval.dense_top >= thresholds.dense_lo and retrieval.coverage >= thresholds.coverage_min:
        return GateResult(True, "PASS:dense_lo+coverage", signals)
    return GateResult(False, "FAIL:low_dense", signals)


def sufficiency_gate(can_answer: bool | None) -> bool:
    """Only a parsed explicit True is sufficient evidence."""
    return can_answer is True
