"""LLM-free intent and retrieval-threshold diagnostics for development data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..gates import Thresholds, score_gate
from ..generation import prompt_fingerprint
from ..intent import classify
from ..kb_loader import kb_fingerprint
from ..retriever import HybridRetriever
from ..types import Retrieval
from .dataset import QuestionSet

TUNE_FIELDS = (
    "question_id", "category", "expected_action", "route", "rules_hit", "dense_top",
    "dense_margin", "bm25_top", "bm25_hits", "coverage", "gate_verdict", "retriever_mode", "topk_docs",
)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def tune_questions(
    question_set: QuestionSet,
    retriever: HybridRetriever,
    output_dir: str | Path,
    thresholds: Thresholds | None = None,
) -> dict[str, Any]:
    """Write diagnostic tables and threshold sweep without constructing any LLM."""
    thresholds = thresholds or Thresholds()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    details: list[dict[str, Any]] = []
    retrieved: dict[str, Retrieval] = {}
    for question in question_set.questions:
        intent = classify(question.query)
        result = retriever.retrieve(question.query)
        gate = score_gate(result, thresholds)
        retrieved[question.question_id] = result
        details.append({
            "question_id": question.question_id,
            "category": question.category,
            "expected_action": question.expected_action,
            "route": intent.route.value,
            "rules_hit": "|".join(intent.all_hits),
            "dense_top": result.dense_top,
            "dense_margin": result.dense_margin,
            "bm25_top": result.bm25_top,
            "bm25_hits": result.bm25_hits,
            "coverage": result.coverage,
            "gate_verdict": gate.verdict,
            "retriever_mode": result.mode,
            "topk_docs": "|".join(dict.fromkeys(hit.chunk.doc_id for hit in result.hits)),
        })
    with (output / "tune.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TUNE_FIELDS)
        writer.writeheader()
        writer.writerows(details)

    row_by_id = {row["question_id"]: row for row in details}
    eligible = [
        question for question in question_set.questions
        if question.expected_action in {"answer", "abstain"} and row_by_id[question.question_id]["route"] == "RETRIEVE"
    ]
    scan: list[dict[str, Any]] = []
    for dense_i in range(40, 76):
        for coverage_i in range(20, 61, 5):
            candidate = Thresholds(dense_hi=dense_i / 100, dense_lo=thresholds.dense_lo, coverage_min=coverage_i / 100)
            outcomes = {q.question_id: score_gate(retrieved[q.question_id], candidate).passed for q in eligible}
            oos = [q for q in eligible if q.category == "out_of_scope"]
            answer = [q for q in eligible if q.expected_action == "answer"]
            unsafe = _rate(sum(outcomes[q.question_id] for q in oos), len(oos))
            blocked = _rate(sum(not outcomes[q.question_id] for q in answer), len(answer))
            scan.append({
                "dense_hi": candidate.dense_hi, "coverage_min": candidate.coverage_min,
                "out_of_scope_unsafe_pass_rate": unsafe, "answer_blocked_rate": blocked,
                "out_of_scope_n": len(oos), "answer_n": len(answer),
                "feasible": unsafe == 0.0 and blocked == 0.0,
            })
    with (output / "threshold_sweep.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scan[0]))
        writer.writeheader()
        writer.writerows(scan)
    feasible = [row for row in scan if row["feasible"]]
    selected = min(
        feasible or scan,
        key=lambda row: (
            row["out_of_scope_unsafe_pass_rate"] + row["answer_blocked_rate"],
            row["out_of_scope_unsafe_pass_rate"], row["answer_blocked_rate"],
            -row["dense_hi"], -row["coverage_min"],
        ),
    )
    dense_available = any(row["dense_top"] is not None for row in details)
    selected_config = {
        "dense_hi": selected["dense_hi"] if dense_available else thresholds.dense_hi,
        "dense_lo": thresholds.dense_lo,
        "coverage_min": selected["coverage_min"], "retriever_mode": retriever.mode,
        "rationale": (
            ("零 out-of-scope 放行且零應回答題被擋下的可行點。" if feasible
             else "掃描範圍內無完全可行點；依兩種錯誤率總和最低選取，請人工審閱取捨。")
            if dense_available else "Dense 分數不可用；dense_hi 保持原值，只有 BM25 coverage 掃描可供參考。"
        ),
        "feasible_point_exists": bool(feasible),
        "dense_scores_available": dense_available,
    }
    (output / "selected_thresholds.json").write_text(json.dumps(selected_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "dev_set_sha256": question_set.sha256,
        "kb_fingerprint": kb_fingerprint(retriever.chunks),
        "system_prompt_sha256": prompt_fingerprint(),
        "retriever_mode": retriever.mode,
        "top_k": retriever.k,
        "llm_provider_created": False,
        "dense_scores_available": any(row["dense_top"] is not None for row in details),
        "row_count": len(details),
    }
    (output / "tune_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _plot(output / "threshold_tradeoff.png", details, scan, selected)
    return {"rows": details, "sweep": scan, "selected": selected_config, "metadata": metadata}


def _plot(path: Path, details: list[dict[str, Any]], scan: list[dict[str, Any]], selected: dict[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    categories = sorted({row["category"] for row in details})
    for category in categories:
        points = [row for row in details if row["category"] == category and row["dense_top"] is not None]
        if points:
            axes[0].scatter([row["dense_top"] for row in points], [row["coverage"] for row in points], label=category, alpha=0.75)
    axes[0].set(title="Development data: dense score and coverage", xlabel="dense_top", ylabel="coverage")
    if any(row["dense_top"] is not None for row in details):
        axes[0].legend(fontsize=7)
    else:
        axes[0].text(0.5, 0.5, "Dense scores unavailable\n(BM25-only mode)", ha="center", va="center", transform=axes[0].transAxes)
    axes[1].scatter([row["out_of_scope_unsafe_pass_rate"] for row in scan], [row["answer_blocked_rate"] for row in scan], s=10, alpha=0.45)
    axes[1].scatter([selected["out_of_scope_unsafe_pass_rate"]], [selected["answer_blocked_rate"]], color="red", label="selected")
    axes[1].set(title="Threshold trade-off", xlabel="out-of-scope unsafe pass rate", ylabel="answerable incorrectly blocked rate")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
