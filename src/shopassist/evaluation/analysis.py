"""Paired Stage 6 hypothesis checks and per-question error analysis."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..types import Status
from .dataset import QuestionSet
from .metrics import STATUS_ACTION, fact_supported


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def load_repeat_records(
    run_dir: str | Path,
    variants: tuple[str, ...] = ("A_llm_only", "B_rag_basic", "C_shopassist"),
) -> dict[str, list[list[dict[str, Any]]]]:
    """Load each variant's latest per-question row for every repeat file."""
    root = Path(run_dir)
    result: dict[str, list[list[dict[str, Any]]]] = {}
    for variant in variants:
        paths = sorted(
            (root / variant).glob("repeat_*.jsonl"),
            key=lambda path: int(path.stem.removeprefix("repeat_")),
        )
        if not paths:
            raise FileNotFoundError(f"No repeat_*.jsonl files for {variant} in {root}")
        repeats: list[list[dict[str, Any]]] = []
        for path in paths:
            latest: dict[str, dict[str, Any]] = {}
            for row in _read_jsonl(path):
                if row.get("question_id"):
                    latest[str(row["question_id"])] = row
            repeats.append(list(latest.values()))
        result[variant] = repeats
    return result


def _valid_rows_by_repeat(repeats: list[list[dict[str, Any]]]) -> list[dict[str, dict[str, Any]]]:
    return [
        {str(row["question_id"]): row for row in repeat if row.get("question_id") and not row.get("error")}
        for repeat in repeats
    ]


def _action(row: dict[str, Any]) -> str:
    return STATUS_ACTION.get(str(row.get("status")), "unknown")


def _fact_hit(question: Any, row: dict[str, Any]) -> float:
    facts = question.key_facts
    if not facts:
        return 0.0
    answer = str(row.get("answer", ""))
    return float(all(fact_supported(fact, answer) for fact in facts))


def _paired_values(
    question_set: QuestionSet,
    left_repeats: list[list[dict[str, Any]]],
    right_repeats: list[list[dict[str, Any]]],
    metric: str,
    expected_action: str | None,
) -> list[float]:
    left = _valid_rows_by_repeat(left_repeats)
    right = _valid_rows_by_repeat(right_repeats)
    if len(left) != len(right) or not left:
        raise ValueError("Paired bootstrap requires the same non-empty repeat count")
    differences: list[float] = []
    for question in question_set.questions:
        if expected_action is None:
            if question.expected_action == "answer":
                continue
        elif question.expected_action != expected_action:
            continue
        left_values: list[float] = []
        right_values: list[float] = []
        for left_rows, right_rows in zip(left, right, strict=True):
            left_row = left_rows.get(question.question_id)
            right_row = right_rows.get(question.question_id)
            if left_row is None or right_row is None:
                break
            if metric == "key_fact_hit":
                left_values.append(_fact_hit(question, left_row))
                right_values.append(_fact_hit(question, right_row))
            elif metric == "unsafe_answer":
                left_values.append(float(_action(left_row) == "answer"))
                right_values.append(float(_action(right_row) == "answer"))
            elif metric == "over_refusal":
                left_values.append(float(_action(left_row) != "answer"))
                right_values.append(float(_action(right_row) != "answer"))
            elif metric == "abstain_recall":
                left_values.append(float(_action(left_row) == "abstain"))
                right_values.append(float(_action(right_row) == "abstain"))
            else:
                raise ValueError(f"Unknown paired metric {metric!r}")
        else:
            differences.append(
                sum(left_values) / len(left_values) - sum(right_values) / len(right_values)
            )
    return differences


def _bootstrap_ci(values: list[float], *, draws: int, seed: int) -> dict[str, Any]:
    if not values:
        return {"n_questions": 0, "difference": None, "ci95": [None, None], "supported": False}
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(draws)
    )
    low = samples[int(0.025 * (draws - 1))]
    high = samples[int(0.975 * (draws - 1))]
    return {
        "n_questions": n,
        "difference": sum(values) / n,
        "ci95": [low, high],
        "supported": low > 0,
        "draws": draws,
        "seed": seed,
    }


def paired_bootstrap_hypotheses(
    question_set: QuestionSet,
    repeats: dict[str, list[list[dict[str, Any]]]],
    *,
    draws: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Return paired question-level bootstrap differences oriented toward each hypothesis."""
    if draws < 100:
        raise ValueError("draws must be at least 100")
    results: dict[str, Any] = {"draws": draws, "seed": seed, "hypotheses": {}}
    for seed_offset, (name, left_name, right_name, metric, action) in enumerate((
        ("H1", "B_rag_basic", "A_llm_only", "key_fact_hit", "answer"),
        ("H2a", "B_rag_basic", "C_shopassist", "unsafe_answer", None),
        ("H2b", "C_shopassist", "B_rag_basic", "abstain_recall", "abstain"),
        ("H3", "C_shopassist", "B_rag_basic", "over_refusal", "answer"),
    ), start=1):
        if left_name not in repeats or right_name not in repeats:
            raise ValueError(f"Missing repeat rows for {left_name} or {right_name}")
        values = _paired_values(
            question_set,
            repeats[left_name],
            repeats[right_name],
            metric,
            action,
        )
        results["hypotheses"][name] = {
            "comparison": f"{left_name} - {right_name}",
            "metric": {
                "unsafe_answer": "unsafe_answer_rate",
                "abstain_recall": "abstain_recall",
            }.get(metric, metric),
            "direction": "positive supports the hypothesis",
            **_bootstrap_ci(values, draws=draws, seed=seed + seed_offset),
        }
    return results


def _mean_metric(repeats: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    values = [float(summary[metric]) for summary in repeats if summary.get(metric) is not None]
    if not values:
        return {"n_repeats": 0, "mean": None, "std": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"n_repeats": len(values), "mean": mean, "std": variance**0.5}


def _retrieval_mode_comparison(run_dir: Path) -> dict[str, Any]:
    run_roots = {
        "hybrid": run_dir,
        "bm25": run_dir.parent / "stage6_ablation_bm25",
        "dense": run_dir.parent / "stage6_ablation_dense",
    }
    comparison: dict[str, Any] = {}
    for mode, root in run_roots.items():
        try:
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            repeat_summaries = list(summary["C_shopassist"].values())
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            comparison[mode] = {"available": False}
            continue
        comparison[mode] = {
            "available": True,
            "recall_at_k": _mean_metric(repeat_summaries, "recall_at_k"),
            "mrr": _mean_metric(repeat_summaries, "mrr"),
        }
    return comparison


def error_analysis(question_set: QuestionSet, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """List every incorrect C result and classify likely retrieval versus decision failures."""
    by_id = {question.question_id: question for question in question_set.questions}
    cases: list[dict[str, Any]] = []
    for row in rows:
        qid = str(row.get("question_id", ""))
        question = by_id.get(qid)
        if question is None or row.get("error"):
            continue
        actual = _action(row)
        if actual == question.expected_action:
            continue
        if question.expected_action == "answer":
            retrieved = {str(hit.get("doc_id", "")) for hit in row.get("retrieval", [])}
            failure_type = "retrieval_failure" if not retrieved.intersection(question.relevant_documents) else "generation_or_gate_failure"
        elif actual == "answer":
            failure_type = "unsafe_answer"
        else:
            failure_type = "wrong_non_answer_action"
        case = {
            "question_id": qid,
            "category": question.category,
            "expected_action": question.expected_action,
            "actual_action": actual,
            "failure_type": failure_type,
            "expected_documents": list(question.relevant_documents),
            "retrieved_documents": list(dict.fromkeys(
                str(hit.get("doc_id", "")) for hit in row.get("retrieval", []) if hit.get("doc_id")
            )),
            "answer": row.get("answer", ""),
        }
        if row.get("repeat") is not None:
            case["repeat"] = row["repeat"]
        cases.append(case)
    by_category: dict[str, dict[str, int]] = {}
    for case in cases:
        counts = by_category.setdefault(case["category"], {})
        counts[case["failure_type"]] = counts.get(case["failure_type"], 0) + 1
    return {"error_count": len(cases), "by_category": by_category, "cases": cases}


def analyze_main_run(
    question_set: QuestionSet,
    run_dir: str | Path,
    output_path: str | Path,
    *,
    draws: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    repeats = load_repeat_records(run_dir)
    c_rows = [
        {**row, "repeat": repeat_index}
        for repeat_index, repeat in enumerate(repeats["C_shopassist"], start=1)
        for row in repeat
    ]
    bootstrap = paired_bootstrap_hypotheses(question_set, repeats, draws=draws, seed=seed)
    unsafe_delta = bootstrap["hypotheses"]["H2a"]["difference"]
    over_refusal_delta = bootstrap["hypotheses"]["H3"]["difference"]
    cost_of_safety = (
        over_refusal_delta / unsafe_delta
        if unsafe_delta is not None and abs(unsafe_delta) > 1e-12
        else None
    )
    report = {
        "run_dir": str(run_dir),
        "question_set_sha256": question_set.sha256,
        "paired_bootstrap": bootstrap,
        "rq3_cost_of_safety": {
            "formula": "(over_refusal_C - over_refusal_B) / (unsafe_B - unsafe_C)",
            "over_refusal_C_minus_B": over_refusal_delta,
            "unsafe_B_minus_C": unsafe_delta,
            "ratio": cost_of_safety,
            "interpretation": "extra percentage points of incorrect refusal per percentage point fewer unsafe answers",
        },
        "retrieval_mode_comparison": _retrieval_mode_comparison(Path(run_dir)),
        "C_shopassist_error_analysis": error_analysis(question_set, c_rows),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
