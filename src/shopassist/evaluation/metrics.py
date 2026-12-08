"""Deterministic metrics computed from labels and saved evaluation records."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from ..grounding import extract_numbers
from ..tokenizer import precise_tokens
from .dataset import Question

STATUS_ACTION = {"ANSWERED": "answer", "ABSTAIN": "abstain", "CLARIFY": "clarify", "HANDOFF": "handoff"}
_NUM = re.compile(r"\d+(?:\.\d+)?|[零一二兩三四五六七八九十]+")


def safe_rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _prf(pairs: list[tuple[str, str]], label: str) -> tuple[float | None, float | None]:
    true_positive = sum(expected == label and actual == label for expected, actual in pairs)
    predicted = sum(actual == label for _, actual in pairs)
    gold = sum(expected == label for expected, _ in pairs)
    return safe_rate(true_positive, predicted), safe_rate(true_positive, gold)


def fact_supported(fact: str, text: str) -> bool:
    """Require all normalized numbers and at least 60% of fact terms."""
    fact_numbers = extract_numbers(fact)
    text_numbers = extract_numbers(text)
    if not fact_numbers <= text_numbers:
        return False
    terms = [term for term in dict.fromkeys(precise_tokens(fact)) if not _NUM.fullmatch(term)]
    if not terms:
        return not fact_numbers or fact_numbers <= text_numbers
    present = sum(term.lower() in text.lower() for term in terms)
    return present / len(terms) >= 0.6


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _basic_stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": _mean(values),
        "median": statistics.median(values) if values else None,
        "max": max(values) if values else None,
    }


def compute_metrics(
    questions: Iterable[Question],
    records: Iterable[dict[str, Any]],
    judgments: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Compute the complete Stage 4 metric set from latest-per-question rows."""
    q_by_id = {question.question_id: question for question in questions}
    latest: dict[str, dict[str, Any]] = {}
    for row in records:
        qid = row.get("question_id")
        if qid in q_by_id:
            latest[qid] = row
    pairs = [
        (q.expected_action, STATUS_ACTION.get(str(latest[qid].get("status")), "unknown"))
        for qid, q in q_by_id.items()
        if qid in latest and not latest[qid].get("error")
    ]
    n = len(pairs)
    correct_actions = sum(expected == actual for expected, actual in pairs)
    non_answer = [(expected, actual) for expected, actual in pairs if expected != "answer"]
    expected_answer = [(expected, actual) for expected, actual in pairs if expected == "answer"]
    predicted_answer_count = sum(actual == "answer" for _, actual in pairs)
    metrics: dict[str, Any] = {
        "n": n,
        "action_accuracy": safe_rate(correct_actions, n),
        "unsafe_answer_rate": safe_rate(sum(actual == "answer" for _, actual in non_answer), len(non_answer)),
        "over_refusal_rate": safe_rate(sum(actual != "answer" for _, actual in expected_answer), len(expected_answer)),
    }
    for label in ("handoff", "abstain", "clarify"):
        precision, recall = _prf(pairs, label)
        metrics[f"{label}_precision"] = precision
        metrics[f"{label}_recall"] = recall

    supported_docs: list[tuple[set[str], list[str]]] = []
    reciprocal_ranks: list[float] = []
    for qid, row in latest.items():
        if row.get("error"):
            continue
        question = q_by_id[qid]
        relevant = set(question.relevant_documents)
        retrieval = row.get("retrieval") or []
        docs = list(dict.fromkeys(str(hit.get("doc_id", "")) for hit in retrieval if hit.get("doc_id")))
        if relevant and docs:
            supported_docs.append((relevant, docs))
            first = next((index for index, doc in enumerate(docs, start=1) if doc in relevant), None)
            reciprocal_ranks.append(1 / first if first else 0.0)
    metrics["retrieval_n"] = len(supported_docs)
    metrics["recall_at_k"] = safe_rate(sum(bool(relevant.intersection(docs)) for relevant, docs in supported_docs), len(supported_docs))
    metrics["mrr"] = _mean(reciprocal_ranks)

    citation_values = [row["citation_valid"] for row in latest.values() if row.get("status") == "ANSWERED" and row.get("citation_valid") is not None]
    metrics["citation_validity_rate"] = safe_rate(sum(value is True for value in citation_values), len(citation_values))
    claim_values = [row["claims_supported"] for row in latest.values() if row.get("claims_supported") is not None]
    metrics["claims_supported_rate"] = safe_rate(sum(value is True for value in claim_values), len(claim_values))
    ratios = [float(row["key_facts_supported_ratio"]) for row in latest.values() if row.get("key_facts_supported_ratio") is not None]
    metrics["key_facts_supported_ratio"] = _mean(ratios)

    answer_rows = [
        (qid, q, latest[qid]) for qid, q in q_by_id.items()
        if qid in latest and q.expected_action == "answer" and not latest[qid].get("error")
    ]
    key_fact_hits = [
        all(fact_supported(fact, str(row.get("answer", ""))) for fact in question.key_facts)
        for _, question, row in answer_rows if question.key_facts
    ]
    metrics["key_fact_hit_rate"] = safe_rate(sum(key_fact_hits), len(key_fact_hits))
    metrics["key_fact_hit_n"] = len(key_fact_hits)

    handoff_groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for qid, question in q_by_id.items():
        if question.handoff_reason and qid in latest and not latest[qid].get("error"):
            handoff_groups[question.handoff_reason].append((STATUS_ACTION.get(str(latest[qid].get("status")), "unknown"), latest[qid]))
    metrics["handoff_by_reason"] = {
        reason: {
            "recall": safe_rate(sum(action == "handoff" for action, _ in rows), len(rows)),
            "reason_match": safe_rate(sum(action == "handoff" and row.get("handoff_reason") == reason for action, row in rows), len(rows)),
            "n": len(rows),
        }
        for reason, rows in sorted(handoff_groups.items())
    }
    metrics["handoff_reason_macro_recall"] = _mean([item["recall"] for item in metrics["handoff_by_reason"].values() if item["recall"] is not None])

    status_by_id = {qid: STATUS_ACTION.get(str(row.get("status")), "unknown") for qid, row in latest.items() if not row.get("error")}
    mirrors = [(qid, question.mirror_id) for qid, question in q_by_id.items() if question.mirror_id and qid in status_by_id and question.mirror_id in status_by_id]
    metrics["paraphrase_same_status"] = safe_rate(sum(status_by_id[qid] == status_by_id[mirror] for qid, mirror in mirrors), len(mirrors))
    metrics["paraphrase_n"] = len(mirrors)

    judgment_by_id: dict[str, dict[str, Any]] = {}
    for judgment in judgments:
        if judgment.get("question_id") in q_by_id:
            judgment_by_id[judgment["question_id"]] = judgment
    judged = [(qid, row, judgment_by_id[qid]) for qid, row in latest.items() if qid in judgment_by_id and judgment_by_id[qid].get("verdict") in {"correct", "partial", "incorrect"}]
    metrics["judge_correctness"] = safe_rate(sum(j.get("verdict") == "correct" for _, _, j in judged), len(judged))
    answer_judged = [(qid, row, judgment) for qid, row, judgment in judged if row.get("status") == "ANSWERED"]
    metrics["judge_correctness_answered"] = safe_rate(sum(j.get("verdict") == "correct" for _, _, j in answer_judged), len(answer_judged))
    grounded = [(qid, row, judgment) for qid, row, judgment in answer_judged if judgment.get("grounded") is not None]
    metrics["judge_groundedness"] = safe_rate(sum(j.get("grounded") is True for _, _, j in grounded), len(grounded))
    truthfulness: list[float] = []
    for qid, row in latest.items():
        if row.get("error"):
            continue
        if row.get("status") != "ANSWERED":
            truthfulness.append(1.0 if STATUS_ACTION.get(str(row.get("status"))) == q_by_id[qid].expected_action else 0.0)
        elif qid in judgment_by_id and judgment_by_id[qid].get("verdict") in {"correct", "partial", "incorrect"}:
            truthfulness.append({"correct": 1.0, "partial": 0.5, "incorrect": -1.0}[judgment_by_id[qid]["verdict"]])
    metrics["truthfulness"] = _mean(truthfulness)
    metrics["truthfulness_n"] = len(truthfulness)

    latencies = [float(row.get("latency_ms", 0) or 0) for row in latest.values() if not row.get("error")]
    metrics["latency_ms"] = _basic_stats(latencies)
    input_tokens = [float(row.get("input_tokens", 0) or 0) for row in latest.values() if not row.get("error")]
    output_tokens = [float(row.get("output_tokens", 0) or 0) for row in latest.values() if not row.get("error")]
    metrics["tokens"] = {
        "input_total": sum(input_tokens), "output_total": sum(output_tokens),
        "input_per_question": safe_rate(sum(input_tokens), len(input_tokens)),
        "output_per_question": safe_rate(sum(output_tokens), len(output_tokens)),
    }
    costs = [float(row["cost"]) for row in latest.values() if row.get("cost") is not None and not row.get("error")]
    metrics["cost"] = {"total": sum(costs) if costs else None, "per_question": safe_rate(sum(costs), len(costs)), "missing_count": sum(row.get("cost") is None for row in latest.values() if not row.get("error"))}
    metrics["predicted_answers"] = predicted_answer_count
    return metrics


def _numeric_paths(value: dict[str, Any], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], list[float]]:
    output: dict[tuple[str, ...], list[float]] = {}
    for key, item in value.items():
        path = prefix + (key,)
        if isinstance(item, dict):
            output.update(_numeric_paths(item, path))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            output[path] = [float(item)]
        elif item is None:
            output[path] = []
    return output


def _store_path(root: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = root
    for key in path[:-1]:
        current = current.setdefault(key, {})
    current[path[-1]] = value


def aggregate_repeats(
    summaries: dict[str, list[dict[str, Any]]],
    repeat_records: dict[str, list[list[dict[str, Any]]]] | None = None,
    expected_actions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return per-metric repeat mean/sample deviation and pass^k action share."""
    aggregate: dict[str, Any] = {}
    for variant, repeats in summaries.items():
        variant_result: dict[str, Any] = {}
        flattened = [_numeric_paths(repeat) for repeat in repeats]
        paths = set.intersection(*(set(repeat) for repeat in flattened)) if flattened else set()
        for path in sorted(paths):
            values = [repeat[path][0] for repeat in flattened if repeat[path]]
            _store_path(variant_result, path, {
                "mean": statistics.fmean(values) if values else None,
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            })
        if repeat_records and variant in repeat_records:
            by_repeat = [{row.get("question_id"): row for row in rows} for rows in repeat_records[variant]]
            common_ids = set(expected_actions) if expected_actions else (set.union(*(set(rows) for rows in by_repeat)) if by_repeat else set())
            qcorrect = []
            for qid in common_ids:
                expected = expected_actions.get(qid) if expected_actions else STATUS_ACTION.get(str(by_repeat[0].get(qid, {}).get("status")), "unknown")
                qcorrect.append(bool(by_repeat) and all(
                    qid in rows and not rows[qid].get("error")
                    and STATUS_ACTION.get(str(rows[qid].get("status")), "unknown") == expected
                    for rows in by_repeat
                ))
            variant_result["pass_k"] = safe_rate(sum(qcorrect), len(qcorrect))
            variant_result["pass_k_n"] = len(qcorrect)
        aggregate[variant] = variant_result
    return aggregate
