"""Repeatable JSONL evaluation runs with append-only resume semantics."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..generation import prompt_fingerprint
from ..kb_loader import kb_fingerprint
from ..llm.base import LLMProvider
from ..redact import redact
from ..retriever import HybridRetriever
from ..types import Status
from .dataset import QuestionSet
from .judge import assert_judge_differs, judge_record
from .metrics import aggregate_repeats, compute_metrics, fact_supported

TAIPEI = ZoneInfo("Asia/Taipei")
VARIANTS = {"A_llm_only", "B_rag_basic", "C_shopassist"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def latest_ok_ids(path: str | Path) -> set[str]:
    """IDs whose last result line has no error; older successes do not count."""
    latest: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(Path(path)):
        if row.get("question_id"):
            latest[str(row["question_id"])] = row
    return {qid for qid, row in latest.items() if not row.get("error")}


def _latest_rows(path: Path) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        if row.get("question_id"):
            latest[str(row["question_id"])] = row
    return list(latest.values())


def _git_commit() -> str | None:
    try:
        value = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=3).stdout.strip()
        return value or None
    except (OSError, subprocess.SubprocessError):
        return None


def make_run_config(
    question_set: QuestionSet,
    retriever: HybridRetriever,
    generator: dict[str, Any],
    judge_config: dict[str, Any] | None = None,
    *,
    top_k: int = 5,
    thresholds: dict[str, Any] | None = None,
    switches: dict[str, Any] | None = None,
    dev_set_sha256: str | None = None,
) -> dict[str, Any]:
    """Create safe reproducibility metadata without credential-bearing fields."""
    chunks = retriever.chunks
    return {
        "provider": generator.get("provider"),
        "model": generator.get("model"),
        "family": generator.get("family"),
        "temperature": 0 if generator.get("send_temperature", True) else None,
        "send_temperature": bool(generator.get("send_temperature", True)),
        "reasoning_effort": generator.get("reasoning_effort"),
        "timeout_seconds": generator.get("timeout_seconds", 60.0),
        "max_retries": generator.get("max_retries", 4),
        "price_in_per_1k": generator.get("price_in_per_1k"),
        "price_out_per_1k": generator.get("price_out_per_1k"),
        "judge_provider": (judge_config or {}).get("provider") if judge_config else None,
        "judge_model": (judge_config or {}).get("model") if judge_config else None,
        "judge_family": (judge_config or {}).get("family") if judge_config else None,
        "judge_temperature": (
            0 if judge_config and judge_config.get("send_temperature", True) else None
        ),
        "judge_send_temperature": (
            bool(judge_config.get("send_temperature", True)) if judge_config else None
        ),
        "judge_reasoning_effort": (judge_config or {}).get("reasoning_effort") if judge_config else None,
        "judge_timeout_seconds": (judge_config or {}).get("timeout_seconds", 60.0) if judge_config else None,
        "judge_max_retries": (judge_config or {}).get("max_retries", 4) if judge_config else None,
        "judge_price_in_per_1k": (judge_config or {}).get("price_in_per_1k") if judge_config else None,
        "judge_price_out_per_1k": (judge_config or {}).get("price_out_per_1k") if judge_config else None,
        "retriever_mode": retriever.mode,
        "top_k": top_k,
        "thresholds": thresholds or {},
        "switches": switches or {},
        "system_prompt_sha256": prompt_fingerprint(),
        "kb_fingerprint": kb_fingerprint(chunks),
        "question_set_sha256": question_set.sha256,
        "dev_set_sha256": dev_set_sha256,
        "git_commit": _git_commit(),
        "started_at": datetime.now(TAIPEI).isoformat(timespec="seconds"),
        "api_key_env": generator.get("api_key_env"),
    }


def _record_from_result(result: Any, question: Any, retriever: HybridRetriever) -> dict[str, Any]:
    row = asdict(result)
    row["question_id"] = question.question_id
    row["expected_action"] = question.expected_action
    row["expected_documents"] = list(question.relevant_documents)
    row["key_facts"] = list(question.key_facts)
    row["citation_valid"] = result.grounding.get("citation_valid")
    row["claims_supported"] = None
    row["key_facts_supported_ratio"] = None
    if result.status == Status.ANSWERED.value and question.expected_action == "answer" and question.key_facts:
        by_id = {chunk.chunk_id: chunk for chunk in retriever.chunks}
        cited_text = " ".join(by_id[cid].text for cid in result.cited if cid in by_id)
        flags = [fact_supported(fact, cited_text) for fact in question.key_facts]
        row["key_facts_supported_ratio"] = sum(flags) / len(flags)
        row["claims_supported"] = all(flags)
    return row


def run_evaluation(
    question_set: QuestionSet,
    variants: list[str],
    repeats: int,
    make_agent: Callable[[str], Any],
    outdir: str | Path,
    *,
    run_config: dict[str, Any],
    resume: bool = True,
    judge: LLMProvider | None = None,
    generator_config: dict[str, Any] | None = None,
    judge_config: dict[str, Any] | None = None,
    retriever: HybridRetriever,
) -> dict[str, Any]:
    """Run variants/repeats, retry only error rows, judge pending answers, summarize."""
    invalid = set(variants) - VARIANTS
    if invalid or not variants or repeats < 1:
        raise ValueError(f"Invalid variants/repeats: {sorted(invalid)}, repeats={repeats}")
    if judge is not None:
        if generator_config is None or judge_config is None:
            raise ValueError("judge evaluation requires generator_config and judge_config")
        assert_judge_differs(generator_config, judge_config)
    output = Path(outdir)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        compare_saved = {key: value for key, value in saved_config.items() if key != "started_at"}
        compare_new = {key: value for key, value in run_config.items() if key != "started_at"}
        if compare_saved != compare_new:
            raise ValueError("執行設定與既有 config.json 不一致；請使用新的 run-id")
    else:
        config_path.write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    question_by_id = {question.question_id: question for question in question_set.questions}
    all_summaries: dict[str, list[dict[str, Any]]] = {variant: [] for variant in variants}
    all_repeat_rows: dict[str, list[list[dict[str, Any]]]] = {variant: [] for variant in variants}

    for repeat_index in range(1, repeats + 1):
        for variant in variants:
            path = output / variant / f"repeat_{repeat_index}.jsonl"
            done = latest_ok_ids(path) if resume else set()
            agent = make_agent(variant)
            for question in question_set.questions:
                if question.question_id in done:
                    continue
                try:
                    result = agent.answer(question.query)
                    row = _record_from_result(result, question, retriever)
                except Exception as exc:  # noqa: BLE001 - record row failure and continue the run
                    row = {"question_id": question.question_id, "variant": variant, "query": redact(question.query), "status": "ABSTAIN", "answer": "", "error": f"{type(exc).__name__}: {exc}", "model": "rule_based", "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "latency_ms": 0.0, "retrieval": [], "cited": [], "citation_valid": None, "claims_supported": None, "key_facts_supported_ratio": None}
                _append_jsonl(path, row)
            current = _latest_rows(path)
            all_repeat_rows[variant].append(current)

            if judge is not None:
                judgment_path = output / "judgments.jsonl"
                judgements = _read_jsonl(judgment_path)
                latest_judgment: dict[tuple[str, str, int], dict[str, Any]] = {}
                for entry in judgements:
                    key = (str(entry.get("question_id")), str(entry.get("variant")), int(entry.get("repeat", 0)))
                    latest_judgment[key] = entry
                for record in current:
                    qid = str(record.get("question_id"))
                    key = (qid, variant, repeat_index)
                    previous = latest_judgment.get(key)
                    if record.get("error") or record.get("status") != Status.ANSWERED.value:
                        continue
                    if previous and previous.get("verdict") in {"correct", "partial", "incorrect"}:
                        continue
                    question = question_by_id[qid]
                    by_id = {chunk.chunk_id: chunk for chunk in retriever.chunks}
                    target_docs = set(question.relevant_documents)
                    relevant_chunks = [chunk for chunk in retriever.chunks if chunk.doc_id in target_docs]
                    cited_chunks = [by_id[cid] for cid in record.get("cited", []) if cid in by_id]
                    combined = {chunk.chunk_id: chunk for chunk in cited_chunks + relevant_chunks}
                    chunks = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text} for c in combined.values()]
                    judgment = judge_record(judge, question, record, chunks)
                    judgment.update(variant=variant, repeat=repeat_index)
                    _append_jsonl(judgment_path, judgment)

            latest_records = _latest_rows(path)
            latest_judgments: dict[str, dict[str, Any]] = {}
            for entry in _read_jsonl(output / "judgments.jsonl"):
                if entry.get("variant") == variant and entry.get("repeat") == repeat_index:
                    latest_judgments[str(entry.get("question_id"))] = entry
            summary = compute_metrics(question_set.questions, latest_records, latest_judgments.values())
            all_summaries[variant].append(summary)
            summary_path = output / "summary.json"
            prior = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            prior.setdefault(variant, {})[f"repeat_{repeat_index}"] = summary
            summary_path.write_text(json.dumps(prior, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if repeats > 1:
        expected_actions = {question.question_id: question.expected_action for question in question_set.questions}
        aggregate = aggregate_repeats(all_summaries, all_repeat_rows, expected_actions)
        (output / "aggregate.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    expected_actions = {question.question_id: question.expected_action for question in question_set.questions}
    return {"run_dir": str(output), "summaries": all_summaries, "aggregate": aggregate_repeats(all_summaries, all_repeat_rows, expected_actions) if repeats > 1 else None}
