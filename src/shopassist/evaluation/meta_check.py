"""Measure answer-meta parsing and provider truncation signals on a small sample."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..generation import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_response,
    prompt_fingerprint,
)
from ..llm.base import LLMProvider
from ..redact import redact
from ..retriever import HybridRetriever
from .dataset import QuestionSet


def check_meta_parse(
    question_set: QuestionSet,
    retriever: HybridRetriever,
    provider: LLMProvider,
    output_path: str | Path,
    *,
    sample_size: int = 15,
    max_tokens: int = 800,
    seed: int = 0,
    offline: bool = False,
    request_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not 10 <= sample_size <= 20:
        raise ValueError("meta parse-rate sample size must be 10–20")
    if sample_size > len(question_set.questions):
        raise ValueError("sample size exceeds development question count")
    sample = random.Random(seed).sample(list(question_set.questions), sample_size)
    rows: list[dict[str, Any]] = []
    for question in sample:
        query = redact(question.query)
        retrieval = retriever.retrieve(query)
        try:
            response = provider.complete(SYSTEM_PROMPT, build_user_prompt(query, retrieval.hits), max_tokens=max_tokens)
            _, meta = parse_response(response.text)
            finish_reason = response.finish_reason
            rows.append({
                "question_id": question.question_id,
                "parsed": meta.parsed,
                "can_answer": meta.can_answer,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "finish_reason": finish_reason,
                "truncated": finish_reason in {"length", "max_tokens"},
                "possible_truncation": finish_reason in {"length", "max_tokens"} or response.output_tokens >= max_tokens or not meta.parsed,
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001 - persist each provider failure in the report
            error_text = str(exc).lower()
            rows.append({
                "question_id": question.question_id, "parsed": False, "can_answer": None,
                "input_tokens": 0, "output_tokens": 0, "finish_reason": None,
                "truncated": False, "possible_truncation": True,
                "error": f"{type(exc).__name__}: {exc}",
            })
            # Billing/auth/access failures affect every request; stop immediately
            # instead of repeating an unavailable service across the sample.
            if any(marker in error_text for marker in ("no credits", "billing", "invalid api key", "unauthorized", "401", "403")):
                break
    successful = [row for row in rows if not row["error"]]
    parsed_count = sum(row["parsed"] for row in successful)
    null_count = sum(row["can_answer"] is None for row in successful)
    report = {
        "provider": provider.name,
        "model": provider.model,
        "family": provider.family,
        "offline_mock": offline,
        "request_settings": {"max_tokens": max_tokens, **(request_settings or {})},
        "dev_set_sha256": question_set.sha256,
        "system_prompt_sha256": prompt_fingerprint(),
        "retriever_mode": retriever.mode,
        "sample_size": sample_size,
        "attempted_calls": len(rows),
        "successful_calls": len(successful),
        "parse_rate": parsed_count / len(successful) if successful else None,
        "can_answer_null_rate": null_count / len(successful) if successful else None,
        "truncated_count": sum(row["truncated"] for row in successful),
        "possible_truncation_count": sum(row["possible_truncation"] for row in successful),
        "failed_calls": sum(bool(row["error"]) for row in rows),
        "records": rows,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
