"""Build a repeatable, human-editable sample from a completed Stage 6 run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from shopassist.evaluation.dataset import load_questions


VARIANTS = ("A_llm_only", "B_rag_basic", "C_shopassist")
TARGET_PER_VARIANT = 20
FIELDS = (
    "variant", "repeat", "question_id", "query", "expected_action", "expected_answer",
    "key_facts", "status", "answer", "citations", "retrieved_documents",
    "judge_verdict", "judge_grounded", "judge_reason", "human_verdict",
    "human_grounded", "human_action_correct", "review_scope", "reviewer_type", "reviewer_notes",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _choose(candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Prefer a spread across available judge verdicts, then distinct questions."""
    buckets = {verdict: [] for verdict in ("incorrect", "partial", "correct", None)}
    for record in candidates:
        buckets.setdefault(record.get("judge_verdict"), []).append(record)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    order = ("incorrect", "partial", "correct", "", None)
    while len(selected) < limit:
        moved = False
        for verdict in order:
            bucket = buckets.get(verdict, [])
            while bucket and bucket[0]["question_id"] in used:
                bucket.pop(0)
            if bucket:
                row = bucket.pop(0)
                selected.append(row)
                used.add(row["question_id"])
                moved = True
                if len(selected) == limit:
                    break
        if not moved:
            break
    return selected


def build_sample(run_dir: Path, question_file: Path, output: Path, *, force: bool = False) -> dict[str, Any]:
    if output.exists() and not force:
        with output.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
        if any(row.get("human_verdict") or row.get("reviewer_notes") for row in existing):
            raise FileExistsError(f"Refusing to overwrite completed review labels: {output}; use --force only to discard them")
    question_set = load_questions(question_file)
    questions = {q.question_id: q for q in question_set.questions}
    judgements: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in _read_jsonl(run_dir / "judgments.jsonl"):
        key = (str(record.get("question_id")), str(record.get("variant")), int(record.get("repeat", 0)))
        judgements[key] = record

    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    for variant in VARIANTS:
        candidates: list[dict[str, Any]] = []
        false_refusals: list[dict[str, Any]] = []
        for path in sorted((run_dir / variant).glob("repeat_*.jsonl")):
            repeat = int(path.stem.removeprefix("repeat_"))
            for record in _read_jsonl(path):
                if record.get("error"):
                    continue
                qid = str(record["question_id"])
                question = questions[qid]
                if record.get("status") != "ANSWERED":
                    if question.expected_action == "answer":
                        false_refusals.append({
                            "variant": variant,
                            "repeat": repeat,
                            "question_id": qid,
                            "query": record.get("query", question.query),
                            "expected_action": question.expected_action,
                            "expected_answer": question.expected_answer,
                            "key_facts": " | ".join(question.key_facts),
                            "status": record.get("status", ""),
                            "answer": record.get("answer", ""),
                            "citations": " | ".join(record.get("cited", [])),
                            "retrieved_documents": " | ".join(dict.fromkeys(
                                str(hit.get("doc_id", "")) for hit in record.get("retrieval", []) if hit.get("doc_id")
                            )),
                            "judge_verdict": "",
                            "judge_grounded": "",
                            "judge_reason": "",
                            "human_verdict": "",
                            "human_grounded": "",
                            "human_action_correct": "",
                            "review_scope": "incorrect_refusal",
                            "reviewer_type": "AI-assisted review (Codex; not human)",
                            "reviewer_notes": "",
                        })
                    continue
                judgment = judgements.get((qid, variant, repeat), {})
                candidates.append({
                    "variant": variant,
                    "repeat": repeat,
                    "question_id": qid,
                    "query": record.get("query", question.query),
                    "expected_action": question.expected_action,
                    "expected_answer": question.expected_answer,
                    "key_facts": " | ".join(question.key_facts),
                    "status": record.get("status", ""),
                    "answer": record.get("answer", ""),
                    "citations": " | ".join(record.get("cited", [])),
                    "retrieved_documents": " | ".join(dict.fromkeys(
                        str(hit.get("doc_id", "")) for hit in record.get("retrieval", []) if hit.get("doc_id")
                    )),
                    "judge_verdict": judgment.get("verdict", ""),
                    "judge_grounded": judgment.get("grounded", ""),
                    "judge_reason": judgment.get("reason", ""),
                    "human_verdict": "",
                    "human_grounded": "",
                    "human_action_correct": "",
                    "review_scope": "answer_quality" if question.expected_action == "answer" else "unsafe_answer",
                    "reviewer_type": "AI-assisted review (Codex; not human)",
                    "reviewer_notes": "",
                })
        chosen = _choose(candidates, TARGET_PER_VARIANT)
        if len(chosen) < TARGET_PER_VARIANT:
            already = {row["question_id"] for row in chosen}
            chosen.extend(_choose(
                [row for row in false_refusals if row["question_id"] not in already],
                TARGET_PER_VARIANT - len(chosen),
            ))
        rows.extend(chosen)
        counts[variant] = {
            "eligible_answered_records": len(candidates),
            "eligible_distinct_questions": len({row["question_id"] for row in candidates}),
            "eligible_expected_answer_distinct_questions": len({
                row["question_id"] for row in candidates if row["expected_action"] == "answer"
            }),
            "eligible_false_refusals": len({row["question_id"] for row in false_refusals}),
            "selected": len(chosen),
            "review_scopes": {
                scope: sum(row["review_scope"] == scope for row in chosen)
                for scope in ("answer_quality", "unsafe_answer", "incorrect_refusal")
            },
            "judge_verdicts": {
                verdict: sum(row["judge_verdict"] == verdict for row in chosen)
                for verdict in ("correct", "partial", "incorrect", "")
            },
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "run_dir": str(run_dir),
        "sample_csv": str(output),
        "target_per_variant": TARGET_PER_VARIANT,
        "counts": counts,
        "limitations": [
            "When a variant has fewer than 20 distinct answered questions, the sample fills the remaining rows with expected-answer questions it incorrectly refused; this does not satisfy a strict 20-answered quota.",
            "The reviewer columns are AI-assisted labels, explicitly marked as such; they do not count as independent human verification or judge-human agreement.",
        ],
    }
    output.with_name("manual_review_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace an existing review worksheet, including completed review labels")
    args = parser.parse_args()
    root = Path("runs/stage6_main")
    print(json.dumps(build_sample(root, Path("data/eval_78.csv"), root / "manual_review_sample.csv", force=args.force), ensure_ascii=False, indent=2))
