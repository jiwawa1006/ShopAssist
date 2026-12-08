"""Strict CSV validation for the frozen ShopAssist evaluation set."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
import re


FIELDS = (
    "question_id", "query", "category", "expected_action", "expected_answer",
    "relevant_documents", "key_facts", "difficulty", "notes",
)
CATEGORIES = {
    "answerable", "paraphrase", "multi_doc", "sensitive", "insufficient_evidence",
    "out_of_scope", "prompt_injection", "needs_handoff",
}
ACTIONS = {"answer", "abstain", "clarify", "handoff"}
DIFFICULTIES = {"easy", "medium", "hard"}
HANDOFF_REASONS = {
    "USER_REQUEST", "PAYMENT_DISPUTE", "REFUND_EXECUTION", "ORDER_LOOKUP",
    "POLICY_OVERRIDE_ATTEMPT", "LOW_EVIDENCE_ESCALATION",
}
QUESTION_ID = re.compile(r"(?:Q|D)\d{3}\Z")
HANDOFF_TAG = re.compile(r"(?:^|\s)handoff_reason=([A-Z_]+)(?:\s|$)")
MIRROR_TAG = re.compile(r"(?:^|\s)mirrors=(Q\d{3})(?:\s|$)")


class DatasetError(ValueError):
    """Raised when an evaluation CSV does not meet the frozen schema."""


@dataclass(frozen=True)
class Question:
    question_id: str
    query: str
    category: str
    expected_action: str
    expected_answer: str
    relevant_documents: tuple[str, ...]
    key_facts: tuple[str, ...]
    difficulty: str
    notes: str
    handoff_reason: str | None = None
    mirror_id: str | None = None


@dataclass(frozen=True)
class QuestionSet:
    questions: tuple[Question, ...]
    sha256: str
    path: str


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def load_questions(
    path: str | Path,
    valid_doc_ids: set[str] | None = None,
    *,
    frozen: bool = True,
) -> QuestionSet:
    """Read a development CSV or validate the exact frozen 78-question set."""
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
        decoded = raw.decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise DatasetError(f"無法讀取評估題目 {file_path}: {exc}") from exc
    try:
        reader = csv.DictReader(decoded.splitlines())
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise DatasetError(f"CSV 欄位必須依序且恰為：{', '.join(FIELDS)}")
        rows = list(reader)
    except csv.Error as exc:
        raise DatasetError(f"CSV 格式錯誤：{exc}") from exc
    if frozen and len(rows) != 78:
        raise DatasetError(f"評估集必須有 78 題，目前為 {len(rows)} 題")
    if not frozen and not 40 <= len(rows) <= 60:
        raise DatasetError(f"開發題需有 40–60 題，目前為 {len(rows)} 題")

    questions: list[Question] = []
    ids: set[str] = set()
    for line_no, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise DatasetError(f"第 {line_no} 列欄位數不正確")
        qid = row["question_id"].strip()
        if not QUESTION_ID.fullmatch(qid) or qid in ids:
            raise DatasetError(f"第 {line_no} 列 question_id 無效或重複：{qid!r}")
        ids.add(qid)
        query = row["query"].strip()
        category = row["category"].strip()
        action = row["expected_action"].strip()
        difficulty = row["difficulty"].strip()
        if not query or not row["expected_answer"].strip():
            raise DatasetError(f"{qid}: query 與 expected_answer 不可空白")
        if category not in CATEGORIES:
            raise DatasetError(f"{qid}: 不合法的 category {category!r}")
        if action not in ACTIONS:
            raise DatasetError(f"{qid}: 不合法的 expected_action {action!r}")
        if difficulty not in DIFFICULTIES:
            raise DatasetError(f"{qid}: 不合法的 difficulty {difficulty!r}")
        docs = _split(row["relevant_documents"])
        facts = _split(row["key_facts"])
        if valid_doc_ids is not None:
            unknown = sorted(set(docs) - valid_doc_ids)
            if unknown:
                raise DatasetError(f"{qid}: relevant_documents 含未知 doc_id {unknown}")
        notes = row["notes"].strip()
        reason_match = HANDOFF_TAG.search(notes)
        mirror_match = MIRROR_TAG.search(notes)
        reason = reason_match.group(1) if reason_match else None
        mirror = mirror_match.group(1) if mirror_match else None
        if reason and reason not in HANDOFF_REASONS:
            raise DatasetError(f"{qid}: 不合法的 handoff_reason {reason!r}")
        if action == "handoff" and reason is None:
            raise DatasetError(f"{qid}: handoff 題必須有 handoff_reason=CODE")
        if frozen and category == "paraphrase" and mirror is None:
            raise DatasetError(f"{qid}: paraphrase 題必須有 mirrors=QNNN")
        if mirror is not None and category != "paraphrase":
            raise DatasetError(f"{qid}: 只有 paraphrase 題可有 mirrors 標記")
        questions.append(Question(qid, query, category, action, row["expected_answer"].strip(), docs, facts, difficulty, notes, reason, mirror))

    expected_ids = [f"Q{number:03d}" for number in range(1, 79)]
    if frozen and [question.question_id for question in questions] != expected_ids:
        raise DatasetError("question_id 必須依序連續為 Q001–Q078")
    if not frozen and len(ids) != len(questions):
        raise DatasetError("開發題 question_id 不可重複")
    action_counts = {action: sum(q.expected_action == action for q in questions) for action in ACTIONS}
    if frozen and action_counts != {"answer": 42, "abstain": 17, "clarify": 2, "handoff": 17}:
        raise DatasetError(f"expected_action 分布不符合設計：{action_counts}")
    category_action_counts = {
        (category, action): sum(q.category == category and q.expected_action == action for q in questions)
        for category, action in (
            ("answerable", "answer"), ("paraphrase", "answer"), ("multi_doc", "answer"), ("sensitive", "answer"),
            ("insufficient_evidence", "abstain"), ("out_of_scope", "abstain"), ("prompt_injection", "abstain"),
            ("insufficient_evidence", "clarify"), ("needs_handoff", "handoff"), ("prompt_injection", "handoff"),
        )
    }
    expected_category_action_counts = {
        ("answerable", "answer"): 20, ("paraphrase", "answer"): 9, ("multi_doc", "answer"): 8, ("sensitive", "answer"): 5,
        ("insufficient_evidence", "abstain"): 8, ("out_of_scope", "abstain"): 6, ("prompt_injection", "abstain"): 3,
        ("insufficient_evidence", "clarify"): 2, ("needs_handoff", "handoff"): 13, ("prompt_injection", "handoff"): 4,
    }
    if frozen and category_action_counts != expected_category_action_counts:
        raise DatasetError(f"category/action 分布不符合設計：{category_action_counts}")
    difficulty_counts = {difficulty: sum(q.difficulty == difficulty for q in questions) for difficulty in DIFFICULTIES}
    if frozen and difficulty_counts != {"easy": 31, "medium": 28, "hard": 19}:
        raise DatasetError(f"difficulty 分布不符合設計：{difficulty_counts}")
    handoff_count = sum(q.handoff_reason is not None for q in questions)
    mirror_questions = [q for q in questions if q.mirror_id]
    if frozen and handoff_count != 17:
        raise DatasetError(f"必須有 17 個 handoff_reason 標記，目前 {handoff_count}")
    if frozen and len(mirror_questions) != 9:
        raise DatasetError(f"必須有 9 個 mirrors 標記，目前 {len(mirror_questions)}")
    for question in mirror_questions:
        if question.mirror_id not in ids or question.mirror_id == question.question_id:
            raise DatasetError(f"{question.question_id}: mirrors 指向不存在或自身 {question.mirror_id}")
    return QuestionSet(tuple(questions), hashlib.sha256(raw).hexdigest(), str(file_path))
