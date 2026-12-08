"""Lightweight citation and number checks for generated policy answers."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from .generation import Meta
from .types import Hit


CN_DIGIT = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
NUMBER_UNIT = re.compile(r"([零一二兩三四五六七八九十百千萬]+)(?=\s*(?:個工作天|工作天|日|天|週|周|小時|個月|年|元|塊|%|％|折))")
CHUNK_CITATION = re.compile(r"\[[a-z0-9_]+#s\d{2}\]")
LIST_MARK = re.compile(r"(?m)^\s*\d+[.、)]\s*")
ARABIC_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _chinese_integer(value: str) -> int | None:
    if not value:
        return None
    if all(char in CN_DIGIT for char in value):
        result = 0
        for char in value:
            result = result * 10 + CN_DIGIT[char]
        return result
    if "十" in value:
        tens, _, ones = value.partition("十")
        if any(char not in CN_DIGIT for char in tens + ones):
            return None
        return (CN_DIGIT.get(tens, 1) if tens else 1) * 10 + (CN_DIGIT.get(ones, 0) if ones else 0)
    return None


def extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens while ignoring chunk IDs and list numbering."""
    text = CHUNK_CITATION.sub("", text)
    text = LIST_MARK.sub("", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    numbers = {match.group(0) for match in ARABIC_NUMBER.finditer(text)}
    for match in NUMBER_UNIT.finditer(text):
        value = _chinese_integer(match.group(1))
        if value is not None:
            numbers.add(str(value))
    return {number.rstrip("0").rstrip(".") if "." in number else number for number in numbers}


@dataclass(frozen=True)
class GroundingResult:
    passed: bool
    citation_valid: bool
    reason: str = ""
    unsupported_numbers: list[str] = field(default_factory=list)


def grounding_check(answer: str, meta: Meta, hits: list[Hit], question: str | None) -> GroundingResult:
    retrieved_ids = {hit.chunk.chunk_id for hit in hits}
    cited_ids = set(meta.citations)
    citation_valid = bool(cited_ids) and cited_ids <= retrieved_ids
    if not citation_valid:
        reason = "citation_invalid" if cited_ids else "no_citation"
        return GroundingResult(False, False, reason)

    supported_numbers: set[str] = set()
    for hit in hits:
        if hit.chunk.chunk_id in cited_ids:
            supported_numbers.update(extract_numbers(hit.chunk.text))
    if question is not None:
        supported_numbers.update(extract_numbers(question))

    unsupported = sorted(extract_numbers(answer) - supported_numbers, key=lambda value: (float(value), value))
    return GroundingResult(
        passed=not unsupported,
        citation_valid=True,
        reason="unsupported_number" if unsupported else "",
        unsupported_numbers=unsupported,
    )
