"""Detect and mask personal or payment information before downstream use."""

from __future__ import annotations

import re


SECRET_LABEL = re.compile(r"(?i)(CVV2?|CVC|安全碼|驗證碼|密碼)(\s*[:：是為]?\s*)([A-Za-z0-9]{3,})")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
TW_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z][12]\d{8}(?![A-Za-z0-9])", re.IGNORECASE)
PHONE = re.compile(r"(?<!\d)09\d{2}[- ]?\d{3}[- ]?\d{3}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def find_sensitive(text: str) -> list[str]:
    """Return categories present in the original, unredacted text."""
    patterns = (
        ("secret", SECRET_LABEL),
        ("card", CARD),
        ("id", TW_ID),
        ("phone", PHONE),
        ("email", EMAIL),
    )
    return [name for name, pattern in patterns if pattern.search(text)]


def redact(text: str) -> str:
    """Replace recognized secrets and personal identifiers with safe markers."""
    text = SECRET_LABEL.sub(r"\1\2[已遮蔽]", text)
    text = CARD.sub("[卡號已遮蔽]", text)
    text = TW_ID.sub("[身分證已遮蔽]", text)
    text = PHONE.sub("[手機已遮蔽]", text)
    text = EMAIL.sub("[Email已遮蔽]", text)
    return text
