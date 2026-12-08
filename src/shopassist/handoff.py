"""Append-only simulated human-support tickets."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from . import fixed
from .redact import redact

TAIPEI = ZoneInfo("Asia/Taipei")


class TicketStore:
    """Store simulated tickets as JSON Lines for this single-process demo."""

    def __init__(self, path: str | Path = "tickets/tickets.jsonl") -> None:
        self.path = Path(path)

    def create(self, reason: str, question: str, summary: str, source_ids: list[str]) -> dict[str, Any]:
        now = datetime.now(TAIPEI)
        day = now.strftime("%Y%m%d")
        prefix = f"SIM-{day}-"
        highest = 0
        for existing in self.list_tickets():
            ticket_id = str(existing.get("ticket_id", ""))
            if ticket_id.startswith(prefix):
                suffix = ticket_id[len(prefix):]
                if suffix.isdigit():
                    highest = max(highest, int(suffix))
        ticket = {
            "ticket_id": f"{prefix}{highest + 1:04d}",
            "reason": reason,
            "question": redact(question),
            "summary": redact(f"{reason}: {summary}")[:240],
            "source_ids": list(dict.fromkeys(source_ids)),
            "status": "SIMULATED_PENDING",
            "created_at": now.isoformat(timespec="seconds"),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return ticket

    def list_tickets(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get("ticket_id"):
                rows.append(value)
        return rows


_REASONS = {
    "USER_REQUEST": "你要求真人客服協助",
    "PAYMENT_DISPUTE": "付款問題需要人工核對",
    "REFUND_EXECUTION": "退款執行需要人工處理",
    "ORDER_LOOKUP": "個別訂單查詢需要人工處理",
    "POLICY_OVERRIDE_ATTEMPT": "此要求需要人工確認",
    "LOW_EVIDENCE_ESCALATION": "資料不足，已依要求轉真人客服",
}


def handoff_message(note: str, ticket: dict[str, Any]) -> str:
    reason = str(ticket["reason"])
    pieces = [note.strip()] if note.strip() else []
    pieces.extend(
        [
            _REASONS.get(reason, "需要真人客服協助"),
            f"模擬案件編號：{ticket['ticket_id']}（{reason}）",
            fixed.SIMULATED_NOTICE,
        ]
    )
    return "\n".join(pieces)


def summarize(reason: str, question: str) -> str:
    clean = re.sub(r"\s+", " ", redact(question)).strip()
    return clean[:100] if clean else _REASONS.get(reason, "需要真人客服協助")
