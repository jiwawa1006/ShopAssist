"""Load Markdown knowledge articles into stable, section-sized chunks."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import yaml

from .types import Chunk


REQUIRED_FIELDS = (
    "doc_id",
    "title",
    "category",
    "version",
    "updated_at",
    "jurisdiction",
    "summary",
)
VALID_CATEGORIES = {"returns", "shipping", "payment", "product", "account", "support"}
DOC_ID_RE = re.compile(r"^[a-z0-9_]+$")
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
SECTION_RE = re.compile(r"(?m)^## (.+)$")


class KBError(ValueError):
    """Invalid knowledge base data; messages identify the source filename."""


def load_kb(kb_dir: str | Path) -> list[Chunk]:
    """Load all Markdown files in deterministic filename order."""
    directory = Path(kb_dir)
    chunks = [chunk for path in sorted(directory.glob("*.md")) for chunk in _load_doc(path)]
    if not chunks:
        raise KBError(f"{directory}: 找不到任何 .md 文件")
    return chunks


def _load_doc(path: Path) -> list[Chunk]:
    try:
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeError) as exc:
        raise KBError(f"{path.name}: 無法讀取文件 ({exc})") from exc

    match = FRONTMATTER_RE.match(raw)
    if not match:
        raise KBError(f"{path.name}: 缺少 YAML frontmatter")
    try:
        metadata: Any = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise KBError(f"{path.name}: frontmatter YAML 格式錯誤 ({exc})") from exc
    if not isinstance(metadata, dict):
        raise KBError(f"{path.name}: frontmatter 必須是欄位對應表")

    missing = [field for field in REQUIRED_FIELDS if metadata.get(field) in (None, "")]
    if missing:
        raise KBError(f"{path.name}: 缺少欄位 {missing}")
    doc_id = str(metadata["doc_id"])
    if not DOC_ID_RE.fullmatch(doc_id) or doc_id != path.stem:
        raise KBError(f"{path.name}: doc_id 必須是小寫英數底線且等於檔名")
    category = metadata["category"]
    if not isinstance(category, str) or category not in VALID_CATEGORIES:
        raise KBError(f"{path.name}: category 不合法 {category!r}")

    body = match.group(2)
    sections = list(SECTION_RE.finditer(body))
    if not sections:
        raise KBError(f"{path.name}: 沒有任何 ## 區段")

    chunks: list[Chunk] = []
    for number, section in enumerate(sections, start=1):
        content_start = section.end()
        content_end = sections[number].start() if number < len(sections) else len(body)
        section_text = body[content_start:content_end].strip()
        if not section_text:
            raise KBError(f"{path.name}: ## {section.group(1).strip()} 沒有內容")
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#s{number:02d}",
                doc_id=doc_id,
                version=str(metadata["version"]),
                doc_title=str(metadata["title"]),
                section_title=section.group(1).strip(),
                text=section_text,
            )
        )
    return chunks


def kb_fingerprint(chunks: list[Chunk]) -> str:
    """Hash chunk IDs, versions, and body text in their supplied order."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(f"{chunk.chunk_id}|{chunk.version}|{chunk.text}\n".encode("utf-8"))
    return digest.hexdigest()
