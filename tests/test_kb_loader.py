import re

import pytest

from shopassist.kb_loader import KBError, kb_fingerprint, load_kb


DOC = """---
doc_id: sample
title: 範例
category: returns
version: '1.0'
updated_at: 2026-01-01
jurisdiction: TW
summary: 測試文件
---

前言不應進入 chunk

## 第一節
第一節正文。
### 子節
子節併入上層。

## 第二節
第二節正文。
"""


def test_fr01_sections_become_chunks_and_preamble_is_excluded(tmp_path):
    (tmp_path / "sample.md").write_text(DOC, encoding="utf-8")

    chunks = load_kb(tmp_path)

    assert [chunk.chunk_id for chunk in chunks] == ["sample#s01", "sample#s02"]
    assert "前言不應進入 chunk" not in " ".join(chunk.text for chunk in chunks)
    assert "### 子節" in chunks[0].text
    assert chunks[0].section_title == "第一節"


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("sample.md", "## no frontmatter\ntext", "frontmatter"),
        ("sample.md", DOC.replace("summary: 測試文件\n", ""), "sample.md"),
        ("different.md", DOC, "different.md"),
    ],
)
def test_fr01_invalid_documents_name_the_file(tmp_path, name, content, message):
    (tmp_path / name).write_text(content, encoding="utf-8")

    with pytest.raises(KBError, match=message):
        load_kb(tmp_path)


def test_fr01_fingerprint_changes_when_chunk_text_changes(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text(DOC, encoding="utf-8")
    before = kb_fingerprint(load_kb(tmp_path))
    path.write_text(DOC.replace("第一節正文。", "第一節文字已修改。"), encoding="utf-8")

    assert kb_fingerprint(load_kb(tmp_path)) != before


def test_kb_has_47_sections_within_documented_length():
    chunks = load_kb("kb")

    assert len(chunks) == 47
    for chunk in chunks:
        length = len(re.sub(r"\s", "", chunk.text))
        assert 80 <= length <= 400, f"{chunk.chunk_id} length={length}"
