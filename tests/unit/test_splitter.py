"""Tests for Markdown-aware chunking."""
from langchain_core.documents import Document

from bot.splitter import build_chunks


def test_build_chunks_splits_by_headers_and_preserves_metadata():
    doc = Document(
        page_content="# A1\n## Роуминг\nПакет 1,5 ГБ — 69,50 BYN\n## eSIM\nКак активировать",
        metadata={"source": "data/a1/roaming.md", "section": "a1"},
    )
    chunks = build_chunks([doc])

    assert len(chunks) >= 2
    assert all(c.metadata["section"] == "a1" for c in chunks)
    assert all(c.metadata["source"] == "data/a1/roaming.md" for c in chunks)
    assert any("Роуминг" in c.page_content for c in chunks)
    assert any("eSIM" in c.page_content for c in chunks)