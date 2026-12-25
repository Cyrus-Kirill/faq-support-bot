"""Directory loader with section tagging and subtopic extraction.

Replaces langchain-community's DirectoryLoader/TextLoader (deprecated as
part of the langchain-community sunset) with a tiny stdlib implementation.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def get_available_sections(data_dir: str = "data") -> List[str]:
    """Return sorted subfolder names under ``data_dir``.

    Each subfolder is treated as a section. A missing directory yields an
    empty list rather than raising.
    """
    if not os.path.isdir(data_dir):
        return []
    return sorted(
        name
        for name in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, name))
    )


def _iter_markdown_files(data_dir: str) -> List[Path]:
    """Return sorted Markdown files under ``data_dir`` (recursive)."""
    root = Path(data_dir)
    if not root.is_dir():
        return []
    return sorted(root.rglob("*.md"))


def load_markdown_files(data_dir: str = "data") -> List[Document]:
    """Load every Markdown file under ``data_dir`` and tag it with its section.

    Section = the first path component beneath ``data_dir`` (i.e. immediate
    subfolder). Files directly in ``data_dir`` and files in folders that are
    not recognised as a section get ``section="unknown"``.
    """
    sections = get_available_sections(data_dir)
    section_set = set(sections)

    docs: List[Document] = []
    for path in _iter_markdown_files(data_dir):
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to read %s: %s", path, exc)
            continue

        rel = path.relative_to(data_dir)
        section = (
            rel.parts[0]
            if len(rel.parts) > 1 and rel.parts[0] in section_set
            else "unknown"
        )
        docs.append(
            Document(
                page_content=content,
                metadata={"source": path.as_posix(), "section": section},
            )
        )

    logger.info(
        "Loaded %d documents; sections: %s",
        len(docs),
        ", ".join(sections) if sections else "(none)",
    )
    return docs


def get_subtopics(structured_chunks: list[Document], section: str) -> list[str]:
    """Return sorted unique ``h2`` headings for the given section."""
    topics: set[str] = set()
    for chunk in structured_chunks:
        if chunk.metadata.get("section") == section:
            h2 = chunk.metadata.get("h2")
            if h2:
                topics.add(h2.strip())
    return sorted(topics)