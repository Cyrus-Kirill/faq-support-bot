"""Directory loader with section tagging and subtopic extraction."""
from __future__ import annotations

import os
from typing import List

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document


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


def load_markdown_files(data_dir: str = "data") -> List[Document]:
    """Load every Markdown file under ``data_dir`` and tag it with its section.

    The section is taken from the immediate subfolder name. Files that do not
    belong to any subfolder receive ``section="unknown"``.
    """
    sections = set(get_available_sections(data_dir))

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()

    for doc in docs:
        source = (doc.metadata.get("source") or "").replace("\\", "/")
        for section in sections:
            if f"/{section}/" in source:
                doc.metadata["section"] = section
                break
        else:
            doc.metadata["section"] = "unknown"

    return docs


def get_subtopics(structured_chunks: list[Document], section: str) -> list[str]:
    """Return sorted unique ``h2`` headings for the given section.

    Args:
        structured_chunks: Chunks produced by :func:`build_chunks`.
        section: Section name as stored in ``metadata["section"]``.

    Returns:
        Sorted list of unique subtopic strings, or an empty list if none found.
    """
    topics: set[str] = set()
    for chunk in structured_chunks:
        if chunk.metadata.get("section") == section:
            h2 = chunk.metadata.get("h2")
            if h2:
                topics.add(h2.strip())
    return sorted(topics)