"""Markdown-aware chunking that preserves the header hierarchy."""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter


def build_chunks(documents: List[Document]) -> List[Document]:
    """Split Markdown documents by headers, keeping the hierarchy in metadata.

    Headers (``#``, ``##``, ``###``) are preserved inside each chunk's text so
    the LLM sees the section context; they are also stored in metadata under
    ``h1``, ``h2``, ``h3``. Parent metadata (``section``, ``source``) is copied
    into every produced chunk.

    Args:
        documents: Raw documents loaded from disk.

    Returns:
        Header-aligned chunks with propagated metadata.
    """
    headers_to_split_on = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )

    all_chunks: List[Document] = []
    for doc in documents:
        chunks = md_splitter.split_text(doc.page_content)
        for chunk in chunks:
            # Header splitter drops the original metadata; re-attach it here.
            for key, value in doc.metadata.items():
                chunk.metadata.setdefault(key, value)
            chunk.metadata["source"] = doc.metadata.get("source", "unknown")
        all_chunks.extend(chunks)

    return all_chunks