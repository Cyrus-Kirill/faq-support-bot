"""Tests for section tagging and subtopic extraction in the loader."""
from pathlib import Path

from bot.loader import get_available_sections, get_subtopics, load_markdown_files


def test_get_available_sections_reads_subfolders(tmp_path: Path):
    for name in ("a1", "mts", "life"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "doc.md").write_text("# Title\ncontent", encoding="utf-8")

    assert get_available_sections(str(tmp_path)) == ["a1", "life", "mts"]


def test_get_available_sections_returns_empty_for_missing_dir(tmp_path: Path):
    assert get_available_sections(str(tmp_path / "nonexistent")) == []


def test_load_markdown_files_tags_section(tmp_path: Path):
    (tmp_path / "a1").mkdir()
    (tmp_path / "a1" / "roaming.md").write_text("# Title\nBody", encoding="utf-8")
    (tmp_path / "mts").mkdir()
    (tmp_path / "mts" / "roaming.md").write_text("# Title\nBody", encoding="utf-8")

    docs = load_markdown_files(str(tmp_path))
    by_source = {
        Path(d.metadata["source"]).parent.name: d.metadata["section"] for d in docs
    }
    assert by_source == {"a1": "a1", "mts": "mts"}


def test_get_subtopics_filters_by_section():
    from langchain_core.documents import Document

    chunks = [
        Document(page_content="", metadata={"section": "a1", "h2": "Roaming"}),
        Document(page_content="", metadata={"section": "a1", "h2": "eSIM"}),
        Document(page_content="", metadata={"section": "mts", "h2": "Roaming"}),
    ]
    assert get_subtopics(chunks, "a1") == ["Roaming", "eSIM"]
    assert get_subtopics(chunks, "mts") == ["Roaming"]
    assert get_subtopics(chunks, "life") == []