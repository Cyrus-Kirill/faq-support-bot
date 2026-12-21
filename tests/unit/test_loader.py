from pathlib import Path
from bot.loader import get_available_operators, load_markdown_files


def test_get_available_operators_reads_subfolders(tmp_path: Path):
    # Создаём временное дерево: data/{a1, mts, life}/file.md
    for op in ("a1", "mts", "life"):
        (tmp_path / op).mkdir()
        (tmp_path / op / "doc.md").write_text("# Title\ncontent", encoding="utf-8")

    operators = get_available_operators(str(tmp_path))
    assert operators == ["a1", "life", "mts"]


def test_get_available_operators_returns_empty_for_missing_dir(tmp_path: Path):
    assert get_available_operators(str(tmp_path / "nonexistent")) == []


def test_load_markdown_files_tags_operator(tmp_path: Path):
    (tmp_path / "a1").mkdir()
    (tmp_path / "a1" / "roaming.md").write_text("# Title\nBody", encoding="utf-8")
    (tmp_path / "mts").mkdir()
    (tmp_path / "mts" / "roaming.md").write_text("# Title\nBody", encoding="utf-8")

    docs = load_markdown_files(str(tmp_path))
    assert len(docs) == 2
    by_source = {Path(d.metadata["source"]).parent.name: d.metadata["operator"] for d in docs}
    assert by_source == {"a1": "a1", "mts": "mts"}