from langchain_core.documents import Document
from bot.splitter import build_chunks


def test_build_chunks_splits_by_headers_and_preserves_metadata():
    doc = Document(
        page_content="# A1\n## Роуминг\nПакет 1,5 ГБ — 69,50 BYN\n## eSIM\nКак активировать",
        metadata={"source": "data/a1/roaming.md", "operator": "a1"},
    )
    chunks = build_chunks([doc])

    # Должно быть 2 секции (Роуминг и eSIM) + возможно вводная
    assert len(chunks) >= 2
    assert all(c.metadata["operator"] == "a1" for c in chunks)
    assert all(c.metadata["source"] == "data/a1/roaming.md" for c in chunks)
    # Проверяем, что заголовки остались в тексте
    assert any("Роуминг" in c.page_content for c in chunks)
    assert any("eSIM" in c.page_content for c in chunks)