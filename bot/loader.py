import os
from typing import List
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document

def get_available_operators(data_dir: str = "data") -> List[str]:
    """Сканирует папку data/ и возвращает список имен подпапок (разделов)."""
    if not os.path.isdir(data_dir):
        return []
    operators = [
        name for name in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, name))
    ]
    return sorted(operators)

def load_markdown_files(data_dir: str = "data") -> List[Document]:
    """Загружает .md из data/ и проставляет метаданные operator из имени папки."""
    operators = set(get_available_operators(data_dir))
    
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
        for operator in operators:
            if f"/{operator}/" in source:
                doc.metadata["operator"] = operator
                break
        else:
            doc.metadata["operator"] = "unknown"

    print(f"✅ Загружено {len(docs)} документов. Найдено разделов: {', '.join(sorted(operators))}.")
    return docs

def get_subtopics(structured_chunks: list, operator: str) -> list[str]:
    """Возвращает уникальные заголовки h2 для выбранного раздела."""
    topics = set()
    for chunk in structured_chunks:
        if chunk.metadata.get("operator") == operator:
            h2 = chunk.metadata.get("h2")
            if h2:
                topics.add(h2.strip())
    return sorted(topics)