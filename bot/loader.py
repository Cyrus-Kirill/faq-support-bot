import os
from typing import List
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document

def load_markdown_files(data_dir: str = "data") -> List[Document]:
    """Загружает все Markdown-файлы из папки data/."""
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()
    print(f"✅ Загружено {len(docs)} документов.")
    return docs