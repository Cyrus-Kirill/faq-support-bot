from typing import List
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document


def build_chunks(documents: List[Document]) -> List[Document]:
    """
    Режет Markdown по заголовкам (#, ##, ###), сохраняя структуру в метаданных.
    Возвращает секции ~500-1500 символов — они станут родительскими в parent-child.
    """
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )

    all_chunks: List[Document] = []
    for doc in documents:
        chunks = md_splitter.split_text(doc.page_content)
        for chunk in chunks:
            # Наследуем метаданные родителя (operator, source и др.)
            for key, value in doc.metadata.items():
                chunk.metadata.setdefault(key, value)
            chunk.metadata["source"] = doc.metadata.get("source", "unknown")
        all_chunks.extend(chunks)

    print(f"✅ Получено {len(all_chunks)} структурированных секций.")
    return all_chunks