# bot/splitter.py
from typing import List
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def build_chunks(documents: List[Document]) -> List[Document]:
    """Нарезает документы на чанки: сначала по заголовкам, затем рекурсивно."""
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    
    # Второй сплиттер для дробления крупных секций
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=50,
    )

    all_chunks = []
    for doc in documents:
        # Сначала режем по заголовкам Markdown
        md_chunks = md_splitter.split_text(doc.page_content)
        for chunk in md_chunks:
            chunk.metadata["source"] = doc.metadata.get("source", "unknown")
        # Затем дробим на мелкие куски
        final_chunks = text_splitter.split_documents(md_chunks)
        all_chunks.extend(final_chunks)
        
    print(f"✅ Получено {len(all_chunks)} чанков.")
    return all_chunks