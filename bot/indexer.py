from typing import Dict
from bot.loader import get_available_operators
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.storage import LocalFileStore, create_kv_docstore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from qdrant_client.http import models
from bot.config import settings

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

def build_vectorstore(collection_name: str = settings.QDRANT_COLLECTION) -> QdrantVectorStore:
    client = QdrantClient(url=settings.QDRANT_URL)
    embeddings = get_embeddings()

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=len(embeddings.embed_query("test")),
                distance=models.Distance.COSINE,
            ),
        )
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.operator",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception:
        pass

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

# --- ГЛОБАЛЬНЫЕ ОБЪЕКТЫ ДЛЯ PARENT-CHILD ---
fs = LocalFileStore("./parent_docs")
docstore = create_kv_docstore(fs)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

cross_encoder = HuggingFaceCrossEncoder(
    model_name=settings.RERANKER_MODEL,
    model_kwargs={"device": "cuda"},
)
reranker = CrossEncoderReranker(model=cross_encoder, top_n=5)

def get_indexer(vectorstore: QdrantVectorStore) -> ParentDocumentRetriever:
    """Возвращает ParentDocumentRetriever для индексации документов."""
    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )

def build_retriever(vectorstore: QdrantVectorStore, operator: str, subtopic: str | None = None):
    """Ретривер с fallback: если по подразделу пусто — ищем по всему разделу."""
    must_conditions = [
        models.FieldCondition(
            key="metadata.operator",
            match=models.MatchValue(value=operator),
        )
    ]
    if subtopic:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.h2",
                match=models.MatchValue(value=subtopic),
            )
        )

    base = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={
            "k": 12,
            "filter": models.Filter(must=must_conditions),
        },
    )
    retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base,
    )

    # Fallback: если по подтеме пусто — вернуть ретривер по всему оператору
    if subtopic:
        fallback = ContextualCompressionRetriever(
            base_compressor=reranker,
            base_retriever=ParentDocumentRetriever(
                vectorstore=vectorstore,
                docstore=docstore,
                child_splitter=child_splitter,
                parent_splitter=parent_splitter,
                search_kwargs={
                    "k": 12,
                    "filter": models.Filter(
                        must=[models.FieldCondition(
                            key="metadata.operator",
                            match=models.MatchValue(value=operator),
                        )]
                    ),
                },
            ),
        )
        return _FallbackRetriever(primary=retriever, fallback=fallback)
    return retriever


class _FallbackRetriever:
    """Обёртка: если primary не нашёл документов — пробует fallback."""

    def __init__(self, primary, fallback):
        self.primary = primary
        self.fallback = fallback

    def invoke(self, query, **kwargs):
        docs = self.primary.invoke(query, **kwargs)
        if not docs:
            docs = self.fallback.invoke(query, **kwargs)
        return docs

    async def ainvoke(self, query, **kwargs):
        docs = await self.primary.ainvoke(query, **kwargs)
        if not docs:
            docs = await self.fallback.ainvoke(query, **kwargs)
        return docs