from typing import Optional
from langchain_qdrant import QdrantVectorStore
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from qdrant_client import models
from bot.config import settings

def create_retriever(vectorstore: QdrantVectorStore, category_filter: Optional[str] = None):
    """Создает ретривер с фильтрацией по категории и реранкингом."""
    search_kwargs = {"k": 10}
    if category_filter:
        search_kwargs["filter"] = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.h1",
                    match=models.MatchValue(value=category_filter),
                )
            ]
        )

    base_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    cross_encoder = HuggingFaceCrossEncoder(
    model_name=settings.RERANKER_MODEL,
    model_kwargs={"device": "cuda"}
    )
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=3)

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )