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
from langchain_core.documents import Document
from typing import Any, Optional
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_classic.retrievers.document_compressors.base import BaseDocumentCompressor
from pydantic import Field
from sentence_transformers import CrossEncoder

class ScoredReranker(BaseDocumentCompressor):
    """
    Реранкер на базе CrossEncoder, сохраняющий score в metadata['relevance_score'].

    Наследуется от BaseDocumentCompressor — это обязательно, потому что
    ContextualCompressionRetriever валидирует поле base_compressor через pydantic.
    """

    cross_encoder: Any = Field(description="sentence_transformers.CrossEncoder instance")
    top_n: int = Field(default=5, description="How many documents to keep")

    class Config:
        arbitrary_types_allowed = True

    def compress_documents(
        self,
        documents: list[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> list[Document]:
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.cross_encoder.predict(pairs)

        scored: list[Document] = []
        for doc, score in zip(documents, scores):
            scored.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "relevance_score": float(score)},
                )
            )

        scored.sort(key=lambda d: d.metadata["relevance_score"], reverse=True)
        return scored[: self.top_n]

    async def acompress_documents(
        self,
        documents: list[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> list[Document]:
        return self.compress_documents(documents, query, callbacks)

def _detect_reranker_device(preferred: str = "auto") -> str:
    """
    Определяет устройство для реранкера.
    - "auto" → GPU, если доступна, иначе CPU
    - "cuda" / "cpu" → как указано (если CUDA недоступна и указана cuda, откатится в cpu)
    """
    try:
        import torch
        if preferred == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if preferred == "cuda" and not torch.cuda.is_available():
            print("⚠️  CUDA недоступна — реранкер будет работать на CPU")
            return "cpu"
        return preferred
    except Exception:
        return "cpu"
    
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
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.PARENT_CHUNK_SIZE,
    chunk_overlap=settings.PARENT_CHUNK_OVERLAP,
)
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHILD_CHUNK_SIZE,
    chunk_overlap=settings.CHILD_CHUNK_OVERLAP,
)

_reranker_device = _detect_reranker_device(settings.RERANKER_DEVICE)
print(f"🧠 Reranker device: {_reranker_device}")

cross_encoder = CrossEncoder(
    settings.RERANKER_MODEL,
    device=_reranker_device,
    trust_remote_code=settings.RERANKER_TRUST_REMOTE_CODE,
    max_length=512,
)

reranker = ScoredReranker(
    cross_encoder=cross_encoder,
    top_n=settings.RERANKER_TOP_N,
)

def get_indexer(vectorstore: QdrantVectorStore) -> ParentDocumentRetriever:
    """Возвращает ParentDocumentRetriever для индексации документов."""
    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )

def build_retriever(vectorstore: QdrantVectorStore, operator: str, subtopic: str | None = None):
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

    primary = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
            search_kwargs={
                "k": settings.RETRIEVAL_K,
                "filter": models.Filter(must=must_conditions),
            },
        ),
    )

    if not subtopic:
        return primary

    fallback = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
            search_kwargs={
                "k": settings.RETRIEVAL_K,
                "filter": models.Filter(
                    must=[models.FieldCondition(
                        key="metadata.operator",
                        match=models.MatchValue(value=operator),
                    )]
                ),
            },
        ),
    )

    return _ScoreFallbackRetriever(
        primary=primary,
        fallback=fallback,
        min_score=settings.RETRIEVAL_SCORE_THRESHOLD,
    )


class _ScoreFallbackRetriever:
    """
    Обёртка над primary + fallback ретриверами.
    
    Логика:
    - Сначала пробуем primary (с фильтром по subtopic).
    - Если primary вернул пусто — идём в fallback.
    - Если у результатов есть relevance_score, и он ниже порога — идём в fallback.
    - Если score нет (например, старая версия LangChain) — не делаем fallback
      (безопаснее вернуть что есть, чем дважды дёргать базу).
    """

    def __init__(self, primary, fallback, min_score: float = 0.0):
        self.primary = primary
        self.fallback = fallback
        self.min_score = min_score

    @staticmethod
    def _extract_scores(docs) -> list[float]:
        """Достаёт scores из метаданных, если они там есть."""
        scores: list[float] = []
        for d in docs:
            for key in ("relevance_score", "rerank_score", "score"):
                val = d.metadata.get(key)
                if val is not None:
                    try:
                        scores.append(float(val))
                        break
                    except (TypeError, ValueError):
                        pass
        return scores

    def _should_fallback(self, docs) -> bool:
        if not docs:
            return True
        scores = self._extract_scores(docs)
        if not scores:
            # Нет метрик — не можем судить. Не откатываемся.
            return False
        return max(scores) < self.min_score

    def invoke(self, query, **kwargs):
        docs = self.primary.invoke(query, **kwargs)
        if self._should_fallback(docs):
            print(f"🔄 Fallback triggered (best score below {self.min_score})")
            docs = self.fallback.invoke(query, **kwargs)
        return docs

    async def ainvoke(self, query, **kwargs):
        docs = await self.primary.ainvoke(query, **kwargs)
        if self._should_fallback(docs):
            print(f"🔄 Fallback triggered (best score below {self.min_score})")
            docs = await self.fallback.ainvoke(query, **kwargs)
        return docs