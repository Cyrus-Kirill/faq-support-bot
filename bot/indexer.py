"""Qdrant indexer, parent-child retrievers, custom reranker, and score fallback."""
from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever,
)
from langchain_classic.retrievers.document_compressors.base import (
    BaseDocumentCompressor,
)
from langchain_classic.retrievers.parent_document_retriever import (
    ParentDocumentRetriever,
)
from langchain_classic.storage import LocalFileStore, create_kv_docstore
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import CrossEncoder

from bot.config import settings
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)


class ScoredReranker(BaseDocumentCompressor):
    """Cross-encoder reranker that stores relevance scores in metadata.

    Subclasses :class:`BaseDocumentCompressor` so that
    :class:`ContextualCompressionRetriever` accepts it as ``base_compressor``
    under pydantic validation.

    Produced documents carry ``metadata["relevance_score"]`` — a float in the
    model's native range (``[0, 1]`` for Jina, logits for BGE). The score is
    used by :class:`_ScoreFallbackRetriever` to decide whether retrieval
    should widen to a broader scope.
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    cross_encoder: Any = Field(description="sentence_transformers.CrossEncoder")
    top_n: int = Field(default=5, description="Maximum number of documents to keep")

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

        scored = [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "relevance_score": float(score)},
            )
            for doc, score in zip(documents, scores)
        ]
        scored.sort(key=lambda d: d.metadata["relevance_score"], reverse=True)
        return scored[: self.top_n]

    async def acompress_documents(
        self,
        documents: list[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> list[Document]:
        # predict() is CPU/GPU-bound, not I/O-bound; delegating to the sync
        # path avoids unnecessary thread gymnastics.
        return self.compress_documents(documents, query, callbacks)


def _detect_reranker_device(preferred: str = "auto") -> str:
    """Resolve the torch device string for the reranker.

    ``"auto"`` picks CUDA when available, else CPU. Explicit ``"cuda"`` on a
    CPU-only machine falls back to CPU with a log warning instead of crashing.
    """
    try:
        import torch
    except Exception:
        return "cpu"

    if preferred == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preferred == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; using CPU for reranker.")
        return "cpu"
    return preferred


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a HuggingFace embeddings client for the configured model."""
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)


def build_vectorstore(
    collection_name: str = settings.QDRANT_COLLECTION,
) -> QdrantVectorStore:
    """Return a Qdrant vector store, creating the collection if needed.

    Also creates a payload index on ``metadata.section`` so section filters
    are O(log n) rather than a full scan.
    """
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
            field_name="metadata.section",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception:
        # Index already exists — idempotent by design.
        pass

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# --- Module-level parent-child resources (created once per process) ---
_fs = LocalFileStore("./parent_docs")
_docstore = create_kv_docstore(_fs)
_parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.PARENT_CHUNK_SIZE,
    chunk_overlap=settings.PARENT_CHUNK_OVERLAP,
)
_child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHILD_CHUNK_SIZE,
    chunk_overlap=settings.CHILD_CHUNK_OVERLAP,
)

_reranker_device = _detect_reranker_device(settings.RERANKER_DEVICE)
logger.info("Reranker device: %s", _reranker_device)

_cross_encoder = CrossEncoder(
    settings.RERANKER_MODEL,
    device=_reranker_device,
    trust_remote_code=settings.RERANKER_TRUST_REMOTE_CODE,
    max_length=512,
)
_reranker = ScoredReranker(
    cross_encoder=_cross_encoder,
    top_n=settings.RERANKER_TOP_N,
)


def get_indexer(vectorstore: QdrantVectorStore) -> ParentDocumentRetriever:
    """Return a ParentDocumentRetriever suitable for initial indexing."""
    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=_docstore,
        child_splitter=_child_splitter,
        parent_splitter=_parent_splitter,
    )


def _make_pdr(
    vectorstore: QdrantVectorStore,
    section: str | None,
    subtopic: str | None,
) -> ParentDocumentRetriever:
    """Build a ParentDocumentRetriever with optional section/subtopic filters.

    When both ``section`` and ``subtopic`` are ``None`` no Qdrant filter is
    applied — the retriever searches across every section.
    """
    must = []
    if section:
        must.append(
            models.FieldCondition(
                key="metadata.section",
                match=models.MatchValue(value=section),
            )
        )
    if subtopic:
        must.append(
            models.FieldCondition(
                key="metadata.h2",
                match=models.MatchValue(value=subtopic),
            )
        )

    search_kwargs: dict = {"k": settings.RETRIEVAL_K}
    if must:
        search_kwargs["filter"] = models.Filter(must=must)

    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=_docstore,
        child_splitter=_child_splitter,
        parent_splitter=_parent_splitter,
        search_kwargs=search_kwargs,
    )


def build_retriever(
    vectorstore: QdrantVectorStore,
    section: str | None = None,
    subtopic: str | None = None,
):
    """Build a retriever for the given section/subtopic.

    * If ``section`` is ``None``: no section filter — search all sections.
    * If ``subtopic`` is given: primary is scoped to (section, subtopic).
      Fallback to the section-only retriever is attached only when both
      ``section`` and ``subtopic`` are present (otherwise there is no narrower
      scope to fall back from).
    """
    primary = ContextualCompressionRetriever(
        base_compressor=_reranker,
        base_retriever=_make_pdr(vectorstore, section, subtopic),
    )
    if not subtopic or not section:
        return primary

    fallback = ContextualCompressionRetriever(
        base_compressor=_reranker,
        base_retriever=_make_pdr(vectorstore, section, None),
    )
    return _ScoreFallbackRetriever(
        primary=primary,
        fallback=fallback,
        min_score=settings.RETRIEVAL_SCORE_THRESHOLD,
    )


class _ScoreFallbackRetriever:
    """Retriever wrapper that falls back when relevance scores are too low.

    Behaviour:
      * Try the primary retriever first.
      * Fall back when primary returns nothing.
      * Fall back when every primary result has ``relevance_score`` below
        ``min_score``.
      * When scores are absent (older rerankers), do **not** fall back —
        returning something is safer than triggering a second retrieval.
    """

    def __init__(self, primary, fallback, min_score: float = 0.0):
        self.primary = primary
        self.fallback = fallback
        self.min_score = min_score

    @staticmethod
    def _extract_scores(docs: list[Document]) -> list[float]:
        scores: list[float] = []
        for d in docs:
            for key in ("relevance_score", "rerank_score", "score"):
                val = d.metadata.get(key)
                if val is not None:
                    try:
                        scores.append(float(val))
                        break
                    except (TypeError, ValueError):
                        continue
        return scores

    def _should_fallback(self, docs: list[Document]) -> bool:
        if not docs:
            return True
        scores = self._extract_scores(docs)
        if not scores:
            return False
        return max(scores) < self.min_score

    def invoke(self, query, **kwargs):
        docs = self.primary.invoke(query, **kwargs)
        if self._should_fallback(docs):
            logger.info("Fallback triggered (best score below %s)", self.min_score)
            docs = self.fallback.invoke(query, **kwargs)
        return docs

    async def ainvoke(self, query, **kwargs):
        docs = await self.primary.ainvoke(query, **kwargs)
        if self._should_fallback(docs):
            logger.info("Fallback triggered (best score below %s)", self.min_score)
            docs = await self.fallback.ainvoke(query, **kwargs)
        return docs