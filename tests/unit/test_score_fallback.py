from unittest.mock import MagicMock, AsyncMock
from langchain_core.documents import Document
from bot.indexer import _ScoreFallbackRetriever


def _docs_with_scores(*scores):
    return [Document(page_content=f"d{i}", metadata={"relevance_score": s}) for i, s in enumerate(scores)]


def _make_retriever(primary_docs, fallback_docs, threshold):
    primary = MagicMock()
    primary.invoke.return_value = primary_docs
    primary.ainvoke = AsyncMock(return_value=primary_docs)

    fallback = MagicMock()
    fallback.invoke.return_value = fallback_docs
    fallback.ainvoke = AsyncMock(return_value=fallback_docs)

    return _ScoreFallbackRetriever(primary, fallback, min_score=threshold)


# --- Тесты синхронного invoke ---

def test_uses_primary_when_score_above_threshold():
    retr = _make_retriever(
        primary_docs=_docs_with_scores(0.85, 0.4),
        fallback_docs=_docs_with_scores(0.1),
        threshold=0.3,
    )
    result = retr.invoke("q")
    assert len(result) == 2
    assert result[0].metadata["relevance_score"] == 0.85
    retr.fallback.invoke.assert_not_called()


def test_triggers_fallback_when_all_below_threshold():
    retr = _make_retriever(
        primary_docs=_docs_with_scores(0.2, 0.1),
        fallback_docs=_docs_with_scores(0.7),
        threshold=0.3,
    )
    result = retr.invoke("q")
    assert result[0].metadata["relevance_score"] == 0.7
    retr.fallback.invoke.assert_called_once()


def test_triggers_fallback_when_primary_empty():
    retr = _make_retriever(
        primary_docs=[],
        fallback_docs=_docs_with_scores(0.7),
        threshold=0.3,
    )
    result = retr.invoke("q")
    assert len(result) == 1
    retr.fallback.invoke.assert_called_once()


def test_does_not_fallback_when_scores_absent():
    """
    Если relevance_score нет (старый CrossEncoderReranker), безопасно
    не запускаем fallback — иначе можно уйти в бесконечный цикл.
    """
    docs_no_score = [Document(page_content="a", metadata={})]
    retr = _make_retriever(
        primary_docs=docs_no_score,
        fallback_docs=_docs_with_scores(0.7),
        threshold=0.3,
    )
    result = retr.invoke("q")
    assert result == docs_no_score
    retr.fallback.invoke.assert_not_called()


def test_boundary_score_equals_threshold_does_not_fallback():
    """0.3 < 0.3 == False → fallback не должен срабатывать."""
    retr = _make_retriever(
        primary_docs=_docs_with_scores(0.3),
        fallback_docs=_docs_with_scores(0.7),
        threshold=0.3,
    )
    retr.invoke("q")
    retr.fallback.invoke.assert_not_called()


# --- Асинхронный invoke ---

async def test_ainvoke_triggers_fallback():
    retr = _make_retriever(
        primary_docs=_docs_with_scores(0.1),
        fallback_docs=_docs_with_scores(0.8),
        threshold=0.3,
    )
    result = await retr.ainvoke("q")
    assert result[0].metadata["relevance_score"] == 0.8
    retr.fallback.ainvoke.assert_called_once()