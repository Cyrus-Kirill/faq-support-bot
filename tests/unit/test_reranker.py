from unittest.mock import MagicMock
import numpy as np
from langchain_core.documents import Document
from bot.indexer import ScoredReranker


def _make_reranker(scores):
    """CrossEncoder-мок, возвращающий заданные scores."""
    ce = MagicMock()
    ce.predict.return_value = np.array(scores)
    return ScoredReranker(cross_encoder=ce, top_n=2)


def test_scores_are_written_to_metadata():
    docs = [Document(page_content="a"), Document(page_content="b")]
    reranker = _make_reranker([0.9, 0.4])

    result = reranker.compress_documents(docs, query="test")
    assert len(result) == 2
    assert result[0].metadata["relevance_score"] == 0.9
    assert result[1].metadata["relevance_score"] == 0.4


def test_documents_are_sorted_descending():
    docs = [Document(page_content="low"), Document(page_content="high")]
    reranker = _make_reranker([0.1, 0.95])

    result = reranker.compress_documents(docs, query="test")
    assert result[0].page_content == "high"
    assert result[1].page_content == "low"


def test_top_n_limits_results():
    docs = [Document(page_content=str(i)) for i in range(5)]
    reranker = _make_reranker([0.5, 0.7, 0.2, 0.9, 0.3])

    result = reranker.compress_documents(docs, query="test")
    assert len(result) == 2
    assert [d.metadata["relevance_score"] for d in result] == [0.9, 0.7]


def test_empty_documents_returns_empty():
    reranker = _make_reranker([])
    assert reranker.compress_documents([], query="test") == []