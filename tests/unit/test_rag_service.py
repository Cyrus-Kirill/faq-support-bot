"""Tests for RAGService answer and astream_answer."""
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document

from bot.rag_service import RAGService


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        Document(page_content="Роуминг 1,5 ГБ: 69,50 BYN", metadata={"source": "roaming.md"})
    ]
    retriever.ainvoke = AsyncMock(return_value=retriever.invoke.return_value)
    return retriever


@pytest.fixture
def mock_llm_chain():
    chain = MagicMock()
    chain.invoke.return_value = "Пакет 1,5 ГБ стоит 69,50 BYN."

    async def _astream(_input):
        yield "Пакет 1,5 ГБ"
        yield " стоит 69,50 BYN."

    chain.astream = _astream
    return chain


@pytest.fixture
def rag(monkeypatch, mock_retriever, mock_llm_chain):
    monkeypatch.setattr("bot.rag_service.create_llm_chain", lambda: mock_llm_chain)
    svc = RAGService(vectorstore=MagicMock())
    monkeypatch.setattr(svc, "_get_retriever", lambda *a, **kw: mock_retriever)
    return svc


def test_answer_returns_text_and_docs(rag):
    response, docs = rag.answer("Сколько стоит 1,5 ГБ?", section="a1", subtopic="Роуминг")
    assert response.startswith("Пакет 1,5 ГБ стоит 69,50 BYN.")
    assert docs[0].metadata["source"] == "roaming.md"


async def test_astream_yields_chunks(rag):
    chunks = [
        c async for c in rag.astream_answer("Сколько стоит 1,5 ГБ?", "a1", "Роуминг")
    ]
    assert chunks[:2] == ["Пакет 1,5 ГБ", " стоит 69,50 BYN."]