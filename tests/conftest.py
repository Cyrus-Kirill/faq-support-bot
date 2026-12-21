# tests/conftest.py
import pytest
from unittest.mock import MagicMock, AsyncMock
from langchain_core.documents import Document
import sys
from pathlib import Path

_root = Path(__file__).parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

@pytest.fixture
def sample_docs():
    """Два минимальных Document для проверки метаданных."""
    return [
        Document(
            page_content="## Пакеты интернета в роуминге\n- 1,5 ГБ: 69,50 BYN\n- 3 ГБ: 109,50 BYN",
            metadata={"source": "data/a1/roaming.md", "operator": "a1", "h2": "Пакеты интернета в роуминге"},
        ),
        Document(
            page_content="## Техническая поддержка\nТелефон 150, работает круглосуточно.",
            metadata={"source": "data/a1/loyalty-and-support.md", "operator": "a1", "h2": "Техническая поддержка"},
        ),
    ]


@pytest.fixture
def scored_docs():
    """Documents с уже заполненными relevance_score — для тестов fallback."""
    return [
        Document(page_content="relevant", metadata={"relevance_score": 0.85, "source": "roaming.md"}),
        Document(page_content="borderline", metadata={"relevance_score": 0.32, "source": "roaming.md"}),
        Document(page_content="junk", metadata={"relevance_score": 0.05, "source": "roaming.md"}),
    ]


@pytest.fixture
def mock_retriever():
    """Ретривер, который возвращает sample_docs."""
    r = MagicMock()
    r.invoke.return_value = [
        Document(page_content="Пакет 1,5 ГБ: 69,50 BYN", metadata={"source": "roaming.md"})
    ]
    r.ainvoke = AsyncMock(return_value=r.invoke.return_value)
    return r


@pytest.fixture
def mock_llm_chain():
    """Цепочка LLM, которая возвращает фиксированный ответ и стримит по чанкам."""
    chain = MagicMock()
    chain.invoke.return_value = "Пакет 1,5 ГБ стоит 69,50 BYN."

    async def _astream(_input):
        yield "Пакет 1,5 ГБ"
        yield " стоит 69,50 BYN."

    chain.astream = _astream
    return chain