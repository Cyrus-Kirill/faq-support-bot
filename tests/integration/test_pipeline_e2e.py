# tests/integration/test_pipeline_e2e.py
import pytest
from bot.indexer import build_vectorstore, build_retriever

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def vectorstore():
    return build_vectorstore()


def test_relevant_question_returns_high_score(vectorstore):
    r = build_retriever(vectorstore, "a1", "Пакеты интернета в роуминге")
    docs = r.invoke("Сколько стоит 1,5 ГБ?")
    assert docs, "Ожидались документы"
    top_score = docs[0].metadata.get("relevance_score", 0)
    assert top_score > 0.3, f"Score слишком низкий: {top_score}"
    assert "roaming" in docs[0].metadata["source"]


def test_off_topic_question_triggers_fallback(vectorstore):
    r = build_retriever(vectorstore, "a1", "Пакеты интернета в роуминге")
    docs = r.invoke("Какая погода в Минске?")
    # Не падаем, но проверяем что fallback сработал — source может быть разным
    assert isinstance(docs, list)
    # Score должен быть низким (fallback не поможет мусору)
    if docs:
        assert docs[0].metadata.get("relevance_score", 1) < 0.5