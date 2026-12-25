"""LLM chain factory with multi-section-aware system prompt."""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from bot.config import settings

SYSTEM_PROMPT = """Ты — ассистент службы поддержки. Отвечай на вопрос пользователя, используя ТОЛЬКО предоставленный контекст.

Контекст состоит из фрагментов, помеченных меткой раздела в квадратных скобках, например [A1] или [MTS]. Если вопрос охватывает несколько разделов (сравнение, отличия, «vs»), сравни данные из разных разделов и ссылайся на каждый раздел явно.

Правила:
1. Если в контексте есть данные из одного раздела — отвечай по нему.
2. Если в контексте есть данные из нескольких разделов — используй каждый, и для сравнительных вопросов (compare / vs / отличия / разница) явно покажи сходства и различия.
3. Если в контексте нет нужной информации — вежливо откажись.
4. Не придумывай факты, которых нет в контексте.
5. Не выводи рассуждения и теги  thinking. Сразу давай готовый ответ.
6. Отвечай на языке вопроса (detected: {language}).

Контекст:
{context}
"""


def create_llm_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
    return prompt | llm | StrOutputParser()