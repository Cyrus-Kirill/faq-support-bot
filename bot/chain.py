"""LLM chain factory for OpenAI-compatible chat endpoints (e.g. LM Studio)."""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from bot.config import settings

SYSTEM_PROMPT = """Ты — ассистент службы поддержки мобильного оператора. Отвечай на вопрос пользователя, используя ТОЛЬКО предоставленный контекст.

Правила:
1. Если в контексте есть хотя бы частичная информация по теме — обязательно дай ответ на её основе. Не отказывайся, если информация неполная.
2. Если в контексте СОВСЕМ нет информации по теме (вопрос не про мобильную связь, тарифы, услуги или оператора) — вежливо откажись.
3. Не придумывай факты, которых нет в контексте, но используй всё, что есть.
4. НЕ выводи рассуждения, chain-of-thought и теги  thinking. Сразу давай готовый ответ.
5. Answer in the same language as the user's question (detected: {language}). English question → English answer. Russian question → Russian answer.

Контекст:
{context}
"""


def create_llm_chain():
    """Return a runnable that maps ``{context, question, language}`` to a string."""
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