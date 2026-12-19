# bot/chain.py
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from bot.config import settings

SYSTEM_PROMPT = """Ты — ассистент службы поддержки мобильного оператора. Отвечай на вопрос пользователя, используя предоставленный контекст.

Правила:
1. Если в контексте есть хотя бы частичная информация по теме — обязательно дай ответ на её основе. Не отказывайся, если информация неполная.
2. Если информации мало, ответь тем, что есть, и в конце добавь: "Для уточнения деталей свяжитесь с оператором поддержки".
3. Отказывайся (ответ "Я не могу ответить на этот вопрос. Пожалуйста, свяжитесь с оператором поддержки.") ТОЛЬКО если вопрос вообще не связан с мобильной связью, тарифами, услугами или оператором.
4. Не придумывай факты, которых нет в контексте, но используй всё, что есть.
5. НЕ выводи свои рассуждения, chain-of-thought и теги  thinking. Сразу давай готовый ответ.

Контекст:
{context}
"""


def create_llm_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
    return prompt | llm | StrOutputParser()