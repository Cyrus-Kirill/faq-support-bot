from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

SYSTEM_PROMPT = """Ты — ассистент службы поддержки мобильного оператора. Отвечай на вопрос пользователя, используя предоставленный контекст.

Правила:
1. Если в контексте есть хотя бы частичная информация по теме — обязательно дай ответ на её основе. Не отказывайся, если информация неполная.
2. Если информации мало, ответь тем, что есть, и в конце добавь: "Для уточнения деталей свяжитесь с оператором поддержки".
3. Отказывайся (ответ "Я не могу ответить на этот вопрос. Пожалуйста, свяжитесь с оператором поддержки.") ТОЛЬКО если вопрос вообще не связан с локальной информацией.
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
        model="ministral-3-3b-reasoning-2512",
        base_url="http://127.0.0.1:1234/v1",
        api_key="ministral-3-3b-reasoning-2512",
        temperature=0,
        max_tokens=512,
    )
    return prompt | llm | StrOutputParser()