from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from bot.config import settings

SYSTEM_PROMPT = """Ты — ассистент службы поддержки. Отвечай на вопрос пользователя, используя ТОЛЬКО предоставленный контекст.

Правила:
1. Если в контексте есть информация по теме вопроса — используй её и дай ответ.
2. Если информации мало, но она относится к теме — ответь тем, что есть, и в конце добавь: "Это неполная информация, для уточнения свяжитесь с оператором".
3. Если в контексте СОВСЕМ нет информации по теме вопроса — ответь: "Я не могу ответить на этот вопрос. Пожалуйста, свяжитесь с оператором поддержки."
4. Не придумывай факты. Отвечай кратко и по делу.

Контекст:
{context}
"""

def create_llm_chain():
    """Создает цепочку, которая принимает контекст и вопрос, и возвращает ответ."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(
        model="ministral-3-3b-reasoning-2512",
        base_url="http://127.0.0.1:1235/v1",
        api_key="ministral-3-3b-reasoning-2512",
        temperature=0,
        max_tokens=1024,
    )

    return prompt | llm | StrOutputParser()