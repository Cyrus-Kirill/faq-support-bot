from typing import Tuple, List, AsyncIterator
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from bot.indexer import build_retriever
from bot.chain import create_llm_chain
from bot.guards import check_prompt_injection
from bot.guards import check_prompt_injection, detect_language, get_refusal

SUPPORT_PHONES = {
    "a1": "150",
    "mts": "0890",
    "life": "909",
}

FOOTER = {
    "ru": "\n\nДля уточнения деталей свяжитесь с оператором поддержки по номеру {phone}.",
    "en": "\n\nFor more details, please contact the support operator at {phone}.",
}

class RAGService:
    def __init__(self, vectorstore: QdrantVectorStore):
        self.vectorstore = vectorstore
        self.llm_chain = create_llm_chain()

    def _get_retriever(self, operator: str, subtopic: str | None = None):
        # Создает ретривер с фильтром по оператору и (опционально) по подразделу
        return build_retriever(self.vectorstore, operator, subtopic)

    def _phone(self, operator: str) -> str:
        return SUPPORT_PHONES.get((operator or "").lower(), "150")

    def _add_footer(self, text: str, operator: str, lang: str) -> str:
        phone = self._phone(operator)
        if phone in text:
            return text
        return text + FOOTER[lang].format(phone=phone)

    def answer(
        self,
        question: str,
        operator: str,
        subtopic: str | None = None,
    ) -> Tuple[str, List[Document]]:
        """Синхронный ответ (для Streamlit)."""
        lang = detect_language(question)
        if check_prompt_injection(question):
            return get_refusal(question, self._phone(operator)), []

        retriever = self._get_retriever(operator, subtopic)
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        response = self.llm_chain.invoke({
            "context": context,
            "question": question,
            "language": lang,
        })
        response = self._add_footer(response, operator, lang)
        return response, docs

    async def astream_answer(
        self,
        question: str,
        operator: str,
        subtopic: str | None = None,
    ) -> AsyncIterator[str]:
        """Асинхронный стриминг (для Telegram)."""
        lang = detect_language(question)
        if check_prompt_injection(question):
            yield get_refusal(question, self._phone(operator))
            return

        retriever = self._get_retriever(operator, subtopic)
        docs = await retriever.ainvoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        full = ""
        async for chunk in self.llm_chain.astream({
            "context": context,
            "question": question,
            "language": lang,
        }):
            full += chunk
            yield chunk

        # Если LLM не вставила номер — добавляем в конце
        phone = self._phone(operator)
        if phone not in full:
            yield FOOTER[lang].format(phone=phone)