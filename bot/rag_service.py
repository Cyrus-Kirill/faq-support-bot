from typing import Tuple, List, AsyncIterator
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from bot.indexer import build_retriever
from bot.chain import create_llm_chain
from bot.guards import check_prompt_injection


class RAGService:
    def __init__(self, vectorstore: QdrantVectorStore):
        self.vectorstore = vectorstore
        self.llm_chain = create_llm_chain()

    def _get_retriever(self, operator: str, subtopic: str | None = None):
        # Создает ретривер с фильтром по оператору и (опционально) по подразделу
        return build_retriever(self.vectorstore, operator, subtopic)

    def answer(self, question: str, operator: str, subtopic: str | None = None):
        if check_prompt_injection(question):
            return "Извините, я не могу обработать этот запрос. Пожалуйста, задайте вопрос по услугам и тарифам.", []
        retriever = self._get_retriever(operator, subtopic)
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        response = self.llm_chain.invoke({"context": context, "question": question})
        return response, docs

    async def astream_answer(self, question: str, operator: str, subtopic: str | None = None):
        if check_prompt_injection(question):
            yield "Извините, я не могу обработать этот запрос. Пожалуйста, задайте вопрос по услугам и тарифам."
            return
        retriever = self._get_retriever(operator, subtopic)
        docs = await retriever.ainvoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        async for chunk in self.llm_chain.astream({"context": context, "question": question}):
            yield chunk