"""High-level RAG service: question → retrieval → LLM answer."""
from __future__ import annotations

from typing import AsyncIterator, List, Tuple

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from bot.chain import create_llm_chain
from bot.config import settings
from bot.guards import check_prompt_injection, detect_language, get_refusal
from bot.indexer import build_retriever

# Templates appended to answers when the LLM omitted the contact phone.
FOOTER_TEMPLATES: dict[str, str] = {
    "ru": (
        "\n\nДля уточнения деталей свяжитесь с оператором поддержки "
        "по номеру {phone}."
    ),
    "en": (
        "\n\nFor more details, please contact the support operator "
        "at {phone}."
    ),
}


class RAGService:
    """Orchestrates retrieval, generation, language detection, and footers."""

    def __init__(self, vectorstore: QdrantVectorStore) -> None:
        self.vectorstore = vectorstore
        self.llm_chain = create_llm_chain()

    def _get_retriever(self, section: str, subtopic: str | None = None):
        return build_retriever(self.vectorstore, section, subtopic)

    def _phone(self, section: str) -> str:
        return settings.phone_for(section)

    def _add_footer(self, text: str, section: str, lang: str) -> str:
        phone = self._phone(section)
        if not phone or phone in text:
            return text
        return text + FOOTER_TEMPLATES[lang].format(phone=phone)

    def answer(
        self,
        question: str,
        section: str,
        subtopic: str | None = None,
    ) -> Tuple[str, List[Document]]:
        """Return a synchronous answer and the documents used to build it.

        Args:
            question: User question (any language).
            section: Section name as stored in ``metadata["section"]``.
            subtopic: Optional ``h2`` heading for narrower retrieval.

        Returns:
            ``(answer_text, retrieved_documents)``. On blocked input the
            document list is empty and the text is a localized refusal.
        """
        lang = detect_language(question)
        if check_prompt_injection(question):
            return get_refusal(question, self._phone(section)), []

        retriever = self._get_retriever(section, subtopic)
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        response = self.llm_chain.invoke(
            {"context": context, "question": question, "language": lang}
        )
        response = self._add_footer(response, section, lang)
        return response, docs

    async def astream_answer(
        self,
        question: str,
        section: str,
        subtopic: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield answer tokens as they are produced.

        Includes the localized refusal (single chunk) for blocked input, and
        appends a contact footer chunk if the LLM omitted the phone number.
        """
        lang = detect_language(question)
        if check_prompt_injection(question):
            yield get_refusal(question, self._phone(section))
            return

        retriever = self._get_retriever(section, subtopic)
        docs = await retriever.ainvoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        full = ""
        async for chunk in self.llm_chain.astream(
            {"context": context, "question": question, "language": lang}
        ):
            full += chunk
            yield chunk

        phone = self._phone(section)
        if phone and phone not in full:
            yield FOOTER_TEMPLATES[lang].format(phone=phone)