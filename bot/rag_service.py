"""High-level RAG service: question → retrieval → LLM answer."""
from __future__ import annotations

import logging
from typing import AsyncIterator, List, Tuple

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from bot.chain import create_llm_chain
from bot.config import settings
from bot.guards import check_prompt_injection, detect_language, get_refusal
from bot.indexer import build_retriever
from bot.loader import get_available_sections

logger = logging.getLogger(__name__)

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
    """Orchestrates retrieval, generation, language detection, footers."""

    def __init__(self, vectorstore: QdrantVectorStore) -> None:
        self.vectorstore = vectorstore
        self.llm_chain = create_llm_chain()
        self.available_sections = get_available_sections()

    def _get_retriever(self, section: str | None, subtopic: str | None = None):
        return build_retriever(self.vectorstore, section, subtopic)

    def _phone(self, section: str | None) -> str:
        return settings.phone_for(section)

    def _detect_sections(self, text: str) -> list[str]:
        if not text:
            return []
        lower = text.lower()
        found: list[str] = []
        for section, keywords in settings.SECTION_KEYWORDS.items():
            if any(kw.lower() in lower for kw in keywords):
                if section not in found:
                    found.append(section)
        for section in self.available_sections:
            if section.lower() in lower and section not in found:
                found.append(section)
        return found

    def _resolve_sections(self, section: str | None, question: str) -> list[str | None]:
        detected = self._detect_sections(question)
        if section:
            sections = [section]
            for s in detected:
                if s != section and s not in sections:
                    sections.append(s)
            return sections
        if detected:
            return detected
        return list(self.available_sections) if self.available_sections else [None]

    def _section_label(self, section: str | None, lang: str = "ru") -> str:
        if section:
            return section.upper()
        return "General answer" if lang == "en" else "Общий ответ"

    def _add_footer(self, text: str, section: str | None, lang: str) -> str:
        phone = self._phone(section)
        if not phone or phone in text:
            return text
        return text + FOOTER_TEMPLATES[lang].format(phone=phone)

    def _build_labeled_context(
        self,
        sections_and_docs: list[tuple[str | None, list[Document]]],
        lang: str = "ru",
    ) -> str:
        """Join chunks from multiple sections, prefixing each with [SECTION]."""
        parts: list[str] = []
        for section, docs in sections_and_docs:
            label = self._section_label(section, lang)
            for doc in docs:
                parts.append(f"[{label}]\n{doc.page_content}")
        return "\n\n".join(parts)
    
    def _multi_section_footer(
        self, sections: list[str | None], lang: str
    ) -> str:
        """Footer listing all section phones for a multi-section answer."""
        phones: list[str] = []
        for sec in sections:
            phone = self._phone(sec)
            if phone:
                phones.append(f"{self._section_label(sec, lang)} — {phone}")
        if not phones:
            return ""
        prefix = "\n\nКонтакты: " if lang == "ru" else "\n\nContacts: "
        return prefix + "; ".join(phones) + "."

    def answer(
        self,
        question: str,
        section: str | None = None,
        subtopic: str | None = None,
    ) -> Tuple[str, List[Document]]:
        """Answer the question; multi-section questions go through one LLM call."""
        lang = detect_language(question)
        sections = self._resolve_sections(section, question)

        if check_prompt_injection(question):
            phone_section = sections[0] if sections else None
            return get_refusal(question, self._phone(phone_section)), []

        if len(sections) == 1:
            return self._answer_single(question, sections[0], subtopic, lang)

        # Multi-section: unified labeled context, single LLM call.
        all_docs: list[Document] = []
        sections_and_docs: list[tuple[str | None, list[Document]]] = []
        for sec in sections:
            retriever = self._get_retriever(sec, None)
            docs = retriever.invoke(question)
            sections_and_docs.append((sec, docs))
            all_docs.extend(docs)

        labeled = self._build_labeled_context(sections_and_docs, lang)
        response = self.llm_chain.invoke(
            {
                "context": labeled,
                "question": question,
                "language": lang,
                "section_name": "multiple",
            }
        )
        phones = [self._phone(s) for s in sections if self._phone(s)]
        if phones and not any(p in response for p in phones):
            response += self._multi_section_footer(sections, lang)
        return response, all_docs

    def _answer_single(
        self,
        question: str,
        section: str | None,
        subtopic: str | None,
        lang: str,
    ) -> Tuple[str, List[Document]]:
        """Synchronous answer for a single section (or all if section is None)."""
        retriever = self._get_retriever(section, subtopic)
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        response = self.llm_chain.invoke(
            {
                "context": context,
                "question": question,
                "language": lang,
                "section_name": self._section_label(section, lang),
            }
        )
        return self._add_footer(response, section, lang), docs

    async def astream_answer(
        self,
        question: str,
        section: str | None = None,
        subtopic: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream an answer; multi-section questions use one unified stream."""
        lang = detect_language(question)
        sections = self._resolve_sections(section, question)

        if check_prompt_injection(question):
            phone_section = sections[0] if sections else None
            yield get_refusal(question, self._phone(phone_section))
            return

        if len(sections) == 1:
            sec = sections[0]
            retriever = self._get_retriever(sec, subtopic)
            docs = await retriever.ainvoke(question)
            context = "\n\n".join(d.page_content for d in docs)
            full = ""
            async for chunk in self.llm_chain.astream(
                {
                    "context": context,
                    "question": question,
                    "language": lang,
                    "section_name": self._section_label(sec),
                }
            ):
                full += chunk
                yield chunk
            phone = self._phone(sec)
            if phone and phone not in full:
                yield FOOTER_TEMPLATES[lang].format(phone=phone)
            return

        # Multi-section: fetch all, label, one stream.
        sections_and_docs: list[tuple[str | None, list[Document]]] = []
        for sec in sections:
            retriever = self._get_retriever(sec, None)
            docs = await retriever.ainvoke(question)
            sections_and_docs.append((sec, docs))

        labeled = self._build_labeled_context(sections_and_docs, lang)
        full = ""
        async for chunk in self.llm_chain.astream(
            {
                "context": labeled,
                "question": question,
                "language": lang,
                "section_name": "multiple",
            }
        ):
            full += chunk
            yield chunk
        phones = [self._phone(s) for s in sections if self._phone(s)]
        if phones and not any(p in full for p in phones):
            yield self._multi_section_footer(sections, lang)