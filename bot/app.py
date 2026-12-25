"""Streamlit UI for the FAQ bot."""
from __future__ import annotations

import json
import os
from datetime import datetime

import streamlit as st
from qdrant_client import QdrantClient

from bot.config import settings
from bot.indexer import build_vectorstore, get_indexer
from bot.loader import get_available_sections, get_subtopics, load_markdown_files
from bot.rag_service import RAGService
from bot.splitter import build_chunks

st.set_page_config(page_title="FAQ-бот", page_icon="🤖")


@st.cache_resource
def setup_rag_pipeline():
    """Build (or reuse) the vector store; return both store and chunks."""
    docs = load_markdown_files()
    structured = build_chunks(docs)
    vectorstore = build_vectorstore()
    indexer = get_indexer(vectorstore)

    client = QdrantClient(url=settings.QDRANT_URL)
    try:
        count = client.count(settings.QDRANT_COLLECTION).count
    except Exception:
        count = 0

    if count == 0:
        indexer.add_documents(structured)

    return vectorstore, structured


vectorstore, structured = setup_rag_pipeline()
rag = RAGService(vectorstore)

available_sections = get_available_sections()
SECTION_NAMES = {s: s.upper() for s in available_sections}
ALL_SECTIONS_LABEL = "Все разделы"
ALL_TOPICS_LABEL = "Все темы"

# --- Session state ---
if "section" not in st.session_state:
    st.session_state.section = None
if "subtopic" not in st.session_state:
    st.session_state.subtopic = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if st.session_state.is_generating and st.session_state.pending_question is None:
    st.session_state.is_generating = False
    st.warning("Предыдущая генерация была прервана. Задайте вопрос ещё раз.")

# --- Sidebar: optional section / subtopic filters ---
with st.sidebar:
    st.header("Настройки")

    # Section selector (None = all sections)
    section_options = [ALL_SECTIONS_LABEL] + [SECTION_NAMES[s] for s in available_sections]
    if st.session_state.section is None:
        section_index = 0
    else:
        section_index = section_options.index(SECTION_NAMES[st.session_state.section])

    section_display = st.selectbox(
        "Раздел:",
        section_options,
        index=section_index,
        key="section_select",
    )

    if section_display == ALL_SECTIONS_LABEL:
        new_section = None
    else:
        new_section = next(
            s for s in available_sections if SECTION_NAMES[s] == section_display
        )

    if new_section != st.session_state.section:
        st.session_state.section = new_section
        st.session_state.subtopic = None

    # Subtopic selector: only when a section is chosen
    if st.session_state.section:
        subtopics = get_subtopics(structured, st.session_state.section)
        if subtopics:
            topic_options = [ALL_TOPICS_LABEL] + subtopics
            if st.session_state.subtopic and st.session_state.subtopic in subtopics:
                topic_index = topic_options.index(st.session_state.subtopic)
            else:
                topic_index = 0

            topic_display = st.selectbox(
                "Тема:",
                topic_options,
                index=topic_index,
                key="subtopic_select",
            )

            if topic_display == ALL_TOPICS_LABEL:
                st.session_state.subtopic = None
            else:
                st.session_state.subtopic = topic_display
        else:
            st.session_state.subtopic = None

    st.divider()
    if st.button("Очистить чат"):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Если раздел не выбран, поиск идёт по всем разделам. "
        "Ключевые слова (например, «A1», «МТС», «life») определяются автоматически."
    )

# --- Header ---
if st.session_state.section:
    st.title(f"🤖 FAQ-бот {SECTION_NAMES[st.session_state.section]}")
else:
    st.title("🤖 FAQ-бот службы поддержки")

# --- Subtopic preview ---
if st.session_state.section and st.session_state.subtopic:
    subtopic_chunks = [
        c
        for c in structured
        if c.metadata.get("section") == st.session_state.section
        and c.metadata.get("h2") == st.session_state.subtopic
    ]
    full_text = "\n\n".join(c.page_content for c in subtopic_chunks)
    if full_text:
        with st.expander(
            f"📄 Информация по теме: {st.session_state.subtopic}",
            expanded=True,
        ):
            st.markdown(full_text)
    else:
        st.warning("По этой теме пока нет сохранённого текста.")
    st.divider()


def log_feedback(message: dict, rating: str) -> None:
    """Append one feedback entry to ``logs/feedback.jsonl``."""
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "section": st.session_state.section or "",
        "subtopic": st.session_state.subtopic or "",
        "question": message.get("question", ""),
        "answer": message["content"],
        "rating": rating,
        "sources": [d.metadata.get("source", "") for d in message.get("docs", [])],
    }
    with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --- Chat history ---
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            col1, col2, _ = st.columns([1, 1, 8])
            with col1:
                if st.button("👍", key=f"up_{idx}", disabled=st.session_state.is_generating):
                    log_feedback(message, "positive")
                    st.toast("Спасибо!")
            with col2:
                if st.button("👎", key=f"down_{idx}", disabled=st.session_state.is_generating):
                    log_feedback(message, "negative")
                    st.toast("Спасибо, учтём.")

# --- Blocking generation ---
if st.session_state.pending_question and st.session_state.is_generating:
    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ..."):
            try:
                response, docs = rag.answer(
                    st.session_state.pending_question,
                    st.session_state.section,
                    st.session_state.subtopic,
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response,
                        "question": st.session_state.pending_question,
                        "docs": docs,
                    }
                )
            finally:
                st.session_state.is_generating = False
                st.session_state.pending_question = None
    st.rerun()

# --- Input ---
if prompt := st.chat_input(
    "Задайте ваш вопрос...",
    disabled=st.session_state.is_generating,
):
    st.session_state.pending_question = prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.is_generating = True
    st.rerun()