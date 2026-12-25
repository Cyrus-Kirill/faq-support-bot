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
    """Build (or reuse) the vector store and return both store and chunks."""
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

# Recover from an interrupted run (e.g. page reload during generation).
if st.session_state.is_generating and st.session_state.pending_question is None:
    st.session_state.is_generating = False
    st.warning("Предыдущая генерация была прервана. Задайте вопрос ещё раз.")

# --- Section picker ---
if st.session_state.section is None:
    st.title("🤖 FAQ-бот службы поддержки")
    st.subheader("Выберите раздел")

    cols = st.columns(len(available_sections))
    for col, section in zip(cols, available_sections):
        with col:
            if st.button(
                SECTION_NAMES[section],
                use_container_width=True,
                key=f"sec_{section}",
            ):
                st.session_state.section = section
                st.session_state.subtopic = None
                st.session_state.messages = []
                st.rerun()
    st.stop()

# --- Main screen ---
section = st.session_state.section
display_name = SECTION_NAMES[section]
st.title(f"🤖 FAQ-бот {display_name}")

subtopics = get_subtopics(structured, section)

# Reset the selected topic when the section changes.
if st.session_state.get("_last_section") != section:
    st.session_state._last_section = section
    st.session_state.subtopic = None
    st.session_state.subtopic_select = "Все темы"

if "subtopic_select" not in st.session_state:
    st.session_state.subtopic_select = st.session_state.subtopic or "Все темы"


def _on_subtopic_change():
    value = st.session_state.subtopic_select
    st.session_state.subtopic = None if value == "Все темы" else value


with st.sidebar:
    st.header("Настройки")
    st.write(f"Раздел: **{SECTION_NAMES[section]}**")

    st.selectbox(
        "Тема:",
        ["Все темы"] + subtopics,
        key="subtopic_select",
        on_change=_on_subtopic_change,
    )

    if st.button("← Сменить раздел"):
        # Do not touch subtopic_select here: the widget has already been
        # created in this run. Reset happens on the next section change via
        # the _last_section guard above.
        st.session_state.section = None
        st.session_state.subtopic = None
        st.session_state._last_section = None
        st.session_state.messages = []
        st.rerun()

# --- Subtopic text preview ---
if st.session_state.subtopic:
    subtopic_chunks = [
        c
        for c in structured
        if c.metadata.get("section") == section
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
        "section": section,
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
                if st.button(
                    "👍",
                    key=f"up_{idx}",
                    disabled=st.session_state.is_generating,
                ):
                    log_feedback(message, "positive")
                    st.toast("Спасибо!")
            with col2:
                if st.button(
                    "👎",
                    key=f"down_{idx}",
                    disabled=st.session_state.is_generating,
                ):
                    log_feedback(message, "negative")
                    st.toast("Спасибо, учтём.")

# --- Blocking generation ---
if st.session_state.pending_question and st.session_state.is_generating:
    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ..."):
            try:
                response, docs = rag.answer(
                    st.session_state.pending_question,
                    section,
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
    # Re-render history with active buttons and the freshly added answer.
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