import json
import os
from datetime import datetime

import streamlit as st
from qdrant_client import QdrantClient

from bot.config import settings
from bot.loader import load_markdown_files, get_available_operators, get_subtopics
from bot.splitter import build_chunks
from bot.indexer import build_vectorstore, get_indexer
from bot.rag_service import RAGService


st.set_page_config(page_title="FAQ-бот", page_icon="🤖")

# --- Инициализация пайплайна (кэшируется) ---
@st.cache_resource
def setup_rag_pipeline():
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
        print(f"📥 Индексирую {len(structured)} секций...")
        indexer.add_documents(structured)
        print("✅ Индексация завершена.")

    return vectorstore, structured


vectorstore, structured = setup_rag_pipeline()
rag = RAGService(vectorstore)

available_operators = get_available_operators()
OPERATOR_NAMES = {op: op.upper() for op in available_operators}

# --- Инициализация состояния ---
if "operator" not in st.session_state:
    st.session_state.operator = None
if "subtopic" not in st.session_state:
    st.session_state.subtopic = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Экран выбора раздела ---
if st.session_state.operator is None:
    st.title("🤖 FAQ-бот службы поддержки")
    st.subheader("Выберите раздел")

    cols = st.columns(len(available_operators))
    for col, op in zip(cols, available_operators):
        with col:
            if st.button(OPERATOR_NAMES[op], use_container_width=True, key=f"op_{op}"):
                st.session_state.operator = op
                st.session_state.subtopic = None
                st.session_state.messages = []
                st.rerun()
    st.stop()

# --- Основной экран ---
operator = st.session_state.operator
display_name = OPERATOR_NAMES[operator]
st.title(f"🤖 FAQ-бот {display_name}")

# Получаем список подразделов для выбранного раздела
subtopics = get_subtopics(structured, operator)

with st.sidebar:
    st.header("Настройки")
    st.write(f"Раздел: **{display_name}**")

    # Выбор темы (подраздела)
    subtopic_options = ["Все темы"] + subtopics
    current_index = 0
    if st.session_state.subtopic in subtopics:
        current_index = subtopics.index(st.session_state.subtopic) + 1

    selected = st.selectbox(
        "Тема:",
        subtopic_options,
        index=current_index,
        key="subtopic_select",
    )
    # "Все темы" => None для фильтра
    st.session_state.subtopic = None if selected == "Все темы" else selected

    if st.button("← Сменить раздел"):
        st.session_state.operator = None
        st.session_state.subtopic = None
        st.session_state.messages = []
        st.rerun()

# --- 📄 БЛОК ОТОБРАЖЕНИЯ ТЕКСТА ПОДРАЗДЕЛА ---
if st.session_state.subtopic:
    # Собираем все чанки, относящиеся к выбранному подразделу
    subtopic_chunks = [
        c for c in structured
        if c.metadata.get("operator") == operator 
        and c.metadata.get("h2") == st.session_state.subtopic
    ]
    full_text = "\n\n".join(c.page_content for c in subtopic_chunks)
    
    if full_text:
        with st.expander(f"📄 Информация по теме: {st.session_state.subtopic}", expanded=True):
            st.markdown(full_text)
    else:
        st.warning("По этой теме пока нет сохранённого текста.")

st.divider() # Визуальное разделение текста и чата


def log_feedback(message, rating):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "operator": operator,
        "subtopic": st.session_state.subtopic or "",
        "question": message.get("question", ""),
        "answer": message["content"],
        "rating": rating,
        "sources": [d.metadata.get("source", "") for d in message.get("docs", [])],
    }
    with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --- История чата ---
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            col1, col2, _ = st.columns([1, 1, 8])
            with col1:
                if st.button("👍", key=f"up_{idx}"):
                    log_feedback(message, "positive")
                    st.toast("Спасибо!")
            with col2:
                if st.button("👎", key=f"down_{idx}"):
                    log_feedback(message, "negative")
                    st.toast("Спасибо, учтём.")

# --- Ввод вопроса ---
if prompt := st.chat_input("Задайте ваш вопрос по выбранной теме..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ..."):
            response, docs = rag.answer(prompt, operator, st.session_state.subtopic)
            st.markdown(response)
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "question": prompt,
                "docs": docs,
            })