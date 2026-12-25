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
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# Если is_generating=True, но pending_question пуст — состояние сломано, сбрасываем
if st.session_state.is_generating and st.session_state.pending_question is None:
    st.session_state.is_generating = False
    st.warning("Предыдущая генерация была прервана. Задайте вопрос ещё раз.")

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

subtopics = get_subtopics(structured, operator)

# Сброс темы при смене оператора (ДО создания selectbox)
if st.session_state.get("_last_operator") != operator:
    st.session_state._last_operator = operator
    st.session_state.subtopic = None
    st.session_state.subtopic_select = "Все темы"

if "subtopic_select" not in st.session_state:
    st.session_state.subtopic_select = (
        st.session_state.subtopic or "Все темы"
    )

def _on_subtopic_change():
    val = st.session_state.subtopic_select
    st.session_state.subtopic = None if val == "Все темы" else val

with st.sidebar:
    st.header("Настройки")
    st.write(f"Раздел: **{OPERATOR_NAMES[operator]}**")

    st.selectbox(
        "Тема:",
        ["Все темы"] + subtopics,
        key="subtopic_select",
        on_change=_on_subtopic_change,
    )

    if st.button("← Сменить раздел"):
        # НЕ трогаем subtopic_select здесь — виджет уже создан.
        # Сброс произойдёт при следующем выборе оператора (см. _last_operator выше).
        st.session_state.operator = None
        st.session_state.subtopic = None
        st.session_state._last_operator = None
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

# --- Обработка отложенного вопроса (blocking) ---
if st.session_state.pending_question and st.session_state.is_generating:
    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ..."):
            try:
                response, docs = rag.answer(
                    st.session_state.pending_question,
                    operator,
                    st.session_state.subtopic,
                )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "question": st.session_state.pending_question,
                    "docs": docs,
                })
            finally:
                st.session_state.is_generating = False
                st.session_state.pending_question = None
    # Ключевой фикс: перерисовать историю с активными кнопками и новым ответом
    st.rerun()

# --- Ввод вопроса ---
if prompt := st.chat_input(
    "Задайте ваш вопрос...",
    disabled=st.session_state.is_generating,
):
    st.session_state.pending_question = prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.is_generating = True
    st.rerun()