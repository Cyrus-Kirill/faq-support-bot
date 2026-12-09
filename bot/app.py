import streamlit as st
import json
import os
from datetime import datetime
from bot.loader import load_markdown_files
from bot.splitter import build_chunks
from bot.indexer import build_vectorstore
from bot.retriever import create_retriever
from bot.chain import create_llm_chain

@st.cache_resource
def setup_rag_pipeline():
    docs = load_markdown_files()
    chunks = build_chunks(docs)
    return build_vectorstore(chunks)

vectorstore = setup_rag_pipeline()
llm_chain = create_llm_chain()

st.title("🤖 FAQ-бот службы поддержки")

with st.sidebar:
    st.header("Фильтр по категории")
    category = st.selectbox(
        "Выберите раздел:",
        [None, "Возвраты", "Доставка", "Политика конфиденциальности"],
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

def log_feedback(message, rating):
    os.makedirs("logs", exist_ok=True)
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "question": message.get("question", ""),
        "answer": message["content"],
        "rating": rating,
        "sources": [doc.metadata.get("source", "") for doc in message.get("docs", [])],
    }
    with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

# Отображение истории
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            col1, col2, _ = st.columns([1, 1, 8])
            with col1:
                if st.button("👍", key=f"up_{idx}"):
                    log_feedback(message, "positive")
                    st.toast("Спасибо за отзыв!")
            with col2:
                if st.button("👎", key=f"down_{idx}"):
                    log_feedback(message, "negative")
                    st.toast("Спасибо, мы учтём это.")

# Обработка нового ввода
if prompt := st.chat_input("Задайте ваш вопрос..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Ищу ответ..."):
            # 1. Ищем документы ОДИН раз
            retriever = create_retriever(vectorstore, category_filter=category)
            docs = retriever.invoke(prompt)
            
            # 2. Формируем контекст
            context = "\n\n".join(doc.page_content for doc in docs)
            
            # 3. Генерируем ответ через LLM
            response = llm_chain.invoke({"context": context, "question": prompt})
            
            st.markdown(response)
            
            # 4. Сохраняем в историю вместе с найденными документами
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "question": prompt,
                "docs": docs,
            })