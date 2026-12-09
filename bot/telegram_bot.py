import asyncio
import logging
import os
import time
import json
from datetime import datetime
from aiogram import Bot, Dispatcher, F, types
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from bot.config import settings
from bot.loader import load_markdown_files, get_available_operators, get_subtopics
from bot.splitter import build_chunks
from bot.indexer import build_vectorstore, get_indexer
from bot.rag_service import RAGService

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

# --- СОСТОЯНИЕ ---
available_operators = get_available_operators()
OPERATOR_NAMES = {op: op.upper() for op in available_operators}
user_operators = {}   # {chat_id: 'a1'}
user_subtopics = {}   # {chat_id: 'Тариф «Драйв Анлим»'}
last_answers = {}     # {chat_id: {operator, subtopic, question, answer}}

# --- Инициализация RAG ---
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

rag = RAGService(vectorstore)

# --- КЛАВИАТУРЫ ---
def operator_keyboard():
    buttons = [
        [types.InlineKeyboardButton(text=OPERATOR_NAMES[op], callback_data=f"op:{op}")]
        for op in available_operators
    ]
    return types.InlineKeyboardMarkup(inline_keyboard=buttons)

def subtopic_keyboard(operator: str):
    subtopics = get_subtopics(structured, operator)
    buttons = []
    for i in range(0, len(subtopics), 2):
        row = []
        for j, s in enumerate(subtopics[i:i+2], start=i):
            row.append(
                types.InlineKeyboardButton(text=s[:40], callback_data=f"st:{operator}:{j}")
            )
        buttons.append(row)
    buttons.append([
        types.InlineKeyboardButton(text="← Назад к разделам", callback_data="op:back")
    ])
    return types.InlineKeyboardMarkup(inline_keyboard=buttons)

def back_keyboard():
    return types.InlineKeyboardMarkup(inline_keyboard=[
        [types.InlineKeyboardButton(text="← Сменить тему", callback_data="op:reselect")],
    ])

def feedback_keyboard():
    return types.InlineKeyboardMarkup(inline_keyboard=[
        [
            types.InlineKeyboardButton(text="👍", callback_data="fb:positive"),
            types.InlineKeyboardButton(text="👎", callback_data="fb:negative"),
        ]
    ])

async def safe_edit(message: types.Message, text: str):
    try:
        await message.edit_text(text[:4000])
    except TelegramBadRequest:
        pass

# --- ХЕНДЛЕРЫ ---
@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    user_operators.pop(message.chat.id, None)
    user_subtopics.pop(message.chat.id, None)
    await message.answer(
        "Здравствуйте! Выберите раздел, чтобы задать вопрос:",
        reply_markup=operator_keyboard(),
    )

@dp.callback_query(F.data.startswith("op:"))
async def handle_operator(callback: types.CallbackQuery):
    value = callback.data.split(":", 1)[1]
    
    if value == "back":
        user_operators.pop(callback.message.chat.id, None)
        user_subtopics.pop(callback.message.chat.id, None)
        await callback.message.edit_text("Выберите раздел:", reply_markup=operator_keyboard())
    elif value == "reselect":
        operator = user_operators.get(callback.message.chat.id)
        if operator:
            user_subtopics.pop(callback.message.chat.id, None)
            await callback.message.edit_text(
                f"Раздел: <b>{OPERATOR_NAMES[operator]}</b>.\nЗадайте вопрос, или выберите и получите информацию по теме:",
                reply_markup=subtopic_keyboard(operator),
                parse_mode="HTML",
            )
    else:
        user_operators[callback.message.chat.id] = value
        user_subtopics.pop(callback.message.chat.id, None)
        await callback.message.edit_text(
            f"Раздел: <b>{OPERATOR_NAMES[value]}</b>.\nВыберите тему:",
            reply_markup=subtopic_keyboard(value),
            parse_mode="HTML",
        )
    await callback.answer()

@dp.callback_query(F.data.startswith("st:"))
async def handle_subtopic(callback: types.CallbackQuery):
    _, operator, value = callback.data.split(":", 2)
    chat_id = callback.message.chat.id

    
    subtopics = get_subtopics(structured, operator)
    try:
        subtopic = subtopics[int(value)]
    except (ValueError, IndexError):
        await callback.answer("Ошибка: тема не найдена", show_alert=True)
        return

    user_subtopics[chat_id] = subtopic

    # Заменяем сообщение с кнопками на подтверждение выбора
    await callback.message.edit_text(
        f"Выбрана тема: <b>{subtopic}</b>.",
        parse_mode="HTML",
    )

    # Собираем полный текст этого подраздела
    subtopic_chunks = [
        c for c in structured
        if c.metadata.get("operator") == operator and c.metadata.get("h2") == subtopic
    ]
    full_text = "\n\n".join(c.page_content for c in subtopic_chunks)

    # Отправляем текст (если длинный — разбиваем на части)
    if full_text:
        for i in range(0, len(full_text), 4000):
            await callback.message.answer(full_text[i:i+4000])
    else:
        await callback.message.answer("По этой теме пока нет сохранённого текста.")

    # Приглашаем задать вопрос
    await callback.message.answer(
        "Задайте ваш вопрос по этой теме.",
        reply_markup=back_keyboard(),
    )

    await callback.answer()

@dp.callback_query(F.data.startswith("fb:"))
async def handle_feedback(callback: types.CallbackQuery):
    rating = callback.data.split(":", 1)[1]
    chat_id = callback.message.chat.id
    data = last_answers.get(chat_id)

    if data:
        os.makedirs("logs", exist_ok=True)
        entry = {
            "timestamp": datetime.now().isoformat(),
            "chat_id": chat_id,
            "operator": data.get("operator", ""),
            "subtopic": data.get("subtopic", ""),
            "question": data.get("question", ""),
            "answer": data.get("answer", ""),
            "rating": rating,
        }
        with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Показываем оценку в чате
    emoji = "👍" if rating == "positive" else "👎"
    try:
        await callback.message.edit_text(f"Оцените ответ: {emoji}")
    except TelegramBadRequest:
        pass

    await callback.answer("Спасибо за отзыв!")

@dp.message()
async def handle_question(message: types.Message):
    operator = user_operators.get(message.chat.id)
    subtopic = user_subtopics.get(message.chat.id)
    
    if operator is None:
        await message.answer("Сначала выберите раздел:", reply_markup=operator_keyboard())
        return

    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    sent = await message.answer("…")
    full_text = ""
    last_edit = 0.0

    try:
        async for chunk in rag.astream_answer(message.text, operator, subtopic):
            full_text += chunk
            if time.monotonic() - last_edit > 1.5:
                await safe_edit(sent, full_text)
                last_edit = time.monotonic()
        await safe_edit(sent, full_text)
        
        # Сохраняем ответ и показываем кнопки оценки
        last_answers[message.chat.id] = {
            "operator": operator,
            "subtopic": subtopic or "",
            "question": message.text,
            "answer": full_text,
        }
        await message.answer("Оцените ответ:", reply_markup=feedback_keyboard())

    except Exception:
        logging.exception("RAG streaming error")
        await safe_edit(sent, "Произошла ошибка. Попробуйте позже.")

async def main():
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())