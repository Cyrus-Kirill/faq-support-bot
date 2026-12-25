"""Telegram bot UI (aiogram 3.x) for the FAQ bot."""
from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import time
from datetime import datetime

from aiogram import Bot, Dispatcher, F, types
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from bot.config import settings
from bot.indexer import build_vectorstore, get_indexer
from bot.loader import get_available_sections, get_subtopics, load_markdown_files
from bot.rag_service import RAGService
from bot.splitter import build_chunks

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

# --- Per-chat state ---
available_sections = get_available_sections()
SECTION_NAMES = {s: s.upper() for s in available_sections}
user_sections: dict[int, str] = {}
user_subtopics: dict[int, str] = {}
last_answers: dict[int, dict] = {}

# --- RAG bootstrap ---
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


# ============ Keyboards ============
def section_keyboard() -> types.InlineKeyboardMarkup:
    buttons = [
        [types.InlineKeyboardButton(text=SECTION_NAMES[s], callback_data=f"sec:{s}")]
        for s in available_sections
    ]
    return types.InlineKeyboardMarkup(inline_keyboard=buttons)


def compact_keyboard(section: str) -> types.InlineKeyboardMarkup:
    """Single 'Choose topic' button + 'Change section'."""
    return types.InlineKeyboardMarkup(
        inline_keyboard=[
            [
                types.InlineKeyboardButton(
                    text="Выберите тему", callback_data=f"topics:{section}"
                )
            ],
            [
                types.InlineKeyboardButton(
                    text="← Сменить раздел", callback_data="sec:back"
                )
            ],
        ]
    )


def subtopic_keyboard(section: str) -> types.InlineKeyboardMarkup:
    """Full topic list (two per row) + 'Back' button."""
    subtopics = get_subtopics(structured, section)
    buttons = []
    for i in range(0, len(subtopics), 2):
        row = [
            types.InlineKeyboardButton(text=s[:40], callback_data=f"st:{section}:{j}")
            for j, s in enumerate(subtopics[i:i + 2], start=i)
        ]
        buttons.append(row)
    buttons.append(
        [types.InlineKeyboardButton(text="← Назад", callback_data=f"sec:{section}")]
    )
    return types.InlineKeyboardMarkup(inline_keyboard=buttons)


def subtopic_back_keyboard(section: str) -> types.InlineKeyboardMarkup:
    return types.InlineKeyboardMarkup(
        inline_keyboard=[
            [
                types.InlineKeyboardButton(
                    text="← Сменить тему", callback_data=f"topics:{section}"
                )
            ],
            [
                types.InlineKeyboardButton(
                    text="← Сменить раздел", callback_data="sec:back"
                )
            ],
        ]
    )


def feedback_keyboard() -> types.InlineKeyboardMarkup:
    return types.InlineKeyboardMarkup(
        inline_keyboard=[
            [
                types.InlineKeyboardButton(text="👍", callback_data="fb:positive"),
                types.InlineKeyboardButton(text="👎", callback_data="fb:negative"),
            ]
        ]
    )


async def safe_edit(message: types.Message, text: str) -> None:
    """Edit a message, HTML-escaping dynamic content and truncating to 4000 chars."""
    safe_text = html.escape(text, quote=False)
    try:
        await message.edit_text(safe_text[:4000], parse_mode="HTML")
    except TelegramBadRequest:
        pass


# ============ Handlers ============
@dp.message(Command("start"))
async def cmd_start(message: types.Message) -> None:
    user_sections.pop(message.chat.id, None)
    user_subtopics.pop(message.chat.id, None)
    await message.answer(
        "Здравствуйте! Выберите раздел, чтобы задать вопрос:",
        reply_markup=section_keyboard(),
    )


@dp.callback_query(F.data.startswith("sec:"))
async def handle_section(callback: types.CallbackQuery) -> None:
    value = callback.data.split(":", 1)[1]
    chat_id = callback.message.chat.id

    if value == "back":
        user_sections.pop(chat_id, None)
        user_subtopics.pop(chat_id, None)
        await callback.message.edit_text(
            "Выберите раздел:",
            reply_markup=section_keyboard(),
        )
    else:
        user_sections[chat_id] = value
        user_subtopics.pop(chat_id, None)
        safe_name = html.escape(SECTION_NAMES[value])
        await callback.message.edit_text(
            f"Раздел: <b>{safe_name}</b>.\n"
            f"Задайте вопрос, или выберите и получите информацию по теме:",
            reply_markup=compact_keyboard(value),
            parse_mode="HTML",
        )
    await callback.answer()


@dp.callback_query(F.data.startswith("topics:"))
async def handle_topics(callback: types.CallbackQuery) -> None:
    section = callback.data.split(":", 1)[1]
    chat_id = callback.message.chat.id
    user_sections[chat_id] = section
    user_subtopics.pop(chat_id, None)

    safe_name = html.escape(SECTION_NAMES[section])
    await callback.message.edit_text(
        f"Раздел: <b>{safe_name}</b>.\nВыберите тему:",
        reply_markup=subtopic_keyboard(section),
        parse_mode="HTML",
    )
    await callback.answer()


@dp.callback_query(F.data.startswith("st:"))
async def handle_subtopic(callback: types.CallbackQuery) -> None:
    _, section, value = callback.data.split(":", 2)
    chat_id = callback.message.chat.id

    subtopics = get_subtopics(structured, section)
    try:
        subtopic = subtopics[int(value)]
    except (ValueError, IndexError):
        await callback.answer("Ошибка: тема не найдена", show_alert=True)
        return

    user_subtopics[chat_id] = subtopic

    safe_subtopic = html.escape(subtopic)
    await callback.message.edit_text(
        f"Выбрана тема: <b>{safe_subtopic}</b>.",
        parse_mode="HTML",
    )

    # Send the full text of the selected subtopic.
    subtopic_chunks = [
        c
        for c in structured
        if c.metadata.get("section") == section and c.metadata.get("h2") == subtopic
    ]
    full_text = "\n\n".join(c.page_content for c in subtopic_chunks)

    if full_text:
        for i in range(0, len(full_text), 4000):
            await callback.message.answer(full_text[i:i + 4000])
    else:
        await callback.message.answer("По этой теме пока нет сохранённого текста.")

    await callback.message.answer(
        "Задайте ваш вопрос по этой теме.",
        reply_markup=subtopic_back_keyboard(section),
    )
    await callback.answer()


@dp.callback_query(F.data.startswith("fb:"))
async def handle_feedback(callback: types.CallbackQuery) -> None:
    rating = callback.data.split(":", 1)[1]
    chat_id = callback.message.chat.id
    data = last_answers.get(chat_id)

    if data:
        os.makedirs("logs", exist_ok=True)
        entry = {
            "timestamp": datetime.now().isoformat(),
            "chat_id": chat_id,
            "section": data.get("section", ""),
            "subtopic": data.get("subtopic", ""),
            "question": data.get("question", ""),
            "answer": data.get("answer", ""),
            "rating": rating,
        }
        with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    emoji = "👍" if rating == "positive" else "👎"

    # Replace the rating message with a keyboard-less copy so the rating
    # persists in chat history.
    try:
        await callback.message.edit_text(f"Оцените ответ: {emoji}")
    except TelegramBadRequest:
        pass

    # Send a fresh menu message.
    section = user_sections.get(chat_id)
    if section:
        safe_name = html.escape(SECTION_NAMES[section])
        await callback.message.answer(
            f"Раздел: <b>{safe_name}</b>.\n"
            f"Задайте следующий вопрос, или выберите и получите информацию по теме:",
            reply_markup=compact_keyboard(section),
            parse_mode="HTML",
        )
    else:
        await callback.message.answer(
            "Выберите раздел:",
            reply_markup=section_keyboard(),
        )

    await callback.answer("Спасибо за отзыв!")


@dp.message()
async def handle_question(message: types.Message) -> None:
    section = user_sections.get(message.chat.id)
    subtopic = user_subtopics.get(message.chat.id)

    if section is None:
        await message.answer(
            "Сначала выберите раздел:", reply_markup=section_keyboard()
        )
        return

    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    sent = await message.answer("…")
    full_text = ""
    last_edit = 0.0

    try:
        async for chunk in rag.astream_answer(message.text, section, subtopic):
            full_text += chunk
            # Throttle edits to ~1 per 1.5s to stay under Telegram rate limits.
            if time.monotonic() - last_edit > 1.5:
                await safe_edit(sent, full_text)
                last_edit = time.monotonic()
        await safe_edit(sent, full_text)

        last_answers[message.chat.id] = {
            "section": section,
            "subtopic": subtopic or "",
            "question": message.text,
            "answer": full_text,
        }
        await message.answer("Оцените ответ:", reply_markup=feedback_keyboard())

    except Exception:
        logging.exception("RAG streaming error")
        await safe_edit(sent, "Произошла ошибка. Попробуйте позже.")


async def main() -> None:
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())