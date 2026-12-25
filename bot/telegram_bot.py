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
from aiogram.types import BotCommand, MenuButtonCommands
from dotenv import load_dotenv
from qdrant_client import QdrantClient

from bot.config import settings
from bot.indexer import build_vectorstore, get_indexer
from bot.loader import get_available_sections, load_markdown_files
from bot.rag_service import RAGService
from bot.splitter import build_chunks

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

available_sections = get_available_sections()
SECTION_NAMES = {s: s.upper() for s in available_sections}
user_sections: dict[int, str] = {}
last_answers: dict[int, dict] = {}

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
    safe_text = html.escape(text, quote=False)
    try:
        await message.edit_text(safe_text[:4000], parse_mode="HTML")
    except TelegramBadRequest:
        pass


# ============ Commands ============
@dp.message(F.text.startswith("/"))
async def handle_command(message: types.Message) -> None:
    parts = (message.text or "").split()
    if not parts:
        return
    cmd = parts[0].lstrip("/").lower()

    if cmd == "start":
        user_sections.pop(message.chat.id, None)
        await message.answer(
            "Здравствуйте! Задайте вопрос по любому разделу — "
            "я сам определю, где искать. "
            "Если хотите зафиксировать раздел, используйте /a1, /mts или /life."
        )
        return
    if cmd == "reset":
        user_sections.pop(message.chat.id, None)
        await message.answer("Раздел не зафиксирован — ищу по всем.")
        return
    if cmd in available_sections:
        user_sections[message.chat.id] = cmd
        safe_name = html.escape(SECTION_NAMES[cmd])
        await message.answer(
            f"Раздел зафиксирован: <b>{safe_name}</b>. Задайте вопрос.",
            parse_mode="HTML",
        )
        return
    await message.answer(
        "Неизвестная команда. Используйте /start, /reset, /a1, /mts, /life."
    )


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
            "question": data.get("question", ""),
            "answer": data.get("answer", ""),
            "rating": rating,
        }
        with open("logs/feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    emoji = "👍" if rating == "positive" else "👎"
    try:
        await callback.message.edit_text(f"Оцените ответ: {emoji}")
    except TelegramBadRequest:
        pass
    await callback.answer("Спасибо за отзыв!")


@dp.message()
async def handle_question(message: types.Message) -> None:
    section = user_sections.get(message.chat.id)

    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    sent = await message.answer("…")
    full_text = ""
    last_edit = 0.0

    try:
        async for chunk in rag.astream_answer(message.text or "", section, None):
            full_text += chunk
            if time.monotonic() - last_edit > 1.5:
                await safe_edit(sent, full_text)
                last_edit = time.monotonic()
        await safe_edit(sent, full_text)

        last_answers[message.chat.id] = {
            "section": section or "",
            "question": message.text or "",
            "answer": full_text,
        }
        await message.answer("Оцените ответ:", reply_markup=feedback_keyboard())

    except Exception:
        logging.exception("RAG streaming error")
        await safe_edit(sent, "Произошла ошибка. Попробуйте позже.")


async def setup_commands() -> None:
    commands = [
        BotCommand(command="start", description="Начать"),
        BotCommand(command="reset", description="Сбросить раздел"),
    ]
    for section in available_sections:
        if section.isascii() and section.isalnum() and len(section) <= 32:
            commands.append(
                BotCommand(command=section.lower(), description=SECTION_NAMES[section])
            )
    await bot.set_my_commands(commands)
    await bot.set_chat_menu_button(menu_button=MenuButtonCommands())


async def main() -> None:
    await setup_commands()
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())