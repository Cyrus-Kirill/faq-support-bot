import os
import time
import asyncio
import logging
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from dotenv import load_dotenv
from bot.loader import load_markdown_files
from bot.splitter import build_chunks
from bot.indexer import build_vectorstore
from bot.rag_service import RAGService
from aiogram.exceptions import TelegramBadRequest

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

# Инициализация RAG (один раз при старте)
vectorstore = build_vectorstore(build_chunks(load_markdown_files()))
rag = RAGService(vectorstore)

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer("Здравствуйте! Задайте вопрос по инструкциям и регламентам.")

@dp.message()
async def handle_question(message: types.Message):
    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    
    # 1. Отправляем заглушку, чтобы пользователь сразу увидел ответ
    sent = await message.answer("…")
    
    full_text = ""
    last_edit = 0.0
    
    try:
        # 2. Стримим токены от RAG-сервиса
        async for chunk in rag.astream_answer(message.text):
            full_text += chunk
            # 3. Обновляем сообщение не чаще, чем раз в 1.5 секунды
            if time.monotonic() - last_edit > 1.5:
                await safe_edit(sent, full_text)
                last_edit = time.monotonic()
        
        # 4. Финальное обновление — гарантированно показываем весь текст
        await safe_edit(sent, full_text)
    
    except Exception as e:
        logging.exception("RAG streaming error")
        await safe_edit(sent, "Произошла ошибка. Попробуйте позже.")




async def safe_edit(message: types.Message, text: str) -> None:
    """Редактирует сообщение, игнорируя ошибку 'message is not modified'."""
    try:
        await message.edit_text(text[:4096])  # лимит Telegram — 4096 символов
    except TelegramBadRequest:
        pass


async def main():
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())