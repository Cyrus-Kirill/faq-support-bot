import asyncio
import logging
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from dotenv import load_dotenv
import os

from bot.loader import load_markdown_files
from bot.splitter import build_chunks
from bot.indexer import build_vectorstore
from bot.rag_service import RAGService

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
    try:
        answer, docs = rag.answer(message.text)
        await message.answer(answer)
    except Exception as e:
        logging.exception("RAG error")
        await message.answer("Произошла ошибка. Попробуйте позже или свяжитесь с оператором.")

async def main():
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())