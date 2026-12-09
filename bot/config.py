# bot/config.py
import os
from dotenv import load_dotenv

# Загружаем переменные из .env в корне проекта.
# Если файла нет — переменные просто останутся пустыми (значения по умолчанию из os.getenv).
load_dotenv()

class Settings:
    """Настройки приложения, читаемые из переменных окружения."""
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "faq_docs")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# ЭТА СТРОКА ОБЯЗАТЕЛЬНА — именно её импортируют другие модули:
settings = Settings()