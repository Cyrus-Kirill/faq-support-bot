# bot/config.py
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # OpenAI (опционально)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    # Qdrant
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "faq_docs")

    # Модели эмбеддингов и реранкера
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

    # LLM
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "ministral-3-3b-reasoning-2512")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "lm-studio")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "512"))

    # Retrieval
    RERANKER_DEVICE: str = os.getenv("RERANKER_DEVICE", "auto")
    RERANKER_TOP_N: int = int(os.getenv("RERANKER_TOP_N", "5"))
    RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "12"))
    RETRIEVAL_SCORE_THRESHOLD: float = float(
        os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.0")
    )


settings = Settings()