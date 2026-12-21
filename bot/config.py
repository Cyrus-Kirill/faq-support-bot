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

    #Chunk
    PARENT_CHUNK_SIZE: int = int(os.getenv("PARENT_CHUNK_SIZE", "1000"))
    PARENT_CHUNK_OVERLAP: int = int(os.getenv("PARENT_CHUNK_OVERLAP", "100"))
    CHILD_CHUNK_SIZE: int = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
    CHILD_CHUNK_OVERLAP: int = int(os.getenv("CHILD_CHUNK_OVERLAP", "50"))


    # Модели эмбеддингов и реранкера
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", ""
    )
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "")
    RERANKER_TRUST_REMOTE_CODE: bool = os.getenv("RERANKER_TRUST_REMOTE_CODE", "true").lower() == "true"
    
    # LLM
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "")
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