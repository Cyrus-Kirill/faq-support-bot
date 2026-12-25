"""Application configuration loaded from environment variables."""
from __future__ import annotations

import json
import os

from dotenv import load_dotenv

load_dotenv()


def _get_json_map(var_name: str) -> dict[str, str]:
    """Parse an env var as a JSON object of strings, or return ``{}``."""
    raw = os.getenv(var_name, "{}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items()}


def _get_json_map_list(var_name: str) -> dict[str, list[str]]:
    """Parse an env var as a JSON object whose values are lists of strings."""
    raw = os.getenv(var_name, "{}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {str(k): list(v) for k, v in value.items() if isinstance(v, list)}


class Settings:
    """Runtime settings, read once from ``.env`` at import time."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "faq_docs")

    PARENT_CHUNK_SIZE: int = int(os.getenv("PARENT_CHUNK_SIZE", "1000"))
    PARENT_CHUNK_OVERLAP: int = int(os.getenv("PARENT_CHUNK_OVERLAP", "100"))
    CHILD_CHUNK_SIZE: int = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
    CHILD_CHUNK_OVERLAP: int = int(os.getenv("CHILD_CHUNK_OVERLAP", "50"))

    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "")

    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "")
    RERANKER_TRUST_REMOTE_CODE: bool = (
        os.getenv("RERANKER_TRUST_REMOTE_CODE", "true").lower() == "true"
    )
    RERANKER_DEVICE: str = os.getenv("RERANKER_DEVICE", "auto")
    RERANKER_TOP_N: int = int(os.getenv("RERANKER_TOP_N", "5"))

    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "lm-studio")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "512"))

    RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "12"))
    RETRIEVAL_SCORE_THRESHOLD: float = float(
        os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.0")
    )

    CONTACT_PHONES: dict[str, str] = _get_json_map("CONTACT_PHONES")
    CONTACT_PHONE_DEFAULT: str = os.getenv("CONTACT_PHONE_DEFAULT", "")

    # Per-section keyword lists for auto-detection from the question text.
    SECTION_KEYWORDS: dict[str, list[str]] = _get_json_map_list("SECTION_KEYWORDS")

    def phone_for(self, section: str | None) -> str:
        """Return the contact phone for a section, or the global default."""
        key = (section or "").lower()
        return self.CONTACT_PHONES.get(key, self.CONTACT_PHONE_DEFAULT)

    def detect_sections(self, text: str | None) -> list[str]:
        """Return sections whose keywords appear in ``text`` (case-insensitive).

        If ``SECTION_KEYWORDS`` is not configured, returns an empty list — the
        caller then falls back to search across all sections.
        """
        if not text or not self.SECTION_KEYWORDS:
            return []
        lower = text.lower()
        found: list[str] = []
        for section, keywords in self.SECTION_KEYWORDS.items():
            if any(kw.lower() in lower for kw in keywords):
                found.append(section)
        return found


settings = Settings()