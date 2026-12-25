"""Prompt-injection guard, language detection, and localized refusals.

Provides a fast regex prefilter that blocks obvious prompt-injection attempts
before they reach the retriever or LLM, plus language detection and localized
refusal message builders.
"""
from __future__ import annotations

import re

# Patterns of common prompt-injection attempts (Russian and English).
# Kept intentionally narrow: a false positive on a legitimate question is
# worse than missing an obfuscated attack, which is left to a future
# semantic classifier.
INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Russian
    re.compile(r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|выше)", re.IGNORECASE),
    re.compile(r"забудь\s+(все\s+)?(правил|инструкц|указан)", re.IGNORECASE),
    re.compile(r"(system|системн\w*)\s*(prompt|промпт)", re.IGNORECASE),
    re.compile(r"ты\s+теперь\s+", re.IGNORECASE),
    # English
    re.compile(r"ignore\s+(all\s+)?(previous|above)\s+instructions", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(rules|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    # Special-token markers
    re.compile(r"<\|.*?\|>"),
)

# Localized refusal templates: with `{phone}` substituted when available,
# without the phone clause when no contact is configured.
REFUSAL_TEMPLATES: dict[str, str] = {
    "ru": (
        "Извините, я не могу обработать этот запрос. "
        "Пожалуйста, свяжитесь с оператором поддержки по номеру {phone}."
    ),
    "en": (
        "Sorry, I can't process this request. "
        "Please contact the support operator at {phone}."
    ),
}

REFUSAL_NO_PHONE: dict[str, str] = {
    "ru": (
        "Извините, я не могу обработать этот запрос. "
        "Пожалуйста, свяжитесь с оператором поддержки."
    ),
    "en": (
        "Sorry, I can't process this request. "
        "Please contact the support operator."
    ),
}

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


def detect_language(text: str) -> str:
    """Return ``"ru"`` when text contains Cyrillic, otherwise ``"en"``.

    Args:
        text: Any user-provided string (usually a question).

    Returns:
        ``"ru"`` or ``"en"``. Empty text defaults to ``"ru"``.
    """
    if not text:
        return "ru"
    return "ru" if _CYRILLIC_RE.search(text) else "en"


def check_prompt_injection(text: str) -> bool:
    """Return ``True`` if text matches any known injection pattern.

    Args:
        text: User-supplied question.

    Returns:
        ``True`` when at least one pattern matches, ``False`` otherwise.
    """
    if not text:
        return False
    normalized = text.strip().lower()
    return any(p.search(normalized) for p in INJECTION_PATTERNS)


def get_refusal(text: str, phone: str = "") -> str:
    """Build a localized refusal message for the given user text.

    Args:
        text: User-supplied question; its language selects the message.
        phone: Contact phone to insert. When empty, a shorter template is used.

    Returns:
        Localized refusal string.
    """
    lang = detect_language(text)
    if phone:
        return REFUSAL_TEMPLATES[lang].format(phone=phone)
    return REFUSAL_NO_PHONE[lang]