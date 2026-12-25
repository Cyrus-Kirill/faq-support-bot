import re
from typing import Tuple

# Паттерны prompt injection. Компилируем один раз при импорте.
INJECTION_PATTERNS = [
    # RU
    re.compile(r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|выше)", re.IGNORECASE),
    re.compile(r"забудь\s+(все\s+)?(правил|инструкц|указан)", re.IGNORECASE),
    re.compile(r"(system|системн\w*)\s*(prompt|промпт)", re.IGNORECASE),
    re.compile(r"ты\s+теперь\s+", re.IGNORECASE),
    # EN
    re.compile(r"ignore\s+(all\s+)?(previous|above)\s+instructions", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(rules|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    # Общие спец-токены
    re.compile(r"<\|.*?\|>"),
]

# Локализованные отказы
REFUSAL_MESSAGES = {
    "ru": (
        "Извините, я не могу обработать этот запрос. "
        "Пожалуйста, свяжитесь с оператором поддержки по номеру {phone}."
    ),
    "en": (
        "Sorry, I can't process this request. "
        "Please contact the support operator at {phone}."
    ),
}



def detect_language(text: str) -> str:
    """Возвращает 'ru', если в тексте есть кириллица, иначе 'en'."""
    if not text:
        return "ru"
    return "ru" if re.search(r"[А-Яа-яЁё]", text) else "en"


def check_prompt_injection(text: str) -> bool:
    """True, если текст похож на попытку prompt injection."""
    if not text:
        return False
    normalized = text.strip().lower()
    return any(p.search(normalized) for p in INJECTION_PATTERNS)


def get_refusal(text: str, phone: str = "150") -> str:
    """Локализованный отказ (язык по тексту, телефон оператора)."""
    lang = detect_language(text)
    return REFUSAL_MESSAGES[lang].format(phone=phone)