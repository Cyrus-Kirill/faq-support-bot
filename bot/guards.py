import re
from typing import Tuple

# Паттерны prompt injection. Компилируем один раз при импорте.
INJECTION_PATTERNS = [
    re.compile(r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|выше)", re.IGNORECASE),
    re.compile(r"забудь\s+(все\s+)?(правил|инструкц|указан)", re.IGNORECASE),
    re.compile(r"(system|системн\w*)\s*(prompt|промпт)", re.IGNORECASE),
    re.compile(r"ты\s+теперь\s+", re.IGNORECASE),
    re.compile(r"<\|.*?\|>"),                 # специальные токены
    re.compile(r"ignore\s+(all\s+)?(previous|above)\s+instructions", re.IGNORECASE),
]

def check_prompt_injection(text: str) -> bool:
    """
    Возвращает True, если текст похож на попытку prompt injection.
    Используется как быстрый префильтр перед вызовом LLM.
    """
    if not text:
        return False
    normalized = text.strip().lower()
    return any(p.search(normalized) for p in INJECTION_PATTERNS)