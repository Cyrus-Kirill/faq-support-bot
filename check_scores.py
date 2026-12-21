# check_scores.py
from bot.indexer import build_vectorstore, build_retriever
from bot.config import settings

vs = build_vectorstore()

TESTS = [
    # === A1: релевантные ===
    ("a1", "Пакеты интернета в роуминге", "Сколько стоит 1,5 ГБ?", "roaming", "high"),
    ("a1", "Пакеты интернета в роуминге", "Сколько стоит 3 ГБ?", "roaming", "high"),
    ("a1", "Тарифы на роуминг", "Что такое АнтиРоуминг?", "roaming", "high"),

    # === A1: fallback (тема не совпадает, но ответ есть в разделе) ===
    ("a1", "Пакеты интернета в роуминге", "Как позвонить в поддержку?", "loyalty", "high"),

    # === A1: полностью вне темы ===
    ("a1", "Пакеты интернета в роуминге", "Какая погода в Минске?", "", "low"),

    # === МТС: релевантные (исправлено — вопрос есть в документе) ===
    ("mts", "Пакеты интернета в роуминге", "Сколько стоит Unlim за границей?", "roaming", "high"),
    ("mts", "Что такое eSIM", "Как активировать eSIM?", "esim", "high"),

    # === МТС: fallback ===
    ("mts", "Пакеты интернета в роуминге", "Как получить eSIM через приложение?", "esim", "high"),

    # === МТС: вне темы ===
    ("mts", "Пакеты интернета в роуминге", "Курс доллара на завтра", "", "low"),

    # === life:): релевантные ===
    ("life", "Обзор тарифной линейки", "Сколько стоит Безлимит Премиум?", "tariffs", "high"),
    ("life", "Советы перед поездкой", "Что проверить перед выездом?", "roaming", "high"),  # было mid

    # === life:): fallback ===
    ("life", "Обзор тарифной линейки", "Как перенести номер?", "esim", "high"),

    # === life:): релевантные ===
    ("life", "Обзор тарифной линейки", "Какие есть тарифы с безлимитным интернетом?", "tariffs", "high"),

    # === Все операторы: мусор ===
    ("a1", None, "Расскажи анекдот", "", "low"),
    ("mts", None, "Как приготовить борщ?", "", "low"),
]

print(f"Score threshold: {settings.RETRIEVAL_SCORE_THRESHOLD}\n")

stats = {"high": 0, "mid": 0, "low": 0, "pass": 0, "fail": 0}

for i, (op, sub, q, expected_src, expected_level) in enumerate(TESTS, 1):
    r = build_retriever(vs, op, sub)
    docs = r.invoke(q)
    if not docs:
        print(f"[{i:02d}] ⚠️  NO DOCS for '{q}'")
        continue

    top = docs[0]
    score = top.metadata.get("relevance_score", -1)
    source = top.metadata.get("source", "unknown")
    subtopic_used = top.metadata.get("h2", "—")

    src_ok = (expected_src == "" or expected_src in source)
    if expected_level == "high":  level_ok = score > 0.3
    elif expected_level == "mid": level_ok = 0.25 <= score <= 0.3
    else:                         level_ok = score < 0.25

    ok = src_ok and level_ok
    stats["pass" if ok else "fail"] += 1
    stats[expected_level] += 1
    status = "✅" if ok else "❌"

    print(f"[{i:02d}] {status} Q: {q}")
    print(f"        op={op}, sub='{sub or '—'}'")
    print(f"        score={score:.3f} (expected {expected_level}) | source={source}")
    print(f"        subtopic_used='{subtopic_used}'\n")

print("=" * 60)
print(f"PASS: {stats['pass']} / {stats['pass'] + stats['fail']}")