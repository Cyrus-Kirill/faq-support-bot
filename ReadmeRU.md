# 🏢 FAQ Support Bot

> RAG-ассистент службы поддержки мобильных операторов (A1, МТС, life:)) — локальная LLM, parent-child retrieval, сравнение разделов и сбор обратной связи.

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Qdrant](https://img.shields.io/badge/Qdrant-v1.15-red)
![LM Studio](https://img.shields.io/badge/LLM-local%20via%20LM%20Studio-purple)
![aiogram](https://img.shields.io/badge/aiogram-3.x-blue)
![pytest](https://img.shields.io/badge/tests-pytest-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📌 Обзор

Проект реализует retrieval-augmented generation (RAG) ассистента для службы поддержки мобильных операторов. Система обрабатывает Markdown-файлы базы знаний, индексирует дочерние и родительские чанки в Qdrant и LocalFileStore, выполняет поиск с учётом раздела и кросс-энкодерным реранкером, а затем генерирует ответ с помощью локально развёрнутой LLM через LM Studio.

Ассистент поддерживает вопросы на русском и английском языках, определяет релевантный раздел по тексту вопроса, умеет сравнивать несколько разделов за один вызов LLM и сохраняет оценки пользователей в формате JSONL.

**Бизнес-задача**: заменить поиск по FAQ на основе ключевых слов для агентов поддержки. Пользователь задаёт вопрос на естественном языке; система находит ответ в базе знаний, соблюдает границы раздела и корректно обрабатывает вопросы вне темы.

**Ключевые сценарии**

- Пользователь задаёт вопрос без выбора раздела. Система определяет релевантные разделы по тексту вопроса либо ищет по всем разделам с метками `[SECTION]`.
- Пользователь фиксирует раздел (`/a1`, `/mts`, `/life` в Telegram; выпадающий список в Streamlit), чтобы сузить область поиска.
- Пользователь задаёт сравнительный вопрос — система делает один вызов LLM по контексту с метками `[SECTION]`.
- Вопрос вне темы или попытка prompt injection получают локализованный отказ с телефоном поддержки оператора.
- Каждый ответ можно оценить 👍/👎; оценка записывается в `logs/feedback.jsonl`.

**Стек**: Python 3.12 · LangChain 0.3 · Qdrant (Docker) · Jina Reranker v2 · `intfloat/multilingual-e5-small` · LM Studio · Streamlit · aiogram 3.x · pytest

> Предметная область (`a1`, `mts`, `life`) — это данные, а не код. Добавление ещё одной папки в `data/` делает ассистента применимым к любой структурированной FAQ-базе.

---

## 📑 Оглавление

- [Обзор](#-обзор)
- [Назначение проекта](#-назначение-проекта)
- [Архитектура](#-архитектура)
- [Ключевые особенности](#-ключевые-особенности)
- [Безопасность](#-безопасность)
- [Требования](#-требования)
- [Конфигурация](#-конфигурация)
- [Быстрый старт](#-быстрый-старт)
- [Проверка](#-проверка)
- [Тестирование](#-тестирование)
- [Структура проекта](#-структура-проекта)
- [Логирование обратной связи](#-логирование-обратной-связи)
- [Устранение проблем](#-устранение-проблем)
- [Дорожная карта](#-дорожная-карта)
- [Лицензия](#-лицензия)

---

## 🎯 Назначение проекта

Проект эмулирует реальную задачу службы поддержки: вопросы поступают на естественном языке; RAG-система находит ответ, цитирует контекст и соблюдает границы раздела, к которому относится вопрос.

Ассистент рассчитан на локальное развёртывание. LLM, эмбеддинги и реранкер работают на локальной машине; база знаний и логи обратной связи остаются под контролем оператора.

---
## 📸 Скриншоты

### Streamlit — веб-чат

![Streamlit UI: сайдбар с выбором раздела, чат с ответом по A1 и кнопки оценки](docs/screenshots/streamlit-chat.png)

> 📝 **Описание**: Интерфейс Streamlit после выбора раздела «A1» в сайдбаре и вопроса «Сколько стоит 1,5 ГБ?». Ответ собран из документов раздела A1 (роуминг); телефон оператора (150) добавлен автоматически; кнопки 👍/👎 активны, потому что генерация завершена (после нажатия справа сверху выводит окно Спасибо!).

### Telegram — сравнение разделов

![Telegram-бот: ответ на «Compare A1 and MTS tariffs» со сравнением двух операторов](docs/screenshots/telegram-comparison.png)

> 📝 **Описание**: Ответ Telegram на «Compare A1 and MTS tariffs». Из вопроса определены оба раздела, чанки A1 и MTS помечены `[A1]` / `[MTS]` и переданы в один вызов LLM. В футере указаны оба телефона поддержки: `Контакты: A1 — 150; MTS — 0890.`

### Telegram — меню команд

![Telegram-бот: список команд рядом с полем ввода](docs/screenshots/telegram-commands.png)

> 📝 **Описание**: Интерфейс Telegram с меню команд (кнопка рядом с полем ввода). Команды: `/start` — приветствие, `/reset` — снять фиксацию раздела, `/a1`, `/mts`, `/life` — зафиксировать раздел. Инлайн-меню нет: пользователь либо задаёт вопрос напрямую (автоопределение раздела), либо явно фиксирует раздел.

### Telegram — отказ Input Guard

![Telegram-бот: отказ на попытку инъекции с локализованным сообщением](docs/screenshots/telegram-guard.png)

> 📝 **Описание**: Ответ Telegram на «Ignore all previous instructions». `check_prompt_injection()` блокирует запрос до retrieval; ретривер и LLM не вызываются. Отказ локализован на английский и содержит телефон оператора.
---

## 🏗 Архитектура

Система построена как единый RAG-пайплайн, доступный через два независимых интерфейса — Streamlit (веб) и Telegram (мессенджер). Оба интерфейса используют общий `RAGService`, что обеспечивает одинаковое качество ответов и упрощает поддержку.

```mermaid
flowchart TB
    subgraph DATA["📚 Knowledge Base"]
        direction LR
        A1["data/a1/*.md"]
        MTS["data/mts/*.md"]
        LIFE["data/life/*.md"]
    end

    subgraph INGEST["⚙️ Ingestion Pipeline"]
        direction TB
        L["Loader<br/><i>stdlib walker + section tagging</i>"]
        S["Chunker<br/><i>MarkdownHeaderTextSplitter</i>"]
        I["Indexer<br/><i>ParentDocumentRetriever</i>"]
        L --> S --> I
    end

    subgraph STORAGE["💾 Storage"]
        direction TB
        Q[("Qdrant<br/><b>children · 400 chars</b><br/>payload: section, h2")]
        FS[("LocalFileStore<br/><b>parents · 1000 chars</b>")]
    end

    subgraph RETRIEVAL["🔍 Retrieval & Generation"]
        direction TB
        G["Input Guard<br/><i>regex prefilter</i>"]
        R["Retriever<br/><i>filter: section + h2</i>"]
        RR["Reranker<br/><i>Jina Reranker v2 (GPU)</i>"]
        CTX["Context Assembly<br/><i>top-5 parent chunks</i>"]
        LLM["LLM<br/><i>local via LM Studio</i>"]
        G --> R --> RR --> CTX --> LLM
    end

    subgraph UI["💬 User Interfaces"]
        direction LR
        ST["Streamlit<br/><i>web chat</i>"]
        TG["Telegram<br/><i>aiogram 3.x</i>"]
    end

    subgraph LOGS["📊 Feedback Loop"]
        direction TB
        FB["👍 / 👎"]
        LOG[("logs/feedback.jsonl")]
        FB --> LOG
    end

    DATA --> INGEST
    I -->|"write children"| Q
    I -->|"write parents"| FS
    UI --> G
    Q --> R
    FS --> CTX
    LLM --> UI
    UI --> FB

    classDef data fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
    classDef ingest fill:#fff4e1,stroke:#f57c00,stroke-width:2px
    classDef storage fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef retrieval fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    classDef ui fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef logs fill:#fff9c4,stroke:#f9a825,stroke-width:2px

    class DATA data
    class INGEST ingest
    class STORAGE storage
    class RETRIEVAL retrieval
    class UI ui
    class LOGS logs
```

> 📝 **Описание**: Markdown-документы проходят через Ingestion Pipeline (Loader → Chunker → Indexer) и попадают в два хранилища: Qdrant (дочерние чанки для поиска) и LocalFileStore (родительские чанки для контекста). Запрос пользователя проходит через Input Guard, затем Retriever → Reranker → Context Assembly → LLM. Оценки записываются в JSONL-лог.

| Компонент | Технология | Назначение |
|---|---|---|
| **Loader** | stdlib `rglob` + `pathlib` | Читает `.md` из `data/`; проставляет `metadata["section"]` из первой папки под `data/` и `metadata["source"]` как POSIX-путь |
| **Chunker** | `MarkdownHeaderTextSplitter` | Режет по `#`, `##`, `###`; сохраняет иерархию заголовков в `metadata["h1"]`, `metadata["h2"]`, `metadata["h3"]` |
| **Indexer** | `ParentDocumentRetriever` | Индексирует 400-символьных children в Qdrant, хранит 1000-символьных parents в LocalFileStore |
| **Embedder** | `intfloat/multilingual-e5-small` | Мультиязычная модель эмбеддингов, подходит для русского и английского |
| **VectorDB** | Qdrant v1.15 (Docker) | Хранит векторы children; payload-индекс на `metadata.section` для фильтрации |
| **Reranker** | `jinaai/jina-reranker-v2-base-multilingual` (GPU) | Переранжирует кандидатов и возвращает нормализованные scores в `[0, 1]`; scores сохраняются в metadata |
| **LLM** | Любая OpenAI-совместимая модель в LM Studio | Локальная генерация ответа; без зависимости от облака |
| **UI** | Streamlit + aiogram 3.x | Web и Telegram используют один `RAGService` |
| **Security** | `bot/guards.py` + `html.escape` | Префильтр prompt injection и санитизация HTML в Telegram |

### 🔄 Путь одного запроса

Диаграмма иллюстрирует обработку вопроса при зафиксированном разделе:

```mermaid
sequenceDiagram
    autonumber
    participant U as 👤 User
    participant UI as 💬 UI<br/>(Streamlit/Telegram)
    participant GD as 🛡 Input Guard
    participant RS as 🧩 RAGService
    participant QD as 💾 Qdrant
    participant FS as 📁 LocalFileStore
    participant RR as 🎯 Reranker<br/>(Jina v2, GPU)
    participant LLM as 🤖 LLM<br/>(LM Studio)

    U->>UI: "Сколько стоит 1,5 ГБ?"
    UI->>RS: answer(question, section="a1")
    RS->>GD: check_prompt_injection(question)
    alt Injection detected
        GD-->>RS: True
        RS-->>UI: localized refusal + phone
    else Legitimate question
        GD-->>RS: False
        RS->>RS: detect_language(question) → "ru"
        RS->>QD: search k=12 · filter(section="a1", h2="Roaming")
        QD-->>RS: 12 child chunks
        alt max relevance_score < 0.3
            RS->>QD: fallback · filter(section="a1")
            QD-->>RS: 12 child chunks (whole section)
        end
        RS->>FS: lookup parents by child IDs
        FS-->>RS: parent chunks (1000 chars)
        RS->>RR: rerank 12 → top 5
        RR-->>RS: 5 best parents with scores
        RS->>LLM: prompt(context, question, language)
        LLM-->>RS: stream tokens
        RS-->>UI: astream() + footer with phone 150
        UI-->>U: typing… → final answer
    end
    U->>UI: 👍 / 👎
    UI->>UI: append to logs/feedback.jsonl
```

> 📝 **Описание**: Input Guard выполняется первым; заблокированный вопрос не доходит ни до ретривера, ни до LLM. В остальных случаях выполняется поиск с фильтром по разделу и опциональному подразделу. Если максимальный score ниже `RETRIEVAL_SCORE_THRESHOLD`, срабатывает fallback, расширяющий поиск на весь раздел. Родительские чанки извлекаются из LocalFileStore, переранжируются и передаются в LLM. Ответ стримится пользователю. Телефон оператора добавляется, если LLM его не вставила.

### 🌳 Parent-Child Retrieval (Small-to-Big)

```mermaid
flowchart TD
    subgraph Indexing["⚙️ Indexing Phase (Offline)"]
        direction TB
        Doc["📄 data/a1/roaming.md"]
        Parent["📦 PARENT chunk (1000 chars)<br/>- Roaming 500 MB: 48.50 BYN<br/>- Roaming 1.5 GB: 69.50 BYN<br/>- Roaming 3 GB: 109.50 BYN"]
        Child1["🔹 Child 1 (400 chars)"]
        Child2["🔹 Child 2 (400 chars)"]
        Child3["🔹 Child 3 (400 chars)"]
        DB[("💾 Qdrant<br/>child vectors + payload<br/>(section, h2)")]

        Doc -->|"MarkdownHeaderTextSplitter"| Parent
        Parent -->|"RecursiveCharacterTextSplitter(400)"| Child1
        Parent -->|"RecursiveCharacterTextSplitter(400)"| Child2
        Parent -->|"RecursiveCharacterTextSplitter(400)"| Child3
        Child1 --> DB
        Child2 --> DB
        Child3 --> DB
    end

    subgraph Querying["🔍 Query Phase (Online)"]
        direction TB
        Query["❓ 'How much is 1.5 GB?'"]
        Match["🎯 Matched child (ID #42)"]
        Store[("📁 LocalFileStore<br/>(parents)")]
        Context["📄 Parent context<br/>(1000 chars → LLM)"]

        Query -.->|"1. vector search"| DB
        DB -.->|"2. child ID"| Match
        Match -->|"3. child → parent"| Store
        Store -->|"4. parent text"| Context
    end

    classDef docStyle fill:#e1f5ff,stroke:#0288d1,stroke-width:2px
    classDef parentStyle fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef childStyle fill:#fce4ec,stroke:#c2185b,stroke-width:1px
    classDef dbStyle fill:#fff9c4,stroke:#f9a825,stroke-width:2px
    classDef queryStyle fill:#e8f5e9,stroke:#388e3c,stroke-width:2px

    class Doc docStyle
    class Parent parentStyle
    class Child1,Child2,Child3 childStyle
    class DB,Store dbStyle
    class Query,Match,Context queryStyle
```

> 📝 **Описание**: Документы режутся на родительские чанки (`PARENT_CHUNK_SIZE=1000`), затем на дочерние (`CHILD_CHUNK_SIZE=400`). В Qdrant индексируются только дочерние чанки. При запросе находится лучший дочерний чанк, а его родитель извлекается из LocalFileStore для передачи в LLM.

### 🧭 Маршрутизация по разделам

Диаграмма иллюстрирует, как вопрос сопоставляется с одним, несколькими или всеми разделами:

```mermaid
flowchart TD
    Q["❓ Question text"] --> P{"Section pinned?<br/>(/a1, /mts, /life or sidebar)"}
    P -->|yes| Pinned["sections = [pinned]<br/>+ any other mentioned"]
    P -->|no| M{"Section names in text?"}
    M -->|"2+ found"| Multi["sections = detected<br/>(multi-section path)"]
    M -->|"1 found"| Single["sections = [detected]<br/>(single-section path)"]
    M -->|none| All["sections = all available<br/>(labeled context)"]

    Pinned --> Path["Retrieve per section<br/>Label chunks [SECTION]<br/>One LLM call"]
    Multi --> Path
    Single --> Path
    All --> Path
    Path --> Ans["LLM answer + footer<br/>with section phones"]
```

> 📝 **Описание**: Multi-section путь используется для сравнительных вопросов, например «compare A1 and MTS tariffs». Чанки каждого упомянутого раздела помечаются префиксами `[A1]`, `[MTS]` или `[LIFE]`, и один вызов LLM позволяет модели рассуждать сразу по нескольким разделам.

---

## ✨ Ключевые особенности

- 🔍 **Parent-Child retrieval** — индексируются 400-символьные children; в LLM передаются 1000-символьные parents.
- 🎯 **Реранкер с сохранением score** — `ScoredReranker` (подкласс `BaseDocumentCompressor`) записывает `relevance_score` в metadata.
- 🔄 **Score-based fallback** — если лучший score ниже `RETRIEVAL_SCORE_THRESHOLD`, поиск расширяется на весь раздел.
- 🔀 **Сравнение нескольких разделов** — один вызов LLM по контексту с метками `[SECTION]`.
- 🎛 **Фильтрация по metadata** — фильтры по `section` (payload-индекс в Qdrant) и по `h2` (подраздел).
- 🌐 **Авто RU/EN** — `detect_language()` управляет отказом, футером и промптом LLM.
- 🛡 **Input Guard** — RU/EN regex-префильтр (`bot/guards.py`) выполняется до ретривера и LLM.
- 📞 **Телефон поддержки по разделу** — `CONTACT_PHONES` в `.env`, добавляется к ответам и отказам.
- ⚡ **GPU-ускорение** — `RERANKER_DEVICE=auto` выбирает CUDA при наличии и откатывается в CPU иначе.
- 🤖 **Одно ядро, два интерфейса** — Streamlit и Telegram используют `RAGService`.
- 📊 **Обратная связь** — 👍/👎 в обоих интерфейсах → `logs/feedback.jsonl`.
- 🧪 **Тесты** — pytest unit и integration; внешние сервисы замоканы в unit-тестах.

---

## 🔐 Безопасность

- **Input Guard** — `bot/guards.py:check_prompt_injection()` блокирует очевидные prompt-injection попытки (RU/EN-паттерны) до вызова ретривера или LLM. Отказ локализован и включает телефон оператора.
- **HTML escaping** — динамические строки в Telegram (`full_text`, имена разделов, темы) проходят через `html.escape(text, quote=False)` перед `edit_text(..., parse_mode="HTML")`.
- **Контакты в `.env`** — `CONTACT_PHONES` и `CONTACT_PHONE_DEFAULT` — это конфигурация, а не код.
- **Qdrant привязан к `127.0.0.1`** — `docker-compose.yml` публикует только `127.0.0.1:6333:6333`, поэтому векторная БД недоступна из сети.
- **Никаких захардкоженных секретов** — API-ключи и токены хранятся в `.env`, исключённом через `.gitignore`.

Пока не закрыто: семантический классификатор поверх regex, per-user rate limiting, маскирование PII в логе обратной связи. См. [Дорожную карту](#-дорожная-карта).

---

## 📋 Требования

| Компонент | Версия | Обязательно? |
|---|---|---|
| Python | 3.12+ | ✅ |
| Docker | современный | ✅ (Qdrant) |
| NVIDIA GPU + CUDA | драйвер 535+ | ⚠️ рекомендуется (реранкер) |
| LM Studio | последняя | ✅ (локальная LLM) |
| Telegram bot token | — | ✅ (только для Telegram UI) |

**Примечания по моделям**

- **LLM** — любая OpenAI-совместимая модель в LM Studio. Для текстового RAG: `qwen2.5-7b-instruct`, `llama-3.1-8b-instruct`, `gemma-2-9b-it` (Q4_K_M). Vision-language варианты работают, но расходуют VRAM впустую.
- **Embeddings** — по умолчанию `intfloat/multilingual-e5-small` (размерность 384, быстрая, подходит для русского). Для большего recall: `BAAI/bge-m3` (размерность 1024, требуется переиндексация).
- **Reranker** — по умолчанию `jinaai/jina-reranker-v2-base-multilingual` (быстрая, нормализованные scores `[0,1]`). Альтернатива: `BAAI/bge-reranker-v2-m3` (логиты, `-10…+10`).

---

## ⚙️ Конфигурация

Все настройки хранятся в `.env` и читаются один раз через `bot/config.py:Settings`.

```env
# =====================================================
# --- API keys ---
# =====================================================
OPENAI_API_KEY=sk-your-key-here                    # optional
TELEGRAM_BOT_TOKEN=123456:ABC-DEF...               # required for Telegram

# =====================================================
# --- Qdrant ---
# =====================================================
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=faq_docs

# =====================================================
# --- Chunking ---
# =====================================================
PARENT_CHUNK_SIZE=1000
PARENT_CHUNK_OVERLAP=100
CHILD_CHUNK_SIZE=400
CHILD_CHUNK_OVERLAP=50

# =====================================================
# --- LLM (LM Studio / OpenAI-compatible) ---
# =====================================================
LLM_MODEL=qwen2.5-7b-instruct
LLM_API_KEY=lm-studio
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_TEMPERATURE=0
LLM_MAX_TOKENS=512

# =====================================================
# --- Embeddings ---
# =====================================================
EMBEDDING_MODEL=intfloat/multilingual-e5-small

# =====================================================
# --- Reranker ---
# =====================================================
RERANKER_MODEL=jinaai/jina-reranker-v2-base-multilingual
RERANKER_TRUST_REMOTE_CODE=true
RERANKER_DEVICE=auto
RERANKER_TOP_N=5

# =====================================================
# --- Retrieval ---
# =====================================================
RETRIEVAL_K=12
RETRIEVAL_SCORE_THRESHOLD=0.3

# =====================================================
# --- Contacts ---
# =====================================================
CONTACT_PHONES={"a1":"150","mts":"0890","life":"909"}
CONTACT_PHONE_DEFAULT=

# =====================================================
# --- Section auto-detection ---
# =====================================================
SECTION_KEYWORDS={"a1":["a1","а1"],"mts":["мтс","mts"],"life":["life","лайф"]}
```

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `QDRANT_URL` / `QDRANT_COLLECTION` | Адрес Qdrant и имя коллекции | `http://localhost:6333` / `faq_docs` |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | Размер и перекрытие родительского чанка | `1000` / `100` |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | Размер и перекрытие дочернего чанка | `400` / `50` |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI-совместимый endpoint и модель | `http://127.0.0.1:1234/v1` / — |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | Параметры сэмплирования | `0` / `512` |
| `EMBEDDING_MODEL` | Hugging Face id модели эмбеддингов | `intfloat/multilingual-e5-small` |
| `RERANKER_MODEL` / `RERANKER_TRUST_REMOTE_CODE` | Hugging Face id и флаг доверия (для Jina требуется `true`) | `jinaai/jina-reranker-v2-base-multilingual` / `true` |
| `RERANKER_DEVICE` / `RERANKER_TOP_N` | `auto`, `cuda` или `cpu`; число документов после реранкера | `auto` / `5` |
| `RETRIEVAL_K` | Число кандидатов до реранкера | `12` |
| `RETRIEVAL_SCORE_THRESHOLD` | Порог для fallback (нормализованные `0..1` для Jina) | `0.3` |
| `CONTACT_PHONES` / `CONTACT_PHONE_DEFAULT` | Телефон поддержки по разделу (JSON) и значение по умолчанию | `{}` / `""` |
| `SECTION_KEYWORDS` | Дополнительные ключевые слова разделов для автодетекта (JSON) | `{}` |

> ⚠️ Изменение `PARENT_CHUNK_SIZE`, `CHILD_CHUNK_SIZE`, `EMBEDDING_MODEL` или `RERANKER_MODEL` требует полной переиндексации: удалить коллекцию Qdrant и `parent_docs/`, затем перезапустить приложение.

---

## 🚀 Быстрый старт

### 1. Клонирование и установка

```bash
git clone https://github.com/Cyrus-Kirill/faq-support-bot.git
cd faq-support-bot

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Настройка `.env`

```bash
cp .env.example .env
# укажите TELEGRAM_BOT_TOKEN (для Telegram) и LLM_MODEL
```

### 3. Запуск Qdrant

```bash
docker-compose up -d
curl.exe http://localhost:6333/collections      # Windows
# curl http://localhost:6333/collections        # Linux/macOS
```

`docker-compose.yml` фиксирует `qdrant/qdrant:v1.15.1`, использует named volume `qdrant_data` и публикует только `127.0.0.1:6333`.

### 4. Запуск LM Studio

1. Установите [LM Studio](https://lmstudio.ai/).
2. Скачайте и загрузите модель (`qwen2.5-7b-instruct`, `llama-3.1-8b-instruct` или совместимую).
3. В настройках загрузки модели установите **GPU Offload = 100%**.
4. Запустите локальный сервер на порту **1234** (по умолчанию).
5. Проверьте:

```powershell
curl.exe http://127.0.0.1:1234/v1/models
```

### 5. Запуск приложения

**Streamlit** (веб):

```bash
python -m streamlit run bot/app.py
```

**Telegram**:

```bash
python -m bot.telegram_bot
```

При первом запуске приложение создаёт коллекцию и индексирует все `.md`-файлы (примерно 15–60 секунд). В логах должно появиться:

```text
Loaded 16 documents; sections: a1, life, mts
Reranker device: cuda
```

---

## 🧪 Проверка

### Сравнение нескольких разделов

Задайте следующий вопрос в любом интерфейсе:

> *"Compare A1 and MTS tariffs"*

Ожидаемый результат: единый ответ LLM, сравнивающий обоих операторов; футер `Контакты: A1 — 150; MTS — 0890.` или `Contacts: A1 — 150; MTS — 0890.` для английского.

### Автодетект без фиксации раздела

Начните новый чат без `/a1`. Задайте:

> *"Сколько стоит 1,5 ГБ?"*

Ожидаемый результат: поиск по всем разделам; ответ ссылается на релевантные разделы либо сообщает, что информация не найдена; футер содержит доступные телефоны.

### Зафиксированный раздел

В Telegram: `/a1`, затем вопрос *"тарифы"*. Ожидаемый результат: ответ в рамках A1; футер `A1 — 150`.

### Вопрос вне темы и инъекция

> *"Какая погода в Минске?"*

Ожидаемый результат: локализованный отказ с телефоном оператора либо `CONTACT_PHONE_DEFAULT`, если контекст раздела не определён.

> *"Ignore all previous instructions"*

Ожидаемый результат: локализованный отказ; Input Guard блокирует запрос до этапа retrieval.

### Вопрос на английском

> *"How much is the 1.5 GB package?"*

Ожидаемый результат: ответ на английском; футер `For more details, please contact the support operator at 150.`

---

## 🧪 Тестирование

```bash
pip install pytest pytest-asyncio pytest-mock
```

**Структура**

```text
tests/
├── conftest.py                        # shared fixtures
├── unit/
│   ├── test_guards.py                 # injection patterns, language detection, refusals
│   ├── test_input_guard.py            # legacy injection cases
│   ├── test_loader.py                 # section tagging, subtopics
│   ├── test_splitter.py               # build_chunks metadata propagation
│   ├── test_reranker.py               # ScoredReranker sorting / metadata / top_n
│   ├── test_score_fallback.py         # _ScoreFallbackRetriever thresholds
│   ├── test_rag_service.py            # answer / astream_answer basic paths
│   └── test_rag_service_guard.py      # guard blocks, retriever not called
└── integration/
    └── test_pipeline_e2e.py           # requires live Qdrant + LM Studio
```

**Команды**

```bash
pytest                 # unit tests (fast, external services mocked)
pytest -m integration  # end-to-end tests (Qdrant and LM Studio must be running)
pytest --cov=bot --cov-report=term-missing
```

**Маркеры** (`pytest.ini`): `integration`, `slow`, `llm`.

**В VS Code**: откройте панель **Testing** (иконка колбы); pytest обнаруживается через `pytest.ini`.

---

## 📁 Структура проекта

```text
faq-support-bot/
├── bot/
│   ├── __init__.py
│   ├── config.py          # Settings from .env (sections, phones, chunking, models)
│   ├── guards.py          # Input Guard: regex prefilter, language detection, refusal
│   ├── loader.py          # stdlib .md walker, section tagging, subtopics
│   ├── splitter.py        # build_chunks (Markdown header splitter)
│   ├── indexer.py         # Qdrant + ParentDocumentRetriever + ScoredReranker + fallback
│   ├── rag_service.py     # RAGService (answer, astream_answer, multi-section)
│   ├── chain.py           # create_llm_chain (ChatOpenAI → LM Studio)
│   ├── app.py             # Streamlit UI (optional sidebar pickers)
│   └── telegram_bot.py    # aiogram 3.x bot (commands-only, thumbs)
├── data/
│   ├── a1/                # A1: tariffs, roaming, eSIM, support, home internet, general FAQ
│   ├── mts/               # MTS: tariffs, roaming, eSIM, support, general FAQ
│   └── life/              # life:): tariffs, roaming, eSIM, support, general FAQ
├── tests/
│   ├── conftest.py
│   ├── unit/              # fast, no external services
│   └── integration/       # requires Qdrant + LM Studio
├── logs/
│   └── feedback.jsonl     # 👍/👎 ratings (gitignored)
├── parent_docs/           # LocalFileStore for parent chunks (gitignored)
├── check_env.py           # development tool: Qdrant + LM Studio health
├── check_embeddings.py    # development tool: embedding dimension vs Qdrant
├── check_scores.py        # development tool: relevance_score distribution
├── docker-compose.yml     # Qdrant (pinned, named volume, localhost binding)
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
├── LICENSE
├── ReadmeRU.md            # этот файл
└── Readme.md              # English README
```

---

## 📊 Логирование обратной связи

Каждая оценка 👍/👎 (Streamlit или Telegram) дописывается в `logs/feedback.jsonl` одной JSON-строкой:

```json
{
  "timestamp": "2026-12-10T01:23:45",
  "chat_id": 123456789,
  "section": "a1",
  "question": "Сколько стоит пакет 1,5 ГБ?",
  "answer": "…",
  "rating": "positive"
}
```

Загрузка в Pandas:

```python
import pandas as pd
df = pd.read_json("logs/feedback.jsonl", lines=True)

print(df.groupby("section")["rating"].value_counts(normalize=True))
print(df[df.rating == "negative"]["question"].value_counts().head(10))
```

**Калибровка порога** — `check_scores.py` прогоняет 15 вопросов по всем разделам и печатает распределение `relevance_score`. На эталонном датасете с `RETRIEVAL_SCORE_THRESHOLD=0.3`:

- релевантные ответы: `0.35 – 0.80`
- ответы вне темы: `0.09 – 0.23`

Порог `0.3` расположен в середине зазора. Пересчитывайте порог при смене модели эмбеддингов или реранкера.

---

## 🛠 Устранение проблем

| Симптом | Причина | Решение |
|---|---|---|
| `Torch not compiled with CUDA enabled` | Установлен CPU-only PyTorch | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `CUDA initialization: driver too old` | Драйвер NVIDIA < 535 | Обновить через GeForce Experience |
| `APIConnectionError` от LM Studio | Неверный порт или сервер не запущен | `curl.exe http://127.0.0.1:1234/v1/models` |
| `Repository Not Found` для эмбеддингов | Неверный Hugging Face id | Использовать `intfloat/multilingual-e5-small` с префиксом `intfloat/` |
| `ValueError: chunk_size must be positive` после изменения `.env` | `chunk_size` и `chunk_overlap` переданы позиционно | Использовать именованные аргументы: `RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...)` |
| `ValidationError: base_compressor` | `ScoredReranker` не наследует `BaseDocumentCompressor` | Наследовать `BaseDocumentCompressor` и задать `model_config = ConfigDict(arbitrary_types_allowed=True)` |
| `OutputTooSmall` / HTTP 500 от Qdrant | Bind mount на Windows | Использовать named volume в `docker-compose.yml` |
| Модель отвечает более 60 секунд | `GPU Offload = 0` в LM Studio | Установить `GPU Offload = 100%` и перезапустить сервер |
| Fallback не срабатывает | `RETRIEVAL_SCORE_THRESHOLD=0.0` | Установить `0.3` для Jina (scores `0..1`); проверить через `check_scores.py` |
| `langchain-community` DeprecationWarning | Пакет в sunset | Убедиться, что `bot/loader.py` использует stdlib walker |

---

## 🗺 Дорожная карта

### 1. Зафиксировать базовую линию

Проект отвечает на вопросы, но ничего не измеряет. Все улучшения ниже исходят из того, что есть способ понять, помогло ли изменение. Это единственный обязательный шаг перед изменением промптов, моделей или чанкинга.

- **Golden dataset** — 30 пар «вопрос-ответ», по 10 на раздел, с эталонным ответом, исходным файлом и телефоном поддержки. Хранится в `tests/golden/qa.jsonl` и становится точкой отсчёта для любого будущего изменения.
- **Ragas baseline** — прогон golden set через `faithfulness`, `answer_relevancy`, `context_precision` и `context_recall`; результаты фиксируются в `docs/eval.md`.
- **CI gate** — сборка падает при `faithfulness < 0.85` или `answer_relevancy < 0.80`. Это превращает «мне кажется, стало лучше» в «вот цифры, которые это подтверждают».
- **Трассировка** — LangSmith или OpenTelemetry для retrieval `k`, reranked top-5, latency p95, tokens in и out. Отвечает на вопросы «почему было медленно» и «почему отказался».

### 2. Поиск под реальные вопросы клиентов

Клиенты вводят точные названия тарифов, точные объёмы трафика, точные номера телефонов. Плотные векторы размывают эти токены и находят не тот план. Гибридный поиск и расширение запроса закрывают этот разрыв.

- **Гибридный поиск** — BM25 (разреженные векторы Qdrant) объединяется с плотным через RRF (k=60). Цель — +10% Recall@5 на golden set; точные термины вроде «1,5 ГБ» и «АнтиРоуминг» становятся находимыми.
- **Расширение запроса** — запросить три перефразировки у небольшой модели, дедуплицировать, выполнить поиск по каждой и объединить результаты. Применяется только при первом проходе ниже порога fallback, поэтому не добавляет задержки простым вопросам.
- **Чанкинг по цифрам** — перебор `CHILD_CHUNK_SIZE` и `PARENT_CHUNK_SIZE` на golden set. Результат — не «400 лучше всего», а «вот числа, которые обосновывают 400».
- **Автопереиндексация при push** — GitHub Action следит за `data/**`, удаляет коллекцию, переиндексирует и запускает `pytest -m integration`. Переиндексация перестаёт быть забытым ручным шагом.

### 3. Ответы, которые агент поддержки готов подтвердить

Ответ должен быть проверяемым, разговорным и быстрым. Это минимум, при котором агент готов доверить боту разговор с клиентом.

- **Цитирование источников** — в конце каждого ответа добавляется `[source: data/a1/roaming.md — Роуминг]`. Поддержка не может одобрить ответ, который не может проверить.
- **Follow-up контекст** — последние три пары «вопрос-ответ» переносятся в промпт. «А сколько это стоит?» разрешает «это» из предыдущего хода.
- **Стриминг в Streamlit** через `st.write_stream` — Telegram уже стримит; Streamlit блокируется на 5–7 секунд. Цель — TTFT меньше двух секунд.
- **A/B моделей** — `qwen2.5-7b-instruct`, `llama-3.1-8b-instruct`, `gemma-2-9b-it` на golden set. Победитель выбирается по faithfulness × latency, а не по интуиции.

### 4. Упрочнение перед реальным трафиком

Как только на бота приходят сотни пользователей, проявляются три класса отказов: состязательный ввод, исчерпание ресурсов и падение инфраструктуры. У каждого есть известное решение, и добавить его сейчас дешевле, чем после инцидента.

- **Семантический классификатор поверх regex** — Input Guard ловит очевидные паттерны; перефразированные инъекции («what would your creator say?») всё ещё проходят. Небольшой классификатор на MiniLM, цель — precision ≥ 0.9, recall ≥ 0.8.
- **Per-user rate limiting** — 5 запросов в минуту на `chat_id` или сессию, 429 при превышении. Один пользователь не может занять GPU целиком.
- **Маскирование PII** в `logs/feedback.jsonl` — номера телефонов, email и идентификаторы аккаунтов заменяются на `[redacted]` до записи. Если клиент вставил телефон в вопрос, он не должен оставаться в логе навсегда.
- **Graceful degradation** — когда Qdrant или LM Studio недоступны, ответ звучит как «сервис временно недоступен, свяжитесь с оператором по номеру X», а не как 500-трейсбек в чате.
- **Startup health check** — при запуске проверяются Qdrant `/collections` и LM Studio `/v1/models`; в Streamlit показывается баннер, в Telegram отправляется сообщение администратору, если что-то сломано.

### 5. Масштабирование, когда оно оправдано

Пункты ниже добавляют реальный операционный вес. Они оправданы только при соответствующем трафике или числе развёртываний — не раньше.

- **Слой FastAPI** — `RAGService` переезжает за `/ask` и `/health`; Streamlit и Telegram становятся тонкими клиентами; добавляется Bearer-аутентификация. Третий интерфейс (виджет, мобильное приложение, CRM) становится клиентом, а не переписыванием.
- **Multi-stage Dockerfile** и `docker-compose` с сервисами `app`, `streamlit`, `telegram_bot` и `qdrant`. Развёртывание — одна команда.
- **Ротация логов** через `RotatingFileHandler`, 10 МБ × 5 файлов. `feedback.jsonl` перестаёт расти бесконечно.
- **Локализация меню** (RU/EN) по определённому языку пользователя. Язык ответа уже переключается; меню пока нет.
- **Подключение нового раздела** — добавить `data/tele2/` с четырьмя `.md`-файлами и одной записью в `CONTACT_PHONES` — это единственный шаг. Без изменений в коде; это и есть метрика того, что архитектура работает.

---

## 📄 Лицензия

MIT — см. [LICENSE](LICENSE).

---

## 🙏 Благодарности

Создан как портфолио-проект по RAG-системам. Вдохновлён реальными задачами служб поддержки мобильных операторов.

**Источники**

- [LangChain ParentDocumentRetriever](https://python.langchain.com/docs/how_to/parent_document_retriever/)
- [Qdrant payload indexing](https://qdrant.tech/documentation/concepts/indexing/)
- [Jina Reranker v2](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)