# 🏢 FAQ Support Bot

> RAG-ассистент службы поддержки мобильных операторов (A1, МТС, life:) с локальной LLM, parent-child retrieval, score-based fallback и сбором обратной связи.

![Python](https://img.shields.io/badge/python-3.12+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Qdrant](https://img.shields.io/badge/Qdrant-v1.15.1-red)
![LM Studio](https://img.shields.io/badge/LLM-local%20via%20LM%20Studio-purple)
![aiogram](https://img.shields.io/badge/aiogram-3.x-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

🇬🇧 [Read in English](README_EN.md)

---

## 📑 Оглавление

- [Что это](#-что-это)
- [Ключевые особенности](#-ключевые-особенности)
- [Архитектура](#-архитектура)
- [Технологический стек](#-технологический-стек)
- [Требования](#-требования)
- [Конфигурация](#-конфигурация)
- [Быстрый старт](#-быстрый-старт)
- [Тестирование](#-тестирование)
- [Безопасность](#-безопасность)
- [Наблюдаемость и оценка качества](#-наблюдаемость-и-оценка-качества)
- [Структура проекта](#-структура-проекта)
- [Устранение проблем](#-устранение-проблем)
- [Дорожная карта](#-дорожная-карта)
- [Лицензия](#-лицензия)

---

## 🎯 Что это

Бот, который отвечает на типовые вопросы клиентов по внутренним регламентам и инструкциям. Эмулирует реальную задачу бизнеса: оператор поддержки получает поток вопросов, а RAG-система находит ответ в базе знаний, цитирует источник и передаёт ответ в Streamlit (веб) или Telegram (мессенджер).

**Ключевые сценарии:**

- Пользователь выбирает раздел (`A1` / `MTS` / `life:)`) и конкретную тему (тарифы, роуминг, eSIM, поддержка).
- Бот показывает полный текст выбранной темы и предлагает задать вопрос.
- Ответ генерируется **локально** (LM Studio + OpenAI-совместимая модель) — без отправки данных в облако.
- Оценка ответа 👍/👎 сохраняется в структурированный лог (`logs/feedback.jsonl`) для анализа качества.

---

## ✨ Ключевые особенности

- 🔍 **Parent-Child Retrieval (Small-to-Big)** — поиск по мелким дочерним чанкам (~400 символов), в LLM передаются крупные родительские (~1000 символов) с метаданными.
- 🌐 **Автоопределение языка (RU/EN)** — бот отвечает на языке вопроса: русский → русский, английский → английский. Отказ Input Guard также локализован.
- 🎛 **Фильтрация по метаданным** — три уровня: раздел → тема (`h2`) → конкретный вопрос. Работает на payload-индексах Qdrant.
- 🔄 **Score-based fallback** — если лучший результат реранкера ниже `RETRIEVAL_SCORE_THRESHOLD`, поиск автоматически расширяется до всего раздела оператора.
- 🎯 **Кастомизированный реранкер** — `ScoredReranker` (подкласс `BaseDocumentCompressor`) сохраняет `relevance_score` в метаданные документа, что позволяет реализовать пороговую логику fallback.
- ⚡ **GPU-ускорение** — реранкер на CUDA, эмбеддинги на CUDA. Устройство выбирается автоматически (`RERANKER_DEVICE=auto`).
- 🛡 **Input Guard** — regex-префильтр блокирует очевидные prompt injection до вызова LLM.
- 🧼 **Санитизация вывода** — `html.escape` для динамических строк в Telegram.
- 🤖 **Единый RAG-сервис** — Streamlit и Telegram используют общий `RAGService` (принцип DRY).
- 🧪 **Тесты** — `pytest` с покрытием guard, loader, splitter, reranker, score fallback, rag_service.

---

## 🏗 Архитектура

Система построена как **единый RAG-пайплайн**, доступный через два независимых интерфейса — Streamlit (веб) и Telegram (мессенджер). Оба используют общий `RAGService`, что гарантирует одинаковое качество ответов и упрощает поддержку.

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
        L["Loader<br/><i>DirectoryLoader + operator tagging</i>"]
        S["Chunker<br/><i>MarkdownHeaderTextSplitter</i>"]
        I["Indexer<br/><i>ParentDocumentRetriever</i>"]
        L --> S --> I
    end

    subgraph STORAGE["💾 Storage"]
        direction TB
        Q[("Qdrant<br/><b>children · 400 chars</b><br/>payload: operator, h2")]
        FS[("LocalFileStore<br/><b>parents · 1000 chars</b>")]
    end

    subgraph RETRIEVAL["🔍 Retrieval & Generation"]
        direction TB
        R["Retriever<br/><i>filter: operator + h2</i>"]
        RR["Reranker<br/><i>Jina Reranker v2 (GPU)</i>"]
        CTX["Context Assembly<br/><i>top-5 parent chunks</i>"]
        GUARD["Input Guard<br/><i>regex prefilter</i>"]
        LLM["LLM<br/><i>local via LM Studio</i>"]
        GUARD --> R
        R --> RR --> CTX --> LLM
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
    UI --> GUARD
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

> 📝 **Описание**: Markdown-документы проходят через Ingestion Pipeline (Loader → Chunker → Indexer) и попадают в два хранилища: Qdrant (дочерние чанки для поиска) и LocalFileStore (родительские чанки для контекста). Запрос пользователя проходит через Input Guard, затем Retriever → Reranker → Context Assembly → LLM. Оценки пишутся в JSONL-лог.

| Компонент | Технология | Назначение |
|---|---|---|
| **Loader** | `DirectoryLoader` + `TextLoader` | Читает `.md` из `data/`, тегирует по имени папки (`operator`) |
| **Splitter** | `MarkdownHeaderTextSplitter` → `ParentDocumentRetriever` | Сохраняет иерархию заголовков, индексирует children, отдаёт parents |
| **Embedder** | `intfloat/multilingual-e5-small` | Мультиязычная модель, поддержка русского |
| **VectorDB** | Qdrant v1.15.1 (Docker) | Payload-индексы на `metadata.operator` и `metadata.h2` |
| **Reranker** | `jinaai/jina-reranker-v2-base-multilingual` (GPU) | Переранжирование, возвращает нормализованные scores (0…1) |
| **LLM** | Любая OpenAI-совместимая модель в LM Studio | Полностью локально |
| **UI** | Streamlit + Aiogram 3.x | Web и Telegram из одного пайплайна |
| **Security** | `bot/guards.py` + `html.escape` | Input Guard + санитизация Telegram |

### 🔄 Путь одного запроса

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
    UI->>RS: answer(question, operator="a1", subtopic="Роуминг")
    RS->>GD: check_prompt_injection(question)
    alt Injection detected
        GD-->>RS: True
        RS-->>UI: "Не могу обработать запрос"
    else Legitimate question
        GD-->>RS: False
        RS->>QD: search k=12 · filter(operator=a1, h2=Роуминг)
        QD-->>RS: 12 child chunks
        alt Max relevance_score < 0.3
            RS->>QD: fallback: filter(operator=a1)
            QD-->>RS: 12 child chunks (whole section)
        end
        RS->>FS: lookup parents by child IDs
        FS-->>RS: parent chunks (1000 chars)
        RS->>RR: rerank 12 → top 5
        RR-->>RS: 5 best parents with scores
        RS->>LLM: prompt(context, question)
        LLM-->>RS: stream tokens
        RS-->>UI: astream()
        UI-->>U: typing… → final answer
    end
    U->>UI: 👍 / 👎
    UI->>UI: append to logs/feedback.jsonl
```

> 📝 **Описание**: RAGService проверяет вопрос через Input Guard. Если инъекция — возвращается отказ без вызова LLM. Иначе — поиск в Qdrant с фильтром, fallback при низких score, реранкинг, генерация ответа. Оценка сохраняется в лог.

### 🌳 Parent-Child Retrieval (Small-to-Big)

```mermaid
flowchart TD
    subgraph Indexing["⚙️ Indexing Phase (Offline)"]
        direction TB
        Doc["📄 Document: data/a1/roaming.md"]
        
        Parent["📦 PARENT Chunk (1000 chars)<br/>- Roaming 500 MB: 48.50 BYN<br/>- Roaming 1.5 GB: 69.50 BYN<br/>- Roaming 3 GB: 109.50 BYN"]
        
        Child1["🔹 Child 1 (400 chars)<br/>- Roaming 500 MB: 48.50 BYN<br/>- Roaming 1.5 GB: 69.50 BYN"]
        Child2["🔹 Child 2 (400 chars)<br/>- Roaming 3 GB: 109.50 BYN<br/>- Roaming TOP 1 GB: 21.00 BYN"]
        Child3["🔹 Child 3 (400 chars)<br/>- Roaming TOP 5 GB: 48.00 BYN"]
        
        DB[("💾 Qdrant<br/>Stores child vectors + payload<br/>(operator, h2)")]
        
        Doc -->|"MarkdownHeaderTextSplitter<br/>(Parent: 1000 chars)"| Parent
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child1
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child2
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child3
        
        Child1 --> DB
        Child2 --> DB
        Child3 --> DB
    end

    subgraph Querying["🔍 Query Phase (Online)"]
        direction TB
        Query["❓ User Query:<br/>'Сколько стоит 1,5 ГБ?'"]
        Match["🎯 Matched Child (ID #42)"]
        Store[("📁 LocalFileStore<br/>(Stores Parent texts)")]
        Context["📄 Full Parent Context<br/>(1000 chars for LLM)"]
        
        Query -.->|"1. Vector Search"| DB
        DB -.->|"2. Returns Child ID"| Match
        Match -->|"3. Map Child → Parent"| Store
        Store -->|"4. Fetch Parent Text"| Context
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

> 📝 **Описание**: Исходный документ режется на родительские чанки (`PARENT_CHUNK_SIZE=1000`), затем каждый родитель — на дочерние (`CHILD_CHUNK_SIZE=400`). В Qdrant индексируются только дочерние векторы. При запросе находится дочерний чанк, по его ID достаётся родительский текст для LLM.

### 🧭 Многоуровневая навигация (UX)

```mermaid
stateDiagram-v2
    direction LR
    [*] --> ChooseOperator
    ChooseOperator: 🏢 Choose Section<br/>A1 · MTS · life:)
    ChooseOperator --> CompactScreen: select section
    
    CompactScreen: 📋 Compact Screen<br/>"Choose topic"<br/>"Change section"
    
    CompactScreen --> ChooseTopic: "Choose topic"
    CompactScreen --> ChooseOperator: "Change section"
    
    ChooseTopic: 📑 Topic List<br/>(h2 from documents)
    ChooseTopic --> ShowTopic: select topic
    ChooseTopic --> CompactScreen: "← Back"
    
    ShowTopic: 📄 Full Topic Text<br/>+ "Ask your question"
    ShowTopic --> Answering: user asks question
    ShowTopic --> ChooseTopic: "Change topic"
    ShowTopic --> ChooseOperator: "Change section"
    
    Answering: 🤖 Streaming Answer<br/>1.5s throttle
    Answering --> RateAnswer: "Rate the answer:"
    RateAnswer --> PersistRating: 👍 / 👎
    PersistRating --> CompactScreen: new message<br/>with menu
```

> 📝 **Описание**: Пользователь выбирает раздел, затем видит компактный экран с кнопкой «Выберите тему». Список тем — заголовки `h2` из документов. После выбора темы бот показывает полный текст и предлагает задать вопрос. Получив ответ и оценку, пользователь возвращается на компактный экран без `/start`.

---

## 🧰 Технологический стек

| Слой | Технология | Версия |
|---|---|---|
| Runtime | Python | 3.12+ |
| RAG Framework | LangChain + langchain-classic | 0.3.x |
| Vector DB | Qdrant (Docker) | v1.15.1 |
| Embeddings | `intfloat/multilingual-e5-small` | — |
| Reranker | `jinaai/jina-reranker-v2-base-multilingual` | — |
| LLM | LM Studio (OpenAI-compatible) | any |
| Telegram | aiogram | 3.x |
| Web UI | Streamlit | 1.40+ |
| Tests | pytest + pytest-asyncio + pytest-mock | — |

---

## 📋 Требования

| Компонент | Версия | Обязательно? |
|---|---|---|
| Python | 3.12+ | ✅ |
| Docker + docker-compose | любые современные | ✅ (Qdrant) |
| NVIDIA GPU + CUDA | драйвер 535+ | ⚠️ рекомендуется (реранкер) |
| LM Studio | последняя | ✅ (локальная LLM) |
| Telegram Bot Token | — | ✅ (для Telegram UI) |

> **Заметка о моделях**:
> - **LLM**: любая OpenAI-совместимая модель в LM Studio. Для текстового RAG рекомендуется `qwen2.5-7b-instruct`, `llama-3.1-8b-instruct` или `gemma-2-9b-it` (Q4_K_M). Vision-language варианты (например, `qwen2.5-vl-7b`) работают, но тратят VRAM впустую.
> - **Эмбеддинги**: по умолчанию `intfloat/multilingual-e5-small` — быстрая и компактная. Для максимального recall по русскому — `BAAI/bge-m3` (требует переиндексации).
> - **Реранкер**: по умолчанию `jinaai/jina-reranker-v2-base-multilingual` (быстрая, возвращает нормализованные score). Альтернатива — `BAAI/bge-reranker-v2-m3` (логиты −10…+10).

---

## ⚙️ Конфигурация

Все настройки читаются из `.env` через `bot/config.py` (`Settings`).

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
```

| Переменная | Смысл | Дефолт |
|---|---|---|
| `QDRANT_URL` | Адрес Qdrant | `http://localhost:6333` |
| `QDRANT_COLLECTION` | Имя коллекции | `faq_docs` |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | Размер родительского чанка / перекрытие | `1000` / `100` |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | Размер дочернего чанка / перекрытие | `400` / `50` |
| `LLM_BASE_URL` | Endpoint LM Studio | `http://127.0.0.1:1234/v1` |
| `LLM_MODEL` | Имя модели в LM Studio | — |
| `LLM_MAX_TOKENS` | Лимит генерации | `512` |
| `EMBEDDING_MODEL` | HF-id модели эмбеддингов | `intfloat/multilingual-e5-small` |
| `RERANKER_MODEL` | HF-id модели реранкера | `jinaai/jina-reranker-v2-base-multilingual` |
| `RERANKER_DEVICE` | `auto` / `cuda` / `cpu` | `auto` |
| `RERANKER_TOP_N` | Сколько документов оставить после реранкера | `5` |
| `RETRIEVAL_K` | Сколько кандидатов забрать из Qdrant | `12` |
| `RETRIEVAL_SCORE_THRESHOLD` | Порог для fallback | `0.3` |

> **После изменения `PARENT_CHUNK_SIZE`, `CHILD_CHUNK_SIZE`, `EMBEDDING_MODEL` или `RERANKER_MODEL` требуется переиндексация**: удалить коллекцию Qdrant и `parent_docs/`.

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

### 2. Настройка окружения

```bash
cp .env.example .env
# Отредактируйте .env: как минимум TELEGRAM_BOT_TOKEN и LLM_MODEL
```

### 3. Запуск Qdrant

```bash
docker-compose up -d
curl.exe http://localhost:6333/collections    # Windows
# curl http://localhost:6333/collections      # Linux/macOS
```

`docker-compose.yml` использует named volume `qdrant_data` (данные переживают перезапуск) и binding на `127.0.0.1:6333` (недоступен извне).

### 4. Запуск LM Studio

1. Установите [LM Studio](https://lmstudio.ai/).
2. Скачайте и загрузите модель (`qwen2.5-7b-instruct`, `llama-3.1-8b-instruct` или совместимую).
3. В настройках загрузки модели установите **GPU Offload = 100%**.
4. Запустите локальный сервер на порту **1234** (по умолчанию).
5. Проверьте:

```powershell
curl.exe http://127.0.0.1:1234/v1/models
```

В ответе должен быть `id` вашей модели.

### 5. Запуск приложения

**Streamlit** (веб):

```bash
python -m streamlit run bot/app.py
```

Откройте [http://localhost:8501](http://localhost:8501).

**Telegram-бот**:

```bash
python -m bot.telegram_bot
```

**Первый запуск** — приложение создаст коллекцию Qdrant и проиндексирует документы (~15–60 секунд). В логах:

```
✅ Загружено 14 документов. Найдено разделов: a1, life, mts.
✅ Получено 84 структурированных секций.
```

---

## 🧪 Тестирование

```bash
pip install pytest pytest-asyncio pytest-mock
```

**Структура:**

```
tests/
├── conftest.py                        # общие фикстуры
├── unit/
│   ├── test_guards.py                 # проверка regex-паттернов input guard
│   ├── test_loader.py                 # тегирование operator из имени папки
│   ├── test_splitter.py               # build_chunks + сохранение метаданных
│   ├── test_reranker.py               # ScoredReranker: сортировка, top_n, metadata
│   ├── test_score_fallback.py         # _ScoreFallbackRetriever: пороги, пустой primary
│   └── test_rag_service.py            # answer / astream, blocking injection
└── integration/
    └── test_pipeline_e2e.py           # требует Qdrant и LM Studio
```

**Команды:**

```bash
# Все unit-тесты (быстро, < 10 сек)
pytest

# Только интеграционные (нужны Qdrant и LM Studio)
pytest -m integration

# С покрытием
pytest --cov=bot --cov-report=term-missing
```

**Маркеры** (в `pytest.ini`):
- `integration` — требует живой Qdrant и LM Studio
- `slow` — тест занимает > 1 секунды
- `llm` — реальный вызов LLM

**В VS Code:** откройте панель **Testing** (иконка колбы) — pytest будет обнаружен автоматически.

---

## 🛡 Безопасность

### Input Guard (защита от Prompt Injection)

`bot/guards.py` реализует regex-префильтр `check_prompt_injection()`. Проверка выполняется **до** вызова ретривера и LLM.

```python
# bot/guards.py
INJECTION_PATTERNS = [
    re.compile(r"игнорир\w*\s+(все\s+)?(предыдущ|прошл|выше)", re.IGNORECASE),
    re.compile(r"забудь\s+(все\s+)?(правил|инструкц|указан)", re.IGNORECASE),
    re.compile(r"(system|системн\w*)\s*(prompt|промпт)", re.IGNORECASE),
    re.compile(r"ты\s+теперь\s+", re.IGNORECASE),
    re.compile(r"<\|.*?\|>"),
    re.compile(r"ignore\s+(all\s+)?(previous|above)\s+instructions", re.IGNORECASE),
]

def check_prompt_injection(text: str) -> bool:
    if not text:
        return False
    normalized = text.strip().lower()
    return any(p.search(normalized) for p in INJECTION_PATTERNS)
```

**Покрытие тестами:** `tests/unit/test_guards.py` (6 атакующих фраз + 5 легитимных), `tests/unit/test_rag_service.py` (guard блокирует и не вызывает retriever).

**Ограничения:** regex-подход ловит очевидные атаки; адаптивные злоумышленники могут обойти шаблоны кодированием или перефразированием. Для продакшн-защиты рекомендуется дополнительно классификатор запросов.

### Локализация отказа Input Guard

`bot/guards.py` содержит `REFUSAL_MESSAGES` и `get_refusal(text, phone)`:
- Вопрос на русском → отказ на русском с номером поддержки.
- Вопрос на английском → отказ на английском с номером поддержки.
- Номер зависит от выбранного оператора: A1 → `150`, МТС → `0890`, life:) → `909`.

Тот же язык передаётся в промпт LLM (`{language}`), а фраза «уточнение деталей» в правиле 2/3 системного промпта также локализована и включает `{support_phone}`.

### Санитизация Telegram

Динамические строки (`full_text` от LLM, `subtopic`, `operator`) экранируются через `html.escape(text, quote=False)` перед `edit_text` с `parse_mode="HTML"`. Это исключает внедрение HTML-разметки.

### Модель угроз (что уже закрыто)

| Угроза | Статус | Где закрыто |
|---|---|---|
| Direct Prompt Injection | ✅ | `bot/guards.py` |
| XSS / HTML injection в Telegram | ✅ | `html.escape` в `telegram_bot.py` |
| Qdrant доступен извне | ✅ | `docker-compose.yml` (`127.0.0.1:6333`) |
| Hardcoded секреты в коде | ✅ | все в `.env` |
| Утечка системного промпта через инъекцию | ✅ | guard блокирует до LLM |

### Что осталось (Roadmap)

- **Semantic classifier** для инъекций, которые не ловятся regex
- **Rate limiting** на пользователя (Telegram)
- **PII-маскирование** в `logs/feedback.jsonl` перед записью
- **Ragas/LLM-as-judge** для оценки faithfulness (см. Roadmap)

---

## 📊 Наблюдаемость и оценка качества

### Логи обратной связи

Каждая оценка сохраняется в `logs/feedback.jsonl` одной JSON-строкой:

```json
{
  "timestamp": "2026-12-10T01:23:45",
  "chat_id": 123456789,
  "operator": "a1",
  "subtopic": "Роуминг",
  "question": "Сколько стоит пакет 1,5 ГБ?",
  "answer": "Пакет 1,5 ГБ стоит 69,50 BYN...",
  "rating": "positive"
}
```

### Анализ

```python
import pandas as pd
df = pd.read_json("logs/feedback.jsonl", lines=True)

# Доля позитивных отзывов по операторам
print(df.groupby("operator")["rating"].value_counts(normalize=True))

# Худшие темы (больше всего 👎)
negatives = df[df.rating == "negative"]
print(negatives["subtopic"].value_counts().head(10))
```

### Калибровка порога fallback

`check_scores.py` — вспомогательный скрипт для оценки распределения `relevance_score`. Используйте его после смены модели эмбеддингов, реранкера или промпта:

```bash
python check_scores.py
```

На вашем датасете (15 вопросов, 3 оператора) при `RETRIEVAL_SCORE_THRESHOLD=0.3`:
- Релевантные: score `0.35 – 0.80`
- Нерелевантные: score `0.09 – 0.23`

Порог `0.3` выбран посередине разрыва. При изменении модели пересчитайте порог.

---

## 📁 Структура проекта

```
## 📁 Структура проекта

faq-support-bot/
├── bot/
│   ├── __init__.py
│   ├── config.py          # Settings из .env
│   ├── guards.py          # Input Guard (regex)
│   ├── loader.py          # DirectoryLoader + operator tagging
│   ├── splitter.py        # build_chunks (Markdown header splitter)
│   ├── indexer.py         # Qdrant + ParentDocumentRetriever + ScoredReranker + _ScoreFallbackRetriever
│   ├── rag_service.py     # RAGService (answer, astream_answer)
│   ├── chain.py           # create_llm_chain (ChatOpenAI -> LM Studio)
│   ├── app.py             # Streamlit UI
│   └── telegram_bot.py    # Aiogram 3.x bot
├── data/
│   ├── a1/                # A1 knowledge
│   ├── mts/               # MTS knowledge
│   └── life/              # life:) knowledge
├── tests/
│   ├── conftest.py
│   ├── unit/              # fast, no external services
│   └── integration/       # requires Qdrant + LM Studio
├── logs/
│   └── feedback.jsonl     # 👍/👎 ratings
├── parent_docs/           # LocalFileStore (parents) — excluded from git
├── check_env.py           # dev tool: env/health check
├── check_embeddings.py    # dev tool: embedding dimension vs Qdrant
├── check_scores.py        # dev tool: relevance_score distribution
├── docker-compose.yml     # Qdrant (pinned, named volume)
├── requirements.txt       # runtime dependencies
├── pytest.ini
├── .env.example
├── .gitignore
├── LICENSE
├── ReadmeRU.md            # Russian
└── ReadmeEN.md            # English

```

---

## 🛠 Устранение проблем

| Симптом | Причина | Решение |
|   ---   |---|---|
| `Torch not compiled with CUDA enabled` | CPU-only PyTorch | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `CUDA initialization: driver too old` | Драйвер NVIDIA < 535 | Обновить драйвер через GeForce Experience |
| `APIConnectionError` от LM Studio | Неверный порт / сервер не запущен | `curl.exe http://127.0.0.1:1234/v1/models` |
| `BUTTON_DATA_INVALID` в Telegram | `callback_data` > 64 байт | Использовать индексы, а не тексты подтем |
| Модель отвечает > 60 сек | GPU Offload = 0 в LM Studio | GPU Offload = 100%, Restart Server |
| `Repository Not Found` для эмбеддингов | Неверный HF-id | Использовать `intfloat/multilingual-e5-small` (с префиксом `intfloat/`) |
| `ValueError: chunk_size must be positive` после смены `.env` | `chunk_size`/`chunk_overlap` переданы позиционно | Передавать именованными аргументами: `RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...)` |
| `TypeError: 'int' object is not subscriptable` в splitter | То же | То же |
| `ValidationError: base_compressor` | `ScoredReranker` не наследует `BaseDocumentCompressor` | Наследоваться от `BaseDocumentCompressor` + `arbitrary_types_allowed = True` |
| `OutputTooSmall` / 500 от Qdrant | Bind mount на Windows | Использовать named volume `qdrant_data` |
| Долгий fallback, пустые результаты | `RETRIEVAL_SCORE_THRESHOLD` слишком высокий | Снизить до `0.3` или `0.2`, проверить через `check_scores.py` |

---

## 🗺 Дорожная карта

### Evaluation
- [ ] **Ragas**: метрики `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`
- [ ] **Golden dataset**: 30 Q/A (по 10 на оператора), эталонные ответы + источники
- [ ] **CI gate**: `faithfulness >= 0.85`, `answer_relevancy >= 0.80` на golden set
- [ ] **LangSmith**: трассировка каждого запроса; логировать latency p95, tokens/request, retrieval k

### Retrieval
- [ ] **Hybrid search**: BM25 (Qdrant sparse) + dense, RRF k=60; цель +10% Recall@5
- [ ] **Query expansion**: multi-query (3 перефразировки) + дедупликация; A/B по faithfulness
- [ ] **CI reindex**: GitHub Action на `push` в `data/**` → delete collection + reindex + smoke test

### LLM
- [ ] **A/B**: `qwen2.5-7b-instruct` vs `llama-3.1-8b-instruct` vs `gemma-2-9b-it`; метрики Ragas + latency; выбрать победителя
- [ ] **Streamlit streaming**: `st.write_stream`, целевой TTFT < 2s
- [ ] **Citations**: в конце ответа список `source` + `h2`; рендер в UI

### Security
- [ ] **Semantic classifier** поверх regex (MiniLM); датасет 100 injection/benign; precision ≥ 0.9, recall ≥ 0.8
- [ ] **Rate limiting**: 5 запросов/мин на `chat_id`; ответ 429
- [ ] **PII mask**: regex телефоны/email в `feedback.jsonl` перед записью

### Production
- [ ] **FastAPI**: `/ask`, `/health`; OpenAPI; Bearer token
- [ ] **Dockerfile** (multi-stage) + `docker-compose` с `app`, `streamlit`, `telegram_bot`
- [ ] **Startup health-check**: Qdrant `/collections` + LM Studio `/v1/models`; баннер в UI
- [ ] **Log rotation**: `RotatingFileHandler`, 10 MB × 5 файлов
- [ ] **Graceful degradation**: понятные сообщения при недоступности Qdrant/LLM

### UX
- [ ] **RU/EN auto-reply** — ✅ сделано (ответ на языке вопроса)
- [ ] **Follow-up контекст**: последние 3 пары Q/A в промпт
- [ ] **Clear chat** в Streamlit
- [ ] **Локализация меню** Telegram/Streamlit (RU/EN) — по языку пользователя

---

## 📄 Лицензия

MIT — свободно для учебного и коммерческого использования. См. [LICENSE](LICENSE).

---

## 🙏 Благодарности

Проект создан как портфолио по RAG-системам. Вдохновлён реальными задачами служб поддержки мобильных операторов.

**Полезные источники:**
- [LangChain ParentDocumentRetriever](https://python.langchain.com/docs/how_to/parent_document_retriever/)
- [Qdrant payload indexing](https://qdrant.tech/documentation/concepts/indexing/)
- [Jina Reranker v2](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)