# 🏢 FAQ Support Bot

> RAG assistant for mobile operator customer support (A1, MTS, life:)) with a local LLM, parent-child retrieval, and feedback collection.

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Qdrant](https://img.shields.io/badge/Qdrant-vector--db-red)
![LM Studio](https://img.shields.io/badge/LLM-Ministral%203B-purple)
![Telegram](https://img.shields.io/badge/telegram-aiogram%203.x-blue)

## 🎯 What is this?

A bot that answers typical customer questions based on internal regulations and instructions. It emulates a real business task: a support operator receives a stream of questions, and the RAG system instantly finds the answer in the knowledge base and cites the source.

**Key Scenarios**:

- The user selects a section (`A1` / `MTS` / `life:)`) and a specific topic (tariffs, roaming, eSIM, support).
- The bot displays the full text of the selected topic and prompts the user to ask a question.
- The answer is generated **locally** (Ministral 3B via LM Studio) — no data is sent to the cloud.
- The user's 👍/👎 rating is saved to a structured log for quality analysis.

## 🏗 Architecture

The system is built as a **unified RAG pipeline**, accessible through two independent interfaces — Streamlit (web) and Telegram (messenger). Both use the shared `RAGService`, guaranteeing consistent answer quality and simplifying maintenance.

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
        FS[("LocalFileStore<br/><b>parents · 1500 chars</b>")]
    end

    subgraph RETRIEVAL["🔍 Retrieval & Generation"]
        direction TB
        R["Retriever<br/><i>filter: operator + h2</i>"]
        RR["Reranker<br/><i>bge-reranker-v2-m3 (GPU)</i>"]
        CTX["Context Assembly<br/><i>top-5 parent chunks</i>"]
        LLM["LLM<br/><i>Ministral 3B via LM Studio</i>"]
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
    UI --> R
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
> 📝 **Description**: Full system diagram. Markdown documents pass through the Ingestion Pipeline (Loader → Chunker → Indexer) and are stored in two places: Qdrant (small child chunks for search) and LocalFileStore (large parent chunks for context). The user interacts via Streamlit or Telegram, the query goes to the Retriever, then the Reranker, context is assembled, and passed to the LLM. Ratings are written to the log.

Component	Technology	Purpose
Loader	DirectoryLoader + TextLoader	Reads .md files from data/, tags them by folder name
Splitter	MarkdownHeaderTextSplitter → ParentDocumentRetriever	Preserves heading hierarchy, indexes small children, serves large parents
Embedder	sentence-transformers/all-MiniLM-L6-v2	Fast and lightweight, works on CPU/GPU
VectorDB	Qdrant (Docker)	Payload index on metadata.operator and metadata.h2 for fast filtering
Reranker	BAAI/bge-reranker-v2-m3 (on GPU)	Accuracy on paraphrased questions
LLM	Ministral 3B Reasoning (GGUF Q4) via LM Studio	Fully local, no cloud dependency
UI	Streamlit + Aiogram 3.x	Web and Telegram from a single pipeline
---

### 🔄 Query Path

What happens when a user types "How much is Drive Unlim?" while in the "Roaming" topic:

```mermaid
sequenceDiagram
    autonumber
    participant U as 👤 User
    participant UI as 💬 UI<br/>(Streamlit/Telegram)
    participant RS as 🧩 RAGService
    participant QD as 💾 Qdrant
    participant FS as 📁 LocalFileStore
    participant RR as 🎯 Reranker<br/>(GPU)
    participant LLM as 🤖 Ministral 3B

    U->>UI: "How much is Drive Unlim?"
    UI->>RS: answer(question, operator="a1", subtopic="Roaming")
    RS->>QD: search k=12 · filter(operator=a1, h2=Roaming)
    QD-->>RS: 12 child chunks
    alt No children in subtopic
        RS->>QD: fallback: search k=12 · filter(operator=a1)
        QD-->>RS: 12 child chunks (entire section)
    end
    RS->>FS: lookup parents by child IDs
    FS-->>RS: parent chunks (1500 chars)
    RS->>RR: rerank 12 → top 5
    RR-->>RS: 5 best parents
    RS->>LLM: prompt(context, question)
    LLM-->>RS: stream tokens
    RS-->>UI: astream()
    UI-->>U: typing… → final answer
    U->>UI: 👍 / 👎
    UI->>UI: append to logs/feedback.jsonl
```

>📝 **Description**: The path of a single query. RAGService searches for child chunks in Qdrant with the operator and subtopic filter. If the subtopic is empty, a fallback triggers (searching the entire section). Child chunk IDs are used to fetch parent texts from LocalFileStore. Then the reranker keeps the top 5, which are sent to the LLM, and the answer is streamed to the user. The rating is saved to the log.


---

### 🌳 Parent-Child Retrieval (Small-to-Big)

```mermaid
flowchart TD
    subgraph Indexing["⚙️ Indexing Phase (Offline)"]
        direction TB
        Doc["📄 Document: data/a1/roaming.md"]
        
        Parent["📦 PARENT Chunk (1500 chars)<br/>- Roaming 500 MB: 48.50 BYN<br/>- Roaming 1.5 GB: 69.50 BYN<br/>- Roaming 3 GB: 109.50 BYN"]
        
        Child1["🔹 Child 1 (400 chars)<br/>- Roaming 500 MB: 48.50 BYN<br/>- Roaming 1.5 GB: 69.50 BYN"]
        Child2["🔹 Child 2 (400 chars)<br/>- Roaming 3 GB: 109.50 BYN<br/>- Roaming TOP 1 GB: 21.00 BYN"]
        Child3["🔹 Child 3 (400 chars)<br/>- Roaming TOP 5 GB: 48.00 BYN"]
        
        DB[("💾 Qdrant<br/>Stores child vectors + payload<br/>(operator, h2)")]
        
        Doc -->|"MarkdownHeaderTextSplitter<br/>(Parent: 1500 chars)"| Parent
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child1
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child2
        Parent -->|"RecursiveCharacterTextSplitter<br/>(Child: 400 chars)"| Child3
        
        Child1 --> DB
        Child2 --> DB
        Child3 --> DB
    end

    subgraph Querying["🔍 Query Phase (Online)"]
        direction TB
        Query["❓ User Query:<br/>'How much is 1.5 GB?'"]
        Match["🎯 Matched Child (ID #42)"]
        Store[("📁 LocalFileStore<br/>(Stores Parent texts)")]
        Context["📄 Full Parent Context<br/>(1500 chars for LLM)"]
        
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

> 📝 **Description**: Parent-Child Retrieval scheme. The source document is split into parent chunks (1500 chars), then each parent is split into children (400 chars). Only child vectors with metadata are indexed in Qdrant. On a query, the exact child chunk is found (high precision), and its parent text is retrieved via the child ID from LocalFileStore. This full parent context (high recall) is passed to the LLM.

---

### 🧭 Multi-level Navigation (UX)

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

>📝 **Description**: UX flow for navigation. The user starts by choosing a section (A1, MTS, life:)). Then they see a compact screen with a "Choose topic" button. Clicking it opens a list of topics (h2 headings). After selecting a topic, the bot shows the full text and prompts for a question. Once answered and rated, the user returns to the compact screen to continue without using the /start command.

---
## ✨ Key Features

    🔍 Parent-Child Retrieval — search runs on small chunks (400 chars), while the LLM receives parent chunks (1500 chars) — a balance of precision and context.

    🎛 Metadata Filtering — three levels: section → topic (h2) → specific question.

    🔄 Fallback retrieval — if nothing is found in the selected subtopic, the search automatically expands to the entire operator section.

    ⚡ GPU Acceleration — reranker runs on CUDA, response time is 3–7 seconds.

    📊 Feedback Collection — 👍/👎 in both interfaces, logs saved to logs/feedback.jsonl.

    🤖 Unified RAG Service — Streamlit and Telegram use the same pipeline (DRY principle).

---

## 📋 Требования

| Компонент | Версия | Обязательно? |
|---|---|---|
| Python | 3.12+ | ✅ |
| Docker | любой современный | ✅ (для Qdrant) |
| NVIDIA GPU + CUDA | 535+ драйвер | ⚠️ рекомендуется (для реранкера) |
| LM Studio | последняя | ✅ (для локальной LLM) |
| OpenAI API key | — | 🔵 опционально (если хотите облачную LLM) |

---

## 🚀 Быстрый старт

### 1. Клонирование и установка

```bash
git clone https://github.com/Cyrus-Kirill/faq-support-bot.git
cd faq-support-bot
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Настройка окружения

Скопируйте `.env.example` в `.env` и заполните:

```env
TELEGRAM_BOT_TOKEN=123456:ABC-DEF...
OPENAI_API_KEY=sk-...              # опционально
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=faq_docs
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

### 3. Запуск Qdrant

```bash
docker-compose up -d
# Проверка:
curl.exe http://localhost:6333/collections
```

### 4. Запуск LM Studio

1. Установите [LM Studio](https://lmstudio.ai/).
2. Скачайте `Ministral-3-3B-Reasoning-GGUF Q4_K_M` (или любую другую Instruct-модель).
3. В настройках загрузки модели поставьте **GPU Offload = 100%**.
4. Запустите локальный сервер на порту **1234** (или измените `base_url` в `bot/chain.py`).
5. Проверка: `curl.exe http://127.0.0.1:1234/v1/models`.

### 5. Запуск приложения

**Streamlit** (веб-интерфейс):
```bash
python -m streamlit run bot/app.py
```

**Telegram-бот**:
```bash
python -m bot.telegram_bot
```

> При первом запуске произойдёт индексация документов — займёт 15–60 секунд. Следите за логами: `✅ Загружено N документов. Найдено разделов: a1, life, mts.`

---

## 🧪 Проверка сценария

### В Telegram

1. `/start` → выберите раздел (**A1**).
2. Нажмите **Выберите тему** → выберите, например, «Роуминг».
3. Бот покажет полный текст темы и попросит задать вопрос.
4. Спросите: *«Сколько стоит пакет 1,5 ГБ?»* → ответ из документов.
5. Нажмите **👍** — оценка сохранится в чате.
6. Нажмите **Выберите тему** в новом сообщении — можно продолжить с той же темой или сменить.

### В Streamlit

1. Кнопки на старте → выберите **МТС**.
2. В сайдбаре выберите тему → её текст появится сверху.
3. Задайте вопрос в чате → ответ + кнопки 👍/👎.

### Проверка fallback

Выберите тему **eSIM** и спросите: *«Сколько стоит тариф Драйв Анлим?»*. Прямо в теме eSIM этого нет, но благодаря fallback бот найдёт информацию в тарифах того же оператора.

### Проверка отказа

Спросите: *«Какая погода в Минске?»* — только тогда бот ответит: *«Свяжитесь с оператором»*.

---

## 📁 Структура проекта

```
faq-support-bot/
├── bot/
│   ├── config.py          # Загрузка переменных из .env
│   ├── loader.py          # DirectoryLoader + тегирование по папкам
│   ├── splitter.py        # Markdown-чанкинг + метаданные
│   ├── indexer.py         # Qdrant + ParentDocumentRetriever + reranker
│   ├── rag_service.py     # Единый сервис «вопрос → ответ»
│   ├── chain.py           # PromptBuilder + LLM (LM Studio)
│   ├── app.py             # Streamlit UI
│   └── telegram_bot.py    # Aiogram-бот
├── data/
│   ├── a1/                # Знания по A1
│   ├── mts/               # Знания по МТС
│   └── life/              # Знания по life:)
├── logs/
│   └── feedback.jsonl     # Логи оценок 👍/👎
├── docker-compose.yml     # Qdrant
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📊 Логирование обратной связи

Каждая оценка сохраняется в `logs/feedback.jsonl` одной JSON-строкой:

```json
{
  "timestamp": "2026-12-10T01:23:45",
  "chat_id": 123456789,
  "operator": "a1",
  "subtopic": "Роуминг",
  "question": "Сколько стоит пакет 1,5 ГБ?",
  "answer": "...",
  "rating": "positive"
}
```

Формат JSONL удобен для последующей загрузки в Pandas:

```python
import pandas as pd
df = pd.read_json("logs/feedback.jsonl", lines=True)
print(df.groupby("operator")["rating"].value_counts())
```

Это готовый инструмент **evaluation в продакшене** — можно отслеживать, какие темы отвечают плохо, и точечно улучшать базу знаний.

---

## 🛠 Возможные проблемы

| Симптом | Причина | Решение |
|---|---|---|
| `Torch not compiled with CUDA enabled` | Установлен CPU-вариант PyTorch | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `CUDA initialization: driver too old` | Драйвер NVIDIA < 535 | Обновить через GeForce Experience |
| `APIConnectionError` от LM Studio | Не тот порт или сервер не запущен | Проверить `curl.exe http://127.0.0.1:1234/v1/models` |
| `BUTTON_DATA_INVALID` в Telegram | `callback_data` > 64 байт | Использовать индексы, а не тексты подтем |
| Модель отвечает > 60 сек | GPU Offload = 0 в LM Studio | Выставить 100% в настройках модели, Restart Server |

---

## 🗺 Дальнейшие шаги

- [ ] **Evaluation-фреймворк** — Ragas или TruLens для автоматической оценки качества.
- [ ] **A/B-тестирование** — сравнение Ministral 3B vs Gemma 4 E4B vs GPT-4o-mini на одних и тех же вопросах.
- [ ] **Мультиязычность** — автоматическое определение языка вопроса и ответ на нём же.
- [ ] **Цитирование источников** — в конце ответа показывать пользователю ссылку на файл-первоисточник.
- [ ] **Health-check при старте** — если Qdrant или LM Studio недоступны, бот предупредит админа в Telegram.

---

## 📄 Лицензия

MIT — используйте свободно в учебных и коммерческих целях.

---

## 🙏 Благодарности

Проект создан как учебное портфолио по RAG-системам. Вдохновлён реальными задачами служб поддержки мобильных операторов.