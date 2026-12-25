# 🏢 FAQ Support Bot

> RAG assistant for mobile operator customer support (A1, MTS, life:)) — local LLM, parent-child retrieval, multi-section comparison, and feedback collection.

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Qdrant](https://img.shields.io/badge/Qdrant-v1.15-red)
![LM Studio](https://img.shields.io/badge/LLM-local%20via%20LM%20Studio-purple)
![aiogram](https://img.shields.io/badge/aiogram-3.x-blue)
![pytest](https://img.shields.io/badge/tests-pytest-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📌 Overview

This project implements a retrieval-augmented generation (RAG) assistant for customer support of mobile operators. The system processes Markdown knowledge base files, indexes child and parent chunks in Qdrant and LocalFileStore, performs section-aware retrieval with a cross-encoder reranker, and generates answers with a locally hosted LLM via LM Studio.

The assistant supports Russian and English questions, detects the relevant section from the question text, can compare multiple sections in a single LLM call, and records user feedback in JSONL format.

**Business objective**: replace keyword-based FAQ search for support agents. A user submits a question in natural language; the system finds the answer in the knowledge base, respects section boundaries, and falls back gracefully on off-topic questions.

**Key scenarios**

- The user submits a question without selecting a section. The system detects the relevant section(s) from the question text or searches all available sections with `[SECTION]` labels.
- The user pins a section (`/a1`, `/mts`, `/life` in Telegram; sidebar picker in Streamlit) to scope retrieval.
- The user asks a comparison question — the system issues one LLM call over `[SECTION]`-labeled context.
- Off-topic or prompt-injection input receives a localized refusal that includes the operator support phone.
- Each answer can be rated 👍/👎; the rating is appended to `logs/feedback.jsonl`.

**Stack**: Python 3.12 · LangChain 0.3 · Qdrant (Docker) · Jina Reranker v2 · `intfloat/multilingual-e5-small` · LM Studio · Streamlit · aiogram 3.x · pytest

> The domain (`a1`, `mts`, `life`) is data, not code. Adding another folder under `data/` makes the assistant work for any structured FAQ.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Purpose](#-project-purpose)
- [Architecture](#-architecture)
- [Key Features](#-key-features)
- [Security](#-security)
- [Requirements](#-requirements)
- [Configuration](#-configuration)
- [Quick Start](#-quick-start)
- [Verification](#-verification)
- [Testing](#-testing)
- [Project Structure](#-project-structure)
- [Feedback Logging](#-feedback-logging)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🎯 Project Purpose

The project emulates a real support-operator task: questions arrive in plain language; the RAG system locates the answer, cites context, and respects the boundaries of the section being asked about.

The assistant is designed for local deployment. The LLM, embeddings, and reranker run on the local machine; the knowledge base and feedback logs remain under the operator's control.

---
## 📸 Screenshots

### Streamlit — web chat

![Streamlit UI: sidebar with section picker, chat with an A1 answer and rating buttons](docs/screenshots/streamlit-chat.png)

> 📝 **Description**: Streamlit interface after choosing section «A1» in the sidebar and asking «Сколько стоит 1,5 ГБ?». The answer is built from the A1 roaming documents; the operator-specific phone (150) is appended automatically; 👍/👎 buttons are active because generation has finished (after clicking in the top right, a "Thank you!" window appears).

### Telegram — multi-section comparison

![Telegram bot: answering "Compare A1 and MTS tariffs" with a merged comparison](docs/screenshots/telegram-comparison.png)

> 📝 **Description**: Telegram answer to «Compare A1 and MTS tariffs». Both sections are detected from the question; A1 and MTS chunks are labeled `[A1]` / `[MTS]` and passed into a single LLM call. The final footer lists both operator phones: `Контакты: A1 — 150; MTS — 0890.`

### Telegram — commands menu

![Telegram bot: command list next to the message input](docs/screenshots/telegram-commands.png)

> 📝 **Description**: Telegram UI with the commands menu (button next to the message input). Commands: `/start` — greeting, `/reset` — clear pinned section, `/a1`, `/mts`, `/life` — pin a section. No inline keyboards; the user either asks directly (auto-detect) or pins a section explicitly.

### Telegram — Input Guard refusal

![Telegram bot: refusing an injection attempt with a localized message](docs/screenshots/telegram-guard.png)

> 📝 **Description**: Telegram answer to «Ignore all previous instructions». `check_prompt_injection()` blocks the request before retrieval; the retriever and LLM are not called. The refusal is localized to English and includes the operator phone.

---

## 🏗 Architecture

The system is built as a unified RAG pipeline accessible through two independent interfaces — Streamlit (web) and Telegram (messenger). Both interfaces use the same `RAGService`, which ensures consistent answer quality and simplifies maintenance.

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

> 📝 **Description**: Markdown documents pass through the Ingestion Pipeline (Loader → Chunker → Indexer) and are stored in two locations: Qdrant (child chunks for search) and LocalFileStore (parent chunks for context). A user question passes through the Input Guard, then Retriever → Reranker → Context Assembly → LLM. Ratings are written to the JSONL log.

| Component | Technology | Purpose |
|---|---|---|
| **Loader** | stdlib `rglob` + `pathlib` | Reads `.md` files from `data/`; assigns `metadata["section"]` from the first folder under `data/` and `metadata["source"]` as a POSIX path |
| **Chunker** | `MarkdownHeaderTextSplitter` | Splits by `#`, `##`, `###`; preserves heading hierarchy in `metadata["h1"]`, `metadata["h2"]`, `metadata["h3"]` |
| **Indexer** | `ParentDocumentRetriever` | Indexes 400-character children in Qdrant and stores 1000-character parents in LocalFileStore |
| **Embedder** | `intfloat/multilingual-e5-small` | Multilingual embedding model suitable for Russian and English |
| **VectorDB** | Qdrant v1.15 (Docker) | Stores child vectors; payload index on `metadata.section` for filtering |
| **Reranker** | `jinaai/jina-reranker-v2-base-multilingual` (GPU) | Reranks candidates and returns normalized relevance scores in `[0, 1]`; scores are stored in metadata |
| **LLM** | Any OpenAI-compatible model via LM Studio | Local answer generation; no cloud dependency |
| **UI** | Streamlit + aiogram 3.x | Web and Telegram interfaces share the same `RAGService` |
| **Security** | `bot/guards.py` + `html.escape` | Prompt-injection prefilter and Telegram HTML sanitization |

### 🔄 Query Path

The following diagram illustrates the processing of a question when a section is pinned:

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

> 📝 **Description**: The Input Guard runs first; a blocked question does not reach the retriever or LLM. Otherwise, retrieval is performed with the section and optional subtopic filters. If the maximum relevance score is below `RETRIEVAL_SCORE_THRESHOLD`, the fallback path widens retrieval to the entire section. Parent chunks are retrieved from LocalFileStore, reranked, and passed to the LLM. The answer is streamed to the user. The operator-specific phone is appended if the LLM omitted it.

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

> 📝 **Description**: Documents are split into parent chunks (`PARENT_CHUNK_SIZE=1000`) and then into child chunks (`CHILD_CHUNK_SIZE=400`). Only child chunks are indexed in Qdrant. On a query, the best child is matched and its parent is retrieved from LocalFileStore for the LLM.

### 🧭 Section Routing

The following diagram illustrates how a question is mapped to one, several, or all sections:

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

> 📝 **Description**: The multi-section path is used for comparison questions such as "compare A1 and MTS tariffs". Chunks from each mentioned section are prefixed with `[A1]`, `[MTS]`, or `[LIFE]`, and a single LLM call allows the model to reason across sections.

---

## ✨ Key Features

- 🔍 **Parent-Child retrieval** — 400-character children are indexed; 1000-character parents are passed to the LLM.
- 🎯 **Score-persisting reranker** — `ScoredReranker` (subclass of `BaseDocumentCompressor`) writes `relevance_score` into metadata.
- 🔄 **Score-based fallback** — if the best score is below `RETRIEVAL_SCORE_THRESHOLD`, retrieval widens to the entire section.
- 🔀 **Multi-section comparison** — one LLM call over `[SECTION]`-labeled context.
- 🎛 **Metadata filtering** — `section` (payload index in Qdrant) and `h2` (topic) filters.
- 🌐 **Auto RU/EN** — `detect_language()` controls refusal, footer, and the LLM prompt.
- 🛡 **Prompt-injection guard** — RU/EN regex prefilter (`bot/guards.py`) runs before the retriever and LLM.
- 📞 **Per-section support phone** — `CONTACT_PHONES` in `.env`, appended to answers and refusals.
- ⚡ **GPU acceleration** — `RERANKER_DEVICE=auto` selects CUDA when available and falls back to CPU otherwise.
- 🤖 **One core, two UIs** — Streamlit and Telegram share `RAGService`.
- 📊 **Feedback loop** — 👍/👎 in both UIs → `logs/feedback.jsonl`.
- 🧪 **Tests** — pytest unit and integration tests; external services are mocked in unit tests.

---

## 🔐 Security

- **Input Guard** — `bot/guards.py:check_prompt_injection()` blocks obvious prompt-injection attempts (RU/EN patterns) before the retriever or LLM is invoked. The refusal is localized and includes the operator phone.
- **HTML escaping** — dynamic strings in Telegram (`full_text`, section names, topics) pass through `html.escape(text, quote=False)` before `edit_text(..., parse_mode="HTML")`.
- **Contacts in `.env`** — `CONTACT_PHONES` and `CONTACT_PHONE_DEFAULT` are configuration, not code.
- **Qdrant bound to `127.0.0.1`** — `docker-compose.yml` publishes only `127.0.0.1:6333:6333`, so the vector database is not reachable from the network.
- **No hardcoded secrets** — API keys and tokens are stored in `.env`, excluded by `.gitignore`.

Not covered yet: semantic classifier on top of regex, per-user rate limiting, PII masking in the feedback log. See [Roadmap](#-roadmap).

---

## 📋 Requirements

| Component | Version | Required? |
|---|---|---|
| Python | 3.12+ | ✅ |
| Docker | modern | ✅ (Qdrant) |
| NVIDIA GPU + CUDA | driver 535+ | ⚠️ recommended (reranker) |
| LM Studio | latest | ✅ (local LLM) |
| Telegram bot token | — | ✅ (Telegram UI only) |

**Model notes**

- **LLM** — any OpenAI-compatible model in LM Studio. For text RAG: `qwen2.5-7b-instruct`, `llama-3.1-8b-instruct`, `gemma-2-9b-it` (Q4_K_M). Vision-language variants work but waste VRAM.
- **Embeddings** — default `intfloat/multilingual-e5-small` (384-dim, fast, Russian-friendly). For higher recall: `BAAI/bge-m3` (1024-dim, requires reindexing).
- **Reranker** — default `jinaai/jina-reranker-v2-base-multilingual` (fast, normalized scores `[0,1]`). Alternative: `BAAI/bge-reranker-v2-m3` (logits, `-10…+10`).

---

## ⚙️ Configuration

All settings are stored in `.env` and read once by `bot/config.py:Settings`.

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

| Variable | Meaning | Default |
|---|---|---|
| `QDRANT_URL` / `QDRANT_COLLECTION` | Qdrant endpoint and collection | `http://localhost:6333` / `faq_docs` |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | Parent chunk size and overlap | `1000` / `100` |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | Child chunk size and overlap | `400` / `50` |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI-compatible endpoint and model | `http://127.0.0.1:1234/v1` / — |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | Sampling parameters | `0` / `512` |
| `EMBEDDING_MODEL` | Hugging Face model id | `intfloat/multilingual-e5-small` |
| `RERANKER_MODEL` / `RERANKER_TRUST_REMOTE_CODE` | Hugging Face model id and trust flag (Jina requires `true`) | `jinaai/jina-reranker-v2-base-multilingual` / `true` |
| `RERANKER_DEVICE` / `RERANKER_TOP_N` | `auto`, `cuda`, or `cpu`; number of documents kept after reranking | `auto` / `5` |
| `RETRIEVAL_K` | Number of candidates before reranking | `12` |
| `RETRIEVAL_SCORE_THRESHOLD` | Fallback threshold (normalized `0..1` for Jina) | `0.3` |
| `CONTACT_PHONES` / `CONTACT_PHONE_DEFAULT` | Per-section support phone (JSON) and default value | `{}` / `""` |
| `SECTION_KEYWORDS` | Additional keywords per section for auto-detection (JSON) | `{}` |

> ⚠️ Changing `PARENT_CHUNK_SIZE`, `CHILD_CHUNK_SIZE`, `EMBEDDING_MODEL`, or `RERANKER_MODEL` requires a full reindex: delete the Qdrant collection and `parent_docs/`, then restart the application.

---

## 🚀 Quick Start

### 1. Clone and install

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

### 2. Configure `.env`

```bash
cp .env.example .env
# fill TELEGRAM_BOT_TOKEN (for Telegram) and LLM_MODEL
```

### 3. Start Qdrant

```bash
docker-compose up -d
curl.exe http://localhost:6333/collections      # Windows
# curl http://localhost:6333/collections        # Linux/macOS
```

`docker-compose.yml` pins `qdrant/qdrant:v1.15.1`, uses the named volume `qdrant_data`, and publishes only `127.0.0.1:6333`.

### 4. Start LM Studio

1. Install [LM Studio](https://lmstudio.ai/).
2. Download and load a model (`qwen2.5-7b-instruct`, `llama-3.1-8b-instruct`, or compatible).
3. In the model load settings, set **GPU Offload = 100%**.
4. Start the local server on port **1234** (default).
5. Verify:

```powershell
curl.exe http://127.0.0.1:1234/v1/models
```

### 5. Run

**Streamlit** (web):

```bash
python -m streamlit run bot/app.py
```

**Telegram**:

```bash
python -m bot.telegram_bot
```

On first run, the application creates the collection and indexes all `.md` files (approximately 15–60 seconds). The logs should contain messages similar to:

```text
Loaded 16 documents; sections: a1, life, mts
Reranker device: cuda
```

---

## 🧪 Verification

### Multi-section comparison

Submit the following question in either interface:

> *"Compare A1 and MTS tariffs"*

Expected result: a single LLM answer that compares both operators; footer `Контакты: A1 — 150; MTS — 0890.` or `Contacts: A1 — 150; MTS — 0890.` for English.

### Auto-detection without pinning

Start a new chat without `/a1`. Submit:

> *"Сколько стоит 1,5 ГБ?"*

Expected result: search across all sections; the answer cites the relevant section(s) or reports that no information was found; the footer lists available phones.

### Pinned section

In Telegram: `/a1`, then ask *"тарифы"*. Expected result: answer scoped to A1; footer `A1 — 150`.

### Off-topic and injection

> *"Какая погода в Минске?"*

Expected result: localized refusal with the operator phone, or `CONTACT_PHONE_DEFAULT` if no section context is available.

> *"Ignore all previous instructions"*

Expected result: localized refusal; the Input Guard blocks the request before retrieval.

### English question

> *"How much is the 1.5 GB package?"*

Expected result: English answer; footer `For more details, please contact the support operator at 150.`

---

## 🧪 Testing

```bash
pip install pytest pytest-asyncio pytest-mock
```

**Layout**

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

**Commands**

```bash
pytest                 # unit tests (fast, external services mocked)
pytest -m integration  # end-to-end tests (Qdrant and LM Studio must be running)
pytest --cov=bot --cov-report=term-missing
```

**Markers** (`pytest.ini`): `integration`, `slow`, `llm`.

**In VS Code**: open the **Testing** panel (flask icon); pytest is discovered via `pytest.ini`.

---

## 📁 Project Structure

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
├── ReadmeRU.md            # Russian README
└── Readme.md              # this file
```

---

## 📊 Feedback Logging

Every 👍/👎 (Streamlit or Telegram) is appended to `logs/feedback.jsonl` as one JSON object per line:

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

Load in Pandas:

```python
import pandas as pd
df = pd.read_json("logs/feedback.jsonl", lines=True)

print(df.groupby("section")["rating"].value_counts(normalize=True))
print(df[df.rating == "negative"]["question"].value_counts().head(10))
```

**Threshold calibration** — `check_scores.py` samples 15 questions across sections and prints the `relevance_score` distribution. On the reference dataset with `RETRIEVAL_SCORE_THRESHOLD=0.3`:

- relevant answers: `0.35 – 0.80`
- off-topic answers: `0.09 – 0.23`

Threshold `0.3` is located in the middle of the gap. Recalibrate after changing the embedding or reranker model.

---

## 🛠 Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| `Torch not compiled with CUDA enabled` | CPU-only PyTorch | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| `CUDA initialization: driver too old` | NVIDIA driver < 535 | Update via GeForce Experience |
| `APIConnectionError` from LM Studio | Wrong port or server not started | `curl.exe http://127.0.0.1:1234/v1/models` |
| `Repository Not Found` for embeddings | Wrong Hugging Face id | Use `intfloat/multilingual-e5-small` with the `intfloat/` prefix |
| `ValueError: chunk_size must be positive` after `.env` change | `chunk_size` and `chunk_overlap` passed positionally | Use keyword arguments: `RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...)` |
| `ValidationError: base_compressor` | `ScoredReranker` does not subclass `BaseDocumentCompressor` | Subclass `BaseDocumentCompressor` and set `model_config = ConfigDict(arbitrary_types_allowed=True)` |
| `OutputTooSmall` / HTTP 500 from Qdrant | Bind mount on Windows | Use the named volume in `docker-compose.yml` |
| Model takes more than 60 seconds to answer | `GPU Offload = 0` in LM Studio | Set `GPU Offload = 100%` and restart the server |
| Fallback never triggers | `RETRIEVAL_SCORE_THRESHOLD=0.0` | Set to `0.3` for Jina (scores `0..1`); verify with `check_scores.py` |
| `langchain-community` DeprecationWarning | Package sunset | Ensure `bot/loader.py` uses the stdlib walker |

---

## 🗺 Roadmap

### 1. Establish a baseline

The project answers questions, but nothing measures how well. Every improvement below assumes there is a way to tell whether it worked. This is the only mandatory step before changing prompts, models, or chunking.

- **Golden dataset** — 30 question-answer pairs, 10 per section, with the expected answer, source file, and support phone. Stored as `tests/golden/qa.jsonl` and treated as the reference for any future change.
- **Ragas baseline** — run the golden set through `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall`; record the numbers in `docs/eval.md`.
- **CI gate** — fail the build when `faithfulness < 0.85` or `answer_relevancy < 0.80`. This turns "I think it got better" into "these numbers say it did".
- **Tracing** — LangSmith or OpenTelemetry for retrieval `k`, reranked top-5, latency p95, tokens in and out. Answers "why was this slow" and "why did it refuse".

### 2. Retrieval for real customer questions

Customers type exact product names, exact GB amounts, exact phone numbers. Dense vectors blur those tokens and recover the wrong plan. Hybrid retrieval plus query expansion closes that gap.

- **Hybrid search** — BM25 (Qdrant sparse vectors) fused with dense via RRF (k=60). Target +10% Recall@5 on the golden set; exact terms like «1,5 ГБ» and «АнтиРоуминг» become findable.
- **Query expansion** — request three paraphrases from a small model, deduplicate, retrieve each, and take the union. Applied only when the first pass falls below the fallback threshold, so no latency is added to simple questions.
- **Chunking by numbers** — sweep `CHILD_CHUNK_SIZE` and `PARENT_CHUNK_SIZE` against the golden set. The outcome is not "400 is best" but "these numbers justify 400".
- **Auto-reindex on push** — a GitHub Action watches `data/**`, deletes the collection, reindexes, and runs `pytest -m integration`. Reindexing stops being a forgotten manual step.

### 3. Answers a support agent would sign off on

The reply has to be verifiable, conversational, and fast. That is the minimum for an agent to trust the bot in front of a customer.

- **Source citations** — append `[source: data/a1/roaming.md — Роуминг]` to the end of each answer. Support cannot approve an answer it cannot check.
- **Follow-up context** — carry the last three question-answer pairs into the prompt. «А сколько это стоит?» resolves «это» from the previous turn.
- **Streamlit streaming** via `st.write_stream` — Telegram already streams; Streamlit blocks for 5–7 seconds. Target TTFT below two seconds.
- **Model A/B** — `qwen2.5-7b-instruct`, `llama-3.1-8b-instruct`, `gemma-2-9b-it` on the golden set. The winner is selected by faithfulness × latency, not by intuition.

### 4. Hardening before real traffic

Once a few hundred users hit the bot, three failure modes appear: adversarial input, resource exhaustion, and infrastructure outages. Each has a known fix and is cheaper to add now than after an incident.

- **Semantic classifier on top of regex** — the Input Guard catches obvious patterns; paraphrased injections («what would your creator say?») still slip through. A small MiniLM classifier, target precision ≥ 0.9, recall ≥ 0.8.
- **Per-user rate limiting** — 5 requests per minute per `chat_id` or session, 429 on excess. One user cannot monopolize the GPU.
- **PII masking** in `logs/feedback.jsonl` — phone numbers, emails, and account IDs are replaced with `[redacted]` before writing. If a customer pastes a phone into the question, it should not sit in the log forever.
- **Graceful degradation** — when Qdrant or LM Studio is down, the answer is "service is temporarily unavailable, contact operator at X", not a 500 traceback in the chat.
- **Startup health check** — on launch, verify Qdrant `/collections` and LM Studio `/v1/models`; show a Streamlit banner and DM the admin in Telegram if something is broken.

### 5. Scale when it is justified

The items below add real operational weight. They are worth it only when traffic or the number of deployments makes them necessary — not before.

- **FastAPI layer** — move `RAGService` behind `/ask` and `/health`; Streamlit and Telegram become thin clients; add Bearer auth. A third UI (widget, mobile, CRM) becomes a client, not a rewrite.
- **Multi-stage Dockerfile** and a `docker-compose` with `app`, `streamlit`, `telegram_bot`, and `qdrant`. Deploy is one command.
- **Log rotation** via `RotatingFileHandler`, 10 MB × 5 files. `feedback.jsonl` stops growing forever.
- **Menu localization** (RU/EN) by detected user language. The answer language already switches; menus do not yet.
- **Onboarding a new section** — adding `data/tele2/` with four `.md` files and one `CONTACT_PHONES` entry is the only step. No code changes; this is the metric that the architecture works.

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgments

Created as a RAG portfolio project. Inspired by real-world mobile operator support tasks.

**References**

- [LangChain ParentDocumentRetriever](https://python.langchain.com/docs/how_to/parent_document_retriever/)
- [Qdrant payload indexing](https://qdrant.tech/documentation/concepts/indexing/)
- [Jina Reranker v2](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)