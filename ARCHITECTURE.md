# 🤖 Local Personal Assistant — Architecture

A fully local AI assistant with RAG (Retrieval-Augmented Generation), document Q&A,
accurate data analysis, and live portfolio valuation — running on your own machine.

---

## 📁 Project Structure

```
local-personal-assistant/
│
├── .env                  # Settings: model names, paths
├── config.py             # Loads .env, provides absolute paths to all scripts
│
├── ingest.py             # Reads documents → chunks → embeddings → ChromaDB
├── assistant.py          # Terminal chat interface
├── ui.py                 # Browser UI (Streamlit) — main interface
├── portfolio.py          # Live stock valuation via Yahoo Finance
│
├── diagnose.py           # Debug: inspect stored chunks & similarity scores
├── check_scores.py       # Debug: test relevance scores for questions
│
├── requirements.txt      # Python dependencies
├── README.md             # Setup guide
├── ARCHITECTURE.md       # This file
│
├── my_documents/         # 📂 DROP YOUR FILES HERE (PDF, Word, TXT, MD, CSV, Excel)
├── chroma_db/            # 🗄️ Auto-generated vector store (embeddings on disk)
└── venv/                 # Python 3.12 virtual environment
```

---

## 🧩 Core Components

| Component | Role | Technology |
|-----------|------|------------|
| **Ollama** | Runs the AI models locally | Ollama server (port 11434) |
| **llama3.2:1b** | The LLM — generates answers | Meta's model via Ollama |
| **nomic-embed-text** | Converts text → vectors | Embedding model via Ollama |
| **ChromaDB** | Stores & searches document vectors | Local file-based DB |
| **LlamaIndex** | Orchestrates the RAG pipeline | Python framework |
| **Streamlit** | Browser-based chat UI | Python web framework |
| **pandas** | Accurate math on CSV/Excel data | Data library |
| **yfinance** | Live stock prices from the internet | Yahoo Finance API |

---

## 🏗️ System Architecture

```
┌───────────────────────────────────────────────────────────────────────┐
│                          YOUR COMPUTER                                  │
│                                                                         │
│  ┌─────────────────┐         ┌──────────────────────────────────────┐  │
│  │   Browser UI    │         │          Ollama Server               │  │
│  │   (ui.py)       │◄───────►│   (localhost:11434)                  │  │
│  │   Streamlit     │         │   ┌────────────────────────────────┐ │  │
│  │  localhost:8501 │         │   │  llama3.2:1b   (chat/answers)  │ │  │
│  └────────┬────────┘         │   │  nomic-embed-text (vectors)    │ │  │
│           │                  │   └────────────────────────────────┘ │  │
│           │                  └──────────────────────────────────────┘  │
│           │                                                             │
│           ▼                                                             │
│  ┌─────────────────┐         ┌──────────────────┐                      │
│  │   ChromaDB      │         │  pandas / yfinance│                      │
│  │  (chroma_db/)   │         │  (math + prices)  │                      │
│  │  vector store   │         └────────┬─────────┘                      │
│  └─────────────────┘                  │                                │
│                                        │ (internet for prices)          │
└────────────────────────────────────────┼──────────────────────────────┘
                                          ▼
                                  ┌────────────────┐
                                  │ Yahoo Finance  │
                                  │  (live prices) │
                                  └────────────────┘
```

---

## 🔄 Data Flow 1: Document Ingestion (one-time per file)

```
   YOUR FILE (PDF / Word / TXT / CSV / Excel)
            │
            ▼
   ┌──────────────────┐
   │   ingest.py      │
   │                  │
   │  PDF  → pymupdf  │   extract clean text
   │  CSV  → pandas   │   rows → text + computed summary
   │  DOCX → python-docx
   └────────┬─────────┘
            │
            ▼
   Split into chunks (512 tokens each)
            │
            ▼
   nomic-embed-text  →  converts each chunk to a vector [0.2, 0.8, ...]
            │
            ▼
   ┌──────────────────┐
   │    ChromaDB      │  saved to chroma_db/ on disk (permanent)
   └──────────────────┘
```

---

## 🔄 Data Flow 2: Asking a Question (the routing brain)

```
            YOU ASK A QUESTION
                    │
                    ▼
        ┌───────────────────────┐
        │  What kind of mode?   │
        └───────────┬───────────┘
                    │
   ┌────────────────┼────────────────┬──────────────────┐
   ▼                ▼                 ▼                  ▼
📊 Analyze     🔒 Force RAG      Normal (auto)      💰 Portfolio
"analyze all"  "search in rag"   (default)          button click
   │                │                 │                  │
   ▼                ▼                 ▼                  ▼
pandas         retrieve top-3   embed question      portfolio.py
summary        chunks always    + check score       + yfinance
(no LLM,                              │              live prices
 instant)                             ▼                  │
   │                          score < 0.95 ?             ▼
   │                          ┌──────┴──────┐       compute P/L
   │                         YES            NO       (accurate)
   │                          │              │            │
   │                          ▼              ▼            │
   │                    📄 RAG answer   🧠 LLM general    │
   │                    (from docs)     knowledge         │
   │                          │              │            │
   └──────────────┬───────────┴──────────────┴────────────┘
                  ▼
          Display answer in chat
```

---

## 🎯 Answer Modes Explained

| Mode | Trigger | What it does | Best for |
|------|---------|--------------|----------|
| **Normal RAG** | (default) | Searches docs, answers if relevant (score < 0.95) | "What's my CIBIL score?" |
| **Force RAG** 🔒 | Toggle OR type `search in rag` | Always searches docs, ignores score | Borderline lookups |
| **Analyze All** 📊 | Toggle OR type `analyze all` | Shows pandas-computed totals (no LLM) | Summaries, totals |
| **Portfolio** 💰 | Sidebar button | Live stock prices → real profit/loss | Investment value |
| **Plain Chat** 🧠 | (auto, when not in docs) | LLM general knowledge | "Who is CM of TN?" |

---

## ⚙️ Configuration (`.env`)

```ini
LLM_MODEL=llama3.2:1b          # Chat model (1B = fast on weak CPUs)
EMBED_MODEL=nomic-embed-text    # Embedding model
CHROMA_DB_PATH=./chroma_db      # Where vectors are stored
DOCS_PATH=./my_documents        # Where your files live
```

---

## 🚀 How to Run

### Prerequisites (one-time)
```powershell
# 1. Ollama must be installed (https://ollama.com)
# 2. Pull the models (one-time)
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

### Every time you use the app

**Step 1 — Start Ollama** (usually auto-runs in background; if not):
```powershell
ollama serve
```

**Step 2 — Activate the virtual environment:**
```powershell
cd C:\Users\kcsra\Documents\Projects\local-personal-assistant
venv\Scripts\activate
```

**Step 3 — Choose your interface:**

```powershell
# Option A — Browser UI (recommended, full features)
streamlit run ui.py
#   → opens http://localhost:8501

# Option B — Terminal chat
python assistant.py
```

### Adding new documents
```powershell
# 1. Copy files into my_documents/  (or use the UI uploader)
# 2. Re-build the vector store:
python ingest.py
```

### Standalone portfolio valuation (terminal)
```powershell
python portfolio.py
#   or for a specific file:
python portfolio.py "my_documents/YourTransactions.csv"
```

### Debugging tools
```powershell
python diagnose.py        # See what's stored in ChromaDB + sample chunks
python check_scores.py    # Test similarity scores for sample questions
```

---

## 📦 Supported File Types

| Format | Extension | Reader | Notes |
|--------|-----------|--------|-------|
| PDF | `.pdf` | pymupdf | Handles compressed/Chrome PDFs (not scanned images) |
| Word | `.docx` | python-docx | |
| Text | `.txt` | built-in | |
| Markdown | `.md` | built-in | |
| CSV | `.csv` | pandas | Handles multi-line fields, computes summaries |
| Excel | `.xlsx`, `.xls` | pandas + openpyxl | Multi-sheet support |

---

## 🧠 Key Design Decisions

1. **Why a 1B model?** The hardware (i7-7500U, no GPU, 16GB RAM) processes prompts
   at only ~10 tokens/sec. The 1B model fits in RAM and responds reasonably fast.

2. **Why pandas for totals instead of the LLM?** Small LLMs are bad at math and
   misread numbers. pandas computes exact totals instantly.

3. **Why yfinance for profit/loss?** A transaction history can't show current value —
   we need live market prices to compute real gains.

4. **Why a relevance threshold (0.95)?** To decide when a question is actually about
   your documents vs. general knowledge. Below 0.95 = use docs; above = use LLM.

---

## 🔒 Privacy

- **100% local** — your documents and chat never leave your machine.
- The **only** internet use is fetching stock prices (yfinance), and only when you
  click the Portfolio button. Disable by simply not using that feature.
```
