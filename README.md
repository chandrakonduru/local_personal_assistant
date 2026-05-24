# Local Personal Assistant

A fully local AI personal assistant with RAG (Retrieval-Augmented Generation) powered by Ollama + LlamaIndex + ChromaDB.

## Setup

### 1. Install Ollama
Download from https://ollama.com and install it.

### 2. Pull the required models
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 3. Activate the virtual environment
```bash
# Windows
venv\Scripts\activate
```

### 4. Start Ollama (keep this running in background)
```bash
ollama serve
```

---

## Usage

### Chat without documents (plain assistant)
```bash
python assistant.py
```

### Chat with your documents (RAG mode)
1. Drop your files into `./my_documents/`  
   Supported: `.pdf` `.docx` `.txt` `.md`

2. Ingest them into the vector store:
   ```bash
   python ingest.py
   ```

3. Start the assistant:
   ```bash
   python assistant.py
   ```

---

## Configuration

Edit `.env` to change models or paths:

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Change to `qwen2.5:7b` for smarter responses |
| `EMBED_MODEL` | `nomic-embed-text` | Best local embedding model |
| `CHROMA_DB_PATH` | `./chroma_db` | Where the vector DB is stored |
| `DOCS_PATH` | `./my_documents` | Where to put your files |

---

## Hardware Note
This setup is optimized for **CPU-only inference** on your i7-7500U with 16GB RAM.
- `llama3.2:3b` → ~4–6 tokens/sec, responsive
- `qwen2.5:7b` → ~2–3 tokens/sec, smarter answers
