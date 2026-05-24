import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project root = folder where this config.py lives
PROJECT_ROOT = Path(__file__).parent.resolve()

LLM_MODEL   = os.getenv("LLM_MODEL",   "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Always absolute paths — works no matter where you run scripts from
CHROMA_DB_PATH = str(PROJECT_ROOT / os.getenv("CHROMA_DB_PATH", "chroma_db").lstrip("./"))
DOCS_PATH      = str(PROJECT_ROOT / os.getenv("DOCS_PATH",      "my_documents").lstrip("./"))

COLLECTION_NAME = "personal_assistant_docs"

# Single source of truth for relevance — imported by ui.py and the debug scripts.
# ChromaDB returns a distance: lower = more similar. Best score below this = relevant.
RELEVANCE_THRESHOLD = 0.95
