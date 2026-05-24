"""
Streamlit Web UI for Local Personal Assistant with RAG
Run with:  streamlit run ui.py
"""

import os
import re
import shutil
import tempfile
from pathlib import Path

import chromadb
import requests
import streamlit as st
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

import config
from portfolio import value_portfolio, format_valuation_markdown

# Similarity threshold — chunks below this score are considered "not relevant"
# Score is distance: lower = more similar. 0.0 = perfect match, 2.0 = no match
RELEVANCE_THRESHOLD = 0.95

# Timeout in seconds — increased for slow CPU inference
REQUEST_TIMEOUT = 300.0

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chandra's Personal Assistant",
    page_icon="🤖",
    layout="wide",
)

# ── Helpers ────────────────────────────────────────────────────────────────────

def is_ollama_running() -> bool:
    """Check if Ollama server is reachable."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False

def warm_up_model():
    """Send a tiny request to force Ollama to load the model into RAM."""
    try:
        requests.post(
            "http://localhost:11434/api/generate",
            json={"model": config.LLM_MODEL, "prompt": "hi", "stream": False},
            timeout=60,
        )
    except Exception:
        pass

@st.cache_resource(show_spinner=False)
def get_llm():
    return Ollama(
        model=config.LLM_MODEL,
        request_timeout=REQUEST_TIMEOUT,
        system_prompt=(
            "You are a helpful personal assistant for Chandra. "
            "Answer questions clearly and concisely. "
            "When answering from documents, cite the relevant content. "
            "If you don't know something, say so honestly."
        ),
    )

@st.cache_resource(show_spinner=False)
def get_embed_model():
    return OllamaEmbedding(model_name=config.EMBED_MODEL)

def get_chroma_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    return client.get_or_create_collection(config.COLLECTION_NAME)

def get_doc_count():
    try:
        return get_chroma_collection().count()
    except Exception:
        return 0

def search_docs(question: str):
    """
    Search ChromaDB for relevant chunks.
    Returns (chunks_text, is_relevant, best_score).
    is_relevant = True only if at least one chunk is above the threshold.
    """
    collection = get_chroma_collection()
    embed = get_embed_model()

    # Convert question to vector
    question_vector = embed.get_text_embedding(question)

    # Search ChromaDB — returns distances (lower = more similar)
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=min(3, collection.count()),
        include=["documents", "distances"],
    )

    docs      = results["documents"][0]      # list of chunk texts
    distances = results["distances"][0]      # list of scores

    best_score = min(distances) if distances else 999
    is_relevant = best_score < RELEVANCE_THRESHOLD

    return docs, is_relevant, best_score


def answer_with_rag(question: str, chunks: list) -> str:
    """Send question + relevant document chunks to the LLM."""
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        f"Answer the question using ONLY the context below. "
        f"If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    llm = get_llm()
    response = llm.complete(prompt)
    return str(response)


def answer_with_llm(question: str, history: list) -> str:
    """Send question directly to LLM using full chat history."""
    llm = get_llm()
    response = llm.chat(history)
    return response.message.content


def get_summary_chunks():
    """
    Pull pre-computed summary chunks (type='summary') from ChromaDB if they exist.
    These are small and contain pandas-computed totals — fast for the LLM to read.
    Falls back to all chunks if no summaries are present.
    """
    collection = get_chroma_collection()
    data = collection.get(include=["documents", "metadatas"])
    summaries = [
        doc for doc, meta in zip(data["documents"], data["metadatas"])
        if meta and meta.get("type") == "summary"
    ]
    return summaries if summaries else data["documents"]


def answer_with_full_document(question: str) -> str:
    """
    Answer summary/total/profit questions by showing the pandas-computed summary DIRECTLY.

    We deliberately do NOT route the numbers through the LLM: the small 1B model
    misreads columns and invents figures. pandas already computed everything
    accurately at ingest time, so we present those exact numbers instead.
    """
    chunks = get_summary_chunks()
    summary_text = "\n\n".join(chunks)

    if not summary_text.strip():
        return "No computed summary available. Re-ingest your CSV/Excel file to generate one."

    # Present the accurate pandas numbers directly, formatted as markdown.
    return (
        "Here is the **accurate computed summary** of your data "
        "(calculated directly with pandas — these numbers are exact):\n\n"
        f"```\n{summary_text}\n```\n\n"
        "> ℹ️ These totals are computed by code, not the AI model, so they're reliable. "
        "For investment **profit/loss**, note that contributions (CFIR) are your own deposits, "
        "and true gains require current market value of your holdings (not in a transaction history)."
    )


# Phrases that force RAG mode for a single message
FORCE_RAG_PHRASES = [
    "search in rag",
    "search rag",
    "search the document",
    "search the documents",
    "search my document",
    "search my documents",
    "use rag",
    "/rag",
]

def detect_force_rag(text: str):
    """
    Check if the message contains a force-RAG trigger phrase.
    Returns (force_rag: bool, cleaned_text: str).
    The trigger phrase is stripped from the question before searching.
    """
    lowered = text.lower()
    triggered = any(phrase in lowered for phrase in FORCE_RAG_PHRASES)
    if not triggered:
        return False, text

    cleaned = text
    for phrase in FORCE_RAG_PHRASES:
        cleaned = re.sub(re.escape(phrase), "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" :,-").strip()
    # If stripping removed everything, fall back to original text
    return True, (cleaned if cleaned else text)


# Phrases that trigger whole-document analysis for a single message
ANALYZE_ALL_PHRASES = ["analyze all", "analyse all", "analyze the whole", "analyze entire", "whole document"]

def detect_analyze_all(text: str):
    """Check for whole-document-analysis trigger. Returns (analyze: bool, cleaned_text: str)."""
    lowered = text.lower()
    triggered = any(phrase in lowered for phrase in ANALYZE_ALL_PHRASES)
    if not triggered:
        return False, text
    cleaned = text
    for phrase in ANALYZE_ALL_PHRASES:
        cleaned = re.sub(re.escape(phrase), "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" :,-").strip()
    return True, (cleaned if cleaned else text)

def ingest_files(uploaded_files):
    """Save uploaded files to my_documents and ingest into ChromaDB."""
    from llama_index.core.node_parser import SentenceSplitter
    # Reuse the robust extractors from ingest.py (PDF, DOCX, TXT, MD, CSV, Excel)
    from ingest import (
        extract_pdf_text, extract_text_file, extract_docx,
        extract_csv, extract_excel,
    )

    docs_path = Path(config.DOCS_PATH)
    docs_path.mkdir(parents=True, exist_ok=True)

    # Save uploaded files to disk
    for uf in uploaded_files:
        dest = docs_path / uf.name
        with open(dest, "wb") as f:
            f.write(uf.getbuffer())

    # Extract text using the right handler per file type
    all_documents = []
    for uf in uploaded_files:
        file_path = str(docs_path / uf.name)
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            all_documents.extend(extract_pdf_text(file_path))
        elif ext in {".txt", ".md"}:
            all_documents.extend(extract_text_file(file_path))
        elif ext == ".docx":
            all_documents.extend(extract_docx(file_path))
        elif ext == ".csv":
            all_documents.extend(extract_csv(file_path))
        elif ext in {".xlsx", ".xls"}:
            all_documents.extend(extract_excel(file_path))

    if not all_documents:
        raise ValueError(
            "No text could be extracted. The PDF may be scanned (image-only), "
            "or the file format is unsupported."
        )

    # Split into chunks
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(all_documents)

    # Clear old ChromaDB data and re-ingest fresh
    client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    chroma_collection = client.get_or_create_collection(config.COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=get_embed_model(),
    )
    return len(nodes)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 Personal Assistant")
    st.caption(f"Model: `{config.LLM_MODEL}`")
    st.divider()

    # Ollama status
    if is_ollama_running():
        st.success("🟢 Ollama is running")
    else:
        st.error("🔴 Ollama not running — run `ollama serve`")

    st.divider()

    # RAG status
    doc_count = get_doc_count()
    if doc_count > 0:
        st.success(f"📚 RAG Active — {doc_count} chunks loaded")
    else:
        st.warning("💬 Plain chat mode — no documents yet")

    st.divider()

    # Document uploader
    st.subheader("📂 Upload Documents")
    st.caption("Supported: PDF, Word, TXT, MD, CSV, Excel")
    uploaded = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "txt", "md", "csv", "xlsx", "xls"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded:
        if st.button("⚡ Ingest into RAG", use_container_width=True, type="primary"):
            with st.spinner("Processing documents..."):
                try:
                    count = ingest_files(uploaded)
                    st.cache_resource.clear()
                    st.success(f"✅ Ingested {count} chunks!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()

    # Existing documents list
    docs_path = Path(config.DOCS_PATH)
    csv_files = []
    if docs_path.exists():
        files = list(docs_path.rglob("*"))
        supported = [f for f in files if f.suffix.lower() in {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".xls"}]
        csv_files = [f for f in files if f.suffix.lower() in {".csv", ".xlsx", ".xls"}]
        if supported:
            st.subheader("📄 Your Documents")
            for f in supported:
                st.caption(f"• {f.name}")

    # Live portfolio valuation (for transaction CSVs)
    if csv_files:
        st.divider()
        st.subheader("📈 Portfolio Value")
        st.caption("Fetches LIVE stock prices to compute real profit/loss")
        val_target = st.selectbox(
            "Transaction file",
            options=[f.name for f in csv_files],
            label_visibility="collapsed",
        )
        if st.button("💰 Value My Portfolio (live)", use_container_width=True, type="primary"):
            st.session_state.run_valuation = str(docs_path / val_target)
            st.rerun()

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")

    analyze_whole_toggle = st.toggle(
        "📊 Analyze entire document",
        value=False,
        help="Sends ALL your document data to the model (not just matching chunks). "
             "Best for summaries, totals, and profit/loss questions. "
             "Use for small files like CSVs/Excel.",
    )
    st.session_state.analyze_whole = analyze_whole_toggle

    force_rag_toggle = st.toggle(
        "🔒 Always search documents (Force RAG)",
        value=False,
        help="When ON, every question searches your documents — ignores the relevance score check. "
             "Useful when you KNOW the answer is in your docs but the score is borderline.",
    )
    st.session_state.force_rag = force_rag_toggle
    st.caption("💡 Tip: type **'search in rag'** to force search, or **'analyze all'** to analyze the whole document for one question.")

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main chat area ─────────────────────────────────────────────────────────────
st.title("💬 Chat with Your Assistant")

# Init chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle "Value My Portfolio" button click (live stock prices)
if st.session_state.get("run_valuation"):
    csv_path = st.session_state.pop("run_valuation")
    with st.chat_message("user"):
        st.markdown(f"💰 Value my portfolio from `{Path(csv_path).name}` using live prices")
    st.session_state.messages.append(
        {"role": "user", "content": f"💰 Value my portfolio from {Path(csv_path).name} using live prices"}
    )
    with st.chat_message("assistant"):
        with st.spinner("📡 Fetching live stock prices from Yahoo Finance..."):
            try:
                result = value_portfolio(csv_path)
                report = format_valuation_markdown(result)
            except Exception as e:
                report = f"⚠️ Could not value portfolio: {e}\n\n(Needs internet access for live prices.)"
        st.markdown(report)
        st.session_state.messages.append({"role": "assistant", "content": report})

# Chat input
if prompt := st.chat_input("Ask me anything..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        try:
            # Step 0 — Check Ollama is reachable
            if not is_ollama_running():
                st.error("❌ Ollama is not running. Open a terminal and run: `ollama serve`")
                st.stop()

            # Detect triggers (sidebar toggles OR keywords in the message)
            keyword_force, clean_prompt = detect_force_rag(prompt)
            keyword_analyze, clean_prompt2 = detect_analyze_all(clean_prompt)
            force_rag = st.session_state.get("force_rag", False) or keyword_force
            analyze_all = st.session_state.get("analyze_whole", False) or keyword_analyze
            final_prompt = clean_prompt2  # most-cleaned version for searching/analysis

            # 📊 ANALYZE MODE — pandas-computed summary, no LLM needed (instant + accurate)
            if analyze_all and get_doc_count() > 0:
                with st.spinner("📊 Computing summary..."):
                    answer = answer_with_full_document(final_prompt)
                st.markdown(answer)
                st.caption("📊 *Computed directly from your data (accurate, not AI-estimated)*")
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.stop()

            # Step 1 — Warm up model (loads it into RAM if unloaded)
            with st.spinner("⏳ Loading model into memory (first request may take ~30 sec)..."):
                warm_up_model()

            with st.spinner("🤔 Thinking..."):
                # Build chat history for plain chat fallback
                history = [
                    ChatMessage(
                        role=MessageRole.USER if m["role"] == "user" else MessageRole.ASSISTANT,
                        content=m["content"],
                    )
                    for m in st.session_state.messages
                ]

                if get_doc_count() > 0:
                    # Search docs (use cleaned prompt without trigger phrases)
                    chunks, is_relevant, score = search_docs(final_prompt)

                    if force_rag:
                        # 🔒 FORCED RAG — search docs regardless of score
                        answer = answer_with_rag(final_prompt, chunks)
                        if is_relevant:
                            source_label = f"🔒📄 *Forced RAG — answered from your documents (score: {score:.2f})*"
                        else:
                            source_label = f"🔒📄 *Forced RAG — searched documents despite low relevance (score: {score:.2f})*"
                    elif is_relevant:
                        # ✅ SCENARIO A — Question IS related to documents
                        answer = answer_with_rag(final_prompt, chunks)
                        source_label = f"📄 *Answered from your documents (score: {score:.2f})*"
                    else:
                        # ⚠️ SCENARIO B — Question NOT related to documents
                        answer = answer_with_llm(prompt, history)
                        source_label = (
                            f"🧠 *Answered from model knowledge — not in your documents (score: {score:.2f}).* "
                            f"💡 *Tip: toggle 📊 Analyze entire document (or type 'analyze all') for summary/profit questions.*"
                        )
                else:
                    # SCENARIO C — No documents ingested at all
                    answer = answer_with_llm(prompt, history)
                    source_label = "🧠 *Answered from model knowledge*"

            st.markdown(answer)
            st.caption(source_label)
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            st.error(f"⚠️ Error: {e}")
            st.info("💡 Try asking again — the model may have timed out loading. It should be faster on the second attempt.")
