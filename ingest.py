"""
Run this once (or whenever you add new documents) to build the vector store.
  python ingest.py
"""

from pathlib import Path

import chromadb
import fitz  # pymupdf — much better PDF text extraction
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from rich.console import Console

import config

console = Console()


def extract_pdf_text(pdf_path: str) -> list[Document]:
    """Extract text from PDF using pymupdf (handles compressed/Chrome-generated PDFs)."""
    docs = []
    try:
        pdf = fitz.open(pdf_path)
        console.print(f"  [dim]-> {pdf.page_count} pages found[/dim]")
        for page_num in range(pdf.page_count):
            page = pdf[page_num]
            text = page.get_text("text").strip()
            if text:
                docs.append(Document(
                    text=text,
                    metadata={"source": Path(pdf_path).name, "page": page_num + 1}
                ))
        pdf.close()
        console.print(f"  [dim]-> Extracted text from {len(docs)} pages[/dim]")
    except Exception as e:
        console.print(f"  [red]Error reading PDF: {e}[/red]")
    return docs


def extract_text_file(file_path: str) -> list[Document]:
    """Extract text from .txt or .md files."""
    try:
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            return [Document(text=text, metadata={"source": Path(file_path).name})]
    except Exception as e:
        console.print(f"  [red]Error reading file: {e}[/red]")
    return []


def extract_docx(file_path: str) -> list[Document]:
    """Extract text from Word documents."""
    try:
        from docx import Document as DocxDocument
        docx = DocxDocument(file_path)
        text = "\n".join([p.text for p in docx.paragraphs if p.text.strip()])
        if text:
            return [Document(text=text, metadata={"source": Path(file_path).name})]
    except Exception as e:
        console.print(f"  [red]Error reading DOCX: {e}[/red]")
    return []


def _parse_currency(val) -> float | None:
    """Convert '$1,980.00' -> 1980.0 and '($960.00)' -> -960.0. Returns None if not a number."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    negative = s.startswith("(") and s.endswith(")")  # accounting notation for negatives
    s = s.replace("(", "").replace(")", "").replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        num = float(s)
        return -num if negative else num
    except ValueError:
        return None


def compute_data_summary(df, source_name: str, sheet: str | None = None) -> str:
    """
    Use pandas to compute an accurate summary of a table (totals, counts, breakdowns).
    Runs instantly and is mathematically correct — unlike asking the LLM to add numbers.
    """
    lines = [f"=== DATA SUMMARY for {source_name}" + (f" (Sheet: {sheet})" if sheet else "") + " ==="]
    lines.append(f"Total rows: {len(df)}")
    lines.append(f"Columns: {', '.join(str(c) for c in df.columns)}")

    # For each column, detect if it's mostly currency/numeric and summarize
    for col in df.columns:
        parsed = df[col].map(_parse_currency)
        valid = parsed.dropna()
        if len(valid) >= max(1, len(df) * 0.3):  # column is mostly numeric
            total = valid.sum()
            money_in = valid[valid > 0].sum()
            money_out = valid[valid < 0].sum()
            lines.append(
                f"\nColumn '{col}' (numeric):"
                f"\n  Net total (sum of all values): {total:,.2f}"
                f"\n  Sum of positives (money IN): {money_in:,.2f}"
                f"\n  Sum of negatives (money OUT): {money_out:,.2f}"
                f"\n  Count of numeric values: {len(valid)}"
            )

    # Identify the main currency column (most numeric values) for cross-tabs
    currency_col = None
    best_count = 0
    for col in df.columns:
        valid = df[col].map(_parse_currency).dropna()
        if len(valid) > best_count and len(valid) >= max(1, len(df) * 0.3):
            best_count = len(valid)
            currency_col = col

    # Breakdown by low-cardinality text columns (e.g. Trans Code, Instrument)
    for col in df.columns:
        try:
            nunique = df[col].nunique(dropna=True)
        except Exception:
            continue
        if 1 < nunique <= 25:  # categorical-ish column
            counts = df[col].value_counts(dropna=True)
            breakdown = ", ".join(f"{k}={v}" for k, v in counts.items())
            lines.append(f"\nBreakdown by '{col}' (counts): {breakdown}")

            # If we have a currency column, also sum it per category
            if currency_col and col != currency_col:
                df_tmp = df.copy()
                df_tmp["_amt"] = df_tmp[currency_col].map(_parse_currency)
                grouped = df_tmp.groupby(col)["_amt"].sum().dropna()
                sums = ", ".join(f"{k}={v:,.2f}" for k, v in grouped.items())
                lines.append(f"  Total '{currency_col}' per '{col}': {sums}")

    return "\n".join(lines)


def _rows_to_documents(df, source_name: str, sheet: str | None = None) -> list[Document]:
    """
    Convert a pandas DataFrame into Documents.
    Each row becomes a readable 'Column: value' sentence so RAG can look it up.
    Rows are grouped into chunks of 20 to keep each Document reasonably sized.
    """
    docs = []
    columns = [str(c) for c in df.columns]
    rows_per_doc = 20
    buffer = []

    for idx, row in df.iterrows():
        parts = [f"{col}: {row[col]}" for col in df.columns]
        buffer.append(f"Row {idx + 1} — " + ", ".join(parts))

        if len(buffer) >= rows_per_doc:
            header = f"File: {source_name}" + (f" | Sheet: {sheet}" if sheet else "")
            text = header + "\nColumns: " + ", ".join(columns) + "\n" + "\n".join(buffer)
            meta = {"source": source_name}
            if sheet:
                meta["sheet"] = sheet
            docs.append(Document(text=text, metadata=meta))
            buffer = []

    if buffer:
        header = f"File: {source_name}" + (f" | Sheet: {sheet}" if sheet else "")
        text = header + "\nColumns: " + ", ".join(columns) + "\n" + "\n".join(buffer)
        meta = {"source": source_name}
        if sheet:
            meta["sheet"] = sheet
        docs.append(Document(text=text, metadata=meta))

    return docs


def _read_csv_robust(file_path: str):
    """
    Read a CSV that may have: multi-line quoted fields, odd encoding,
    or malformed rows (common in brokerage/bank exports).
    Tries several strategies in order of preference.
    """
    import pandas as pd

    attempts = [
        # 1. Python engine handles multi-line quoted fields properly
        dict(engine="python"),
        # 2. Python engine + latin-1 for non-UTF8 exports
        dict(engine="python", encoding="latin-1"),
        # 3. Last resort: skip any rows that still don't parse
        dict(engine="python", on_bad_lines="skip"),
        dict(engine="python", encoding="latin-1", on_bad_lines="skip"),
    ]

    last_err = None
    for kwargs in attempts:
        try:
            return pd.read_csv(file_path, **kwargs)
        except Exception as e:
            last_err = e
    raise last_err


def extract_csv(file_path: str) -> list[Document]:
    """Extract data from a CSV file: a computed summary chunk + row-by-row chunks."""
    try:
        df = _read_csv_robust(file_path)
        df = df.dropna(how="all")  # drop fully-empty rows
        console.print(f"  [dim]-> {len(df)} rows, {len(df.columns)} columns[/dim]")

        name = Path(file_path).name
        docs = []
        # Chunk 1: pandas-computed summary (accurate totals/counts)
        summary = compute_data_summary(df, name)
        docs.append(Document(text=summary, metadata={"source": name, "type": "summary"}))
        # Remaining chunks: the actual rows for lookups
        docs.extend(_rows_to_documents(df, name))
        return docs
    except Exception as e:
        console.print(f"  [red]Error reading CSV: {e}[/red]")
    return []


def extract_excel(file_path: str) -> list[Document]:
    """Extract data from an Excel file — summary + rows per sheet."""
    try:
        import pandas as pd
        sheets = pd.read_excel(file_path, sheet_name=None)  # dict of {sheet_name: df}
        name = Path(file_path).name
        all_docs = []
        for sheet_name, df in sheets.items():
            df = df.dropna(how="all")
            console.print(f"  [dim]-> Sheet '{sheet_name}': {len(df)} rows, {len(df.columns)} columns[/dim]")
            summary = compute_data_summary(df, name, sheet=sheet_name)
            all_docs.append(Document(text=summary, metadata={"source": name, "sheet": sheet_name, "type": "summary"}))
            all_docs.extend(_rows_to_documents(df, name, sheet=sheet_name))
        return all_docs
    except Exception as e:
        console.print(f"  [red]Error reading Excel: {e}[/red]")
    return []


def load_all_documents(docs_path: Path) -> list[Document]:
    """Load all supported files from the docs folder."""
    all_docs = []
    files = [f for f in docs_path.rglob("*") if f.is_file()]

    for f in files:
        ext = f.suffix.lower()
        console.print(f"\n[cyan]Reading:[/cyan] {f.name}")
        if ext == ".pdf":
            docs = extract_pdf_text(str(f))
        elif ext in {".txt", ".md"}:
            docs = extract_text_file(str(f))
        elif ext == ".docx":
            docs = extract_docx(str(f))
        elif ext == ".csv":
            docs = extract_csv(str(f))
        elif ext in {".xlsx", ".xls"}:
            docs = extract_excel(str(f))
        else:
            continue

        if docs:
            console.print(f"  [green][OK] Got {len(docs)} page(s) of text[/green]")
        else:
            console.print(f"  [red][X] No text extracted — file may be image-only[/red]")

        all_docs.extend(docs)

    return all_docs


def ingest_documents():
    docs_path = Path(config.DOCS_PATH)

    if not docs_path.exists():
        docs_path.mkdir(parents=True)
        console.print(f"[yellow]Created folder: {docs_path.resolve()}[/yellow]")
        console.print("[yellow]Add your files and re-run ingest.py[/yellow]")
        return

    console.print(f"\n[bold cyan]Loading documents from {docs_path.resolve()}...[/bold cyan]")
    documents = load_all_documents(docs_path)

    if not documents:
        console.print("\n[red]No text could be extracted from any file.[/red]")
        console.print("[yellow]If your PDF is scanned (image), text extraction won't work.[/yellow]")
        return

    console.print(f"\n[cyan]Splitting into chunks...[/cyan]")
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)
    console.print(f"  -> {len(nodes)} chunks created")

    console.print(f"\n[cyan]Clearing old data from ChromaDB...[/cyan]")
    chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    # Delete old collection and recreate fresh
    try:
        chroma_client.delete_collection(config.COLLECTION_NAME)
        console.print("  -> Old data cleared")
    except Exception:
        pass
    chroma_collection = chroma_client.get_or_create_collection(config.COLLECTION_NAME)

    console.print(f"\n[cyan]Generating embeddings with {config.EMBED_MODEL}...[/cyan]")
    console.print("[dim](This takes a few minutes on CPU — please wait)[/dim]")

    embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    console.print(f"\n[bold green]✅ Done! {len(nodes)} chunks stored in ChromaDB.[/bold green]")
    console.print("[dim]Run  streamlit run ui.py  to start chatting.[/dim]")


if __name__ == "__main__":
    ingest_documents()
