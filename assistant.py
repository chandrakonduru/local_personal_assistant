"""
Your local personal assistant — chat with your documents or ask general questions.
  python assistant.py
"""

import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

import config

console = Console()

SYSTEM_PROMPT = """You are a helpful personal assistant for Chandra.
Answer questions clearly and concisely. When answering from documents, cite the relevant content.
If you don't know something, say so honestly."""


def build_query_engine():
    chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
    chroma_collection = chroma_client.get_or_create_collection(config.COLLECTION_NAME)

    embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    llm = Ollama(model=config.LLM_MODEL, request_timeout=120.0, system_prompt=SYSTEM_PROMPT)
    return index.as_query_engine(llm=llm, similarity_top_k=3)


def build_chat_engine():
    """Fallback: pure chat without RAG when no docs are ingested."""
    return Ollama(model=config.LLM_MODEL, request_timeout=120.0, system_prompt=SYSTEM_PROMPT)


def main():
    console.print(Panel.fit(
        f"[bold cyan]Local Personal Assistant[/bold cyan]\n"
        f"[dim]Model: {config.LLM_MODEL}  |  Embeddings: {config.EMBED_MODEL}[/dim]\n"
        f"[dim]Type [bold]exit[/bold] or [bold]quit[/bold] to stop[/dim]",
        border_style="cyan"
    ))

    # Try RAG mode first; fall back to plain chat if no docs are stored
    rag_available = False
    try:
        query_engine = build_query_engine()
        chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        col = chroma_client.get_or_create_collection(config.COLLECTION_NAME)
        if col.count() > 0:
            rag_available = True
            console.print(f"[green]RAG mode active — {col.count()} chunks loaded from your documents.[/green]\n")
        else:
            console.print("[yellow]No documents ingested yet. Running in plain chat mode.[/yellow]")
            console.print("[dim]Run  python ingest.py  after adding files to ./my_documents[/dim]\n")
    except Exception:
        console.print("[yellow]ChromaDB not ready. Running in plain chat mode.[/yellow]\n")

    chat_llm = build_chat_engine()
    history = []

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            console.print("[dim]Goodbye![/dim]")
            break

        console.print()
        try:
            if rag_available:
                response = query_engine.query(user_input)
                answer = str(response)
            else:
                history.append(ChatMessage(role=MessageRole.USER, content=user_input))
                response = chat_llm.chat(history)
                answer = response.message.content
                history.append(ChatMessage(role=MessageRole.ASSISTANT, content=answer))

            console.print(Panel(Markdown(answer), title="[bold blue]Assistant[/bold blue]", border_style="blue"))
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print("[dim]Make sure Ollama is running:  ollama serve[/dim]")

        console.print()


if __name__ == "__main__":
    main()
