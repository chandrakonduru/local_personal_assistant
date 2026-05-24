"""
Diagnostic script — shows what text was extracted from your documents
and what similarity scores look like for test questions.
Run: python diagnose.py
"""
import chromadb
from llama_index.embeddings.ollama import OllamaEmbedding
import config

print("=" * 60)
print("CHROMADB DIAGNOSTIC")
print("=" * 60)

client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
collection = client.get_or_create_collection(config.COLLECTION_NAME)

total = collection.count()
print(f"\nTotal chunks stored: {total}")

if total == 0:
    print("No chunks found! Re-run ingest.py")
else:
    # Show first 3 chunks to check if text was extracted properly
    results = collection.get(limit=3, include=["documents"])
    print("\n--- SAMPLE CHUNKS (first 3) ---")
    for i, doc in enumerate(results["documents"]):
        print(f"\nChunk {i+1} (first 300 chars):")
        print(repr(doc[:300]) if doc else "<<< EMPTY - PDF might be scanned image >>>")
        print("-" * 40)

    # Test similarity with a CIBIL-related question
    print("\n--- SIMILARITY TEST ---")
    embed = OllamaEmbedding(model_name=config.EMBED_MODEL)

    test_questions = [
        "what is my cibil score",
        "what does my credit report say",
        "loan details",
    ]

    for q in test_questions:
        vec = embed.get_text_embedding(q)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(3, total),
            include=["documents", "distances"],
        )
        best_score = min(res["distances"][0])
        best_chunk = res["documents"][0][0][:150] if res["documents"][0] else "N/A"
        print(f"\nQuestion : '{q}'")
        print(f"Best score: {best_score:.4f}  ({'✅ RELEVANT' if best_score < config.RELEVANCE_THRESHOLD else '⚠️ NOT RELEVANT (above threshold)'})")
        print(f"Best chunk: {repr(best_chunk)}")

print("\n" + "=" * 60)
