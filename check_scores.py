import os, sys
os.chdir(r'C:\Users\kcsra\Documents\Projects\local-personal-assistant')
sys.stdout.reconfigure(encoding='utf-8')

import chromadb
from llama_index.embeddings.ollama import OllamaEmbedding
import config

THRESHOLD = config.RELEVANCE_THRESHOLD

client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
col = client.get_or_create_collection(config.COLLECTION_NAME)
print(f"Total chunks : {col.count()}")
print(f"Threshold    : {THRESHOLD}")
print("=" * 60)

embed = OllamaEmbedding(model_name=config.EMBED_MODEL)

related = [
    "what does my cibil score say",
    "what is my credit score",
    "loan account details",
    "what are my active loans",
    "what is my repayment history",
]
unrelated = [
    "who is the chief minister of tamil nadu",
    "what is python programming",
    "tell me a joke",
]

print("\n--- Questions RELATED to CIBIL (should use RAG) ---")
for q in related:
    vec = embed.get_text_embedding(q)
    res = col.query(query_embeddings=[vec], n_results=1, include=["distances"])
    best = res["distances"][0][0]
    status = "✅ RAG" if best < THRESHOLD else "❌ Falls back"
    print(f"  {status}  {best:.4f}  '{q}'")

print("\n--- Questions UNRELATED to CIBIL (should use model) ---")
for q in unrelated:
    vec = embed.get_text_embedding(q)
    res = col.query(query_embeddings=[vec], n_results=1, include=["distances"])
    best = res["distances"][0][0]
    status = "✅ Model" if best >= THRESHOLD else "❌ Wrong RAG"
    print(f"  {status}  {best:.4f}  '{q}'")
