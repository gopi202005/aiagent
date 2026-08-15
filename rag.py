import os
import time
import chromadb
from sentence_transformers import SentenceTransformer

print("Loading embedding model...")
start = time.time()
model = SentenceTransformer('all-MiniLM-L6-v2')
print(f"Model loaded in {time.time() - start:.2f} seconds")

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="business_docs")

def load_documents():
    folder = "knowledge_base"
    if not os.path.exists(folder):
        return

    existing_ids = set(collection.get()["ids"])

    if len(existing_ids) > 0:
        print(f"Knowledge base already loaded ({len(existing_ids)} chunks). Skipping re-scan.")
        return

    print("Indexing knowledge base documents...")
    start = time.time()

    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = [content[i:i+500] for i in range(0, len(content), 500)]

            for idx, chunk in enumerate(chunks):
                doc_id = f"{filename}_{idx}"
                embedding = model.encode(chunk).tolist()
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[chunk]
                )

    print(f"Indexing completed in {time.time() - start:.2f} seconds")

def search_knowledge_base(query, top_k=3):
    start = time.time()
    query_embedding = model.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    print(f"Knowledge base search took {time.time() - start:.2f} seconds")

    if results["documents"] and results["documents"][0]:
        return "\n\n".join(results["documents"][0])
    return ""