import os
import chromadb
from huggingface_hub import InferenceClient

hf_client = InferenceClient(
    provider="hf-inference",
    api_key=os.getenv("HF_API_KEY")
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="business_docs")

def get_embedding(text):
    try:
        result = hf_client.feature_extraction(
            text,
            model="sentence-transformers/all-MiniLM-L6-v2"
        )
        embedding = result.tolist() if hasattr(result, "tolist") else result
        if isinstance(embedding[0], list):
            embedding = [sum(x) / len(x) for x in zip(*embedding)]
        return embedding
    except Exception as e:
        print(f"Embedding error: {e}")
        return [0.0] * 384

def load_documents():
    folder = "knowledge_base"
    if not os.path.exists(folder):
        return

    existing_ids = set(collection.get()["ids"])

    if len(existing_ids) > 0:
        print(f"Knowledge base already loaded ({len(existing_ids)} chunks). Skipping re-scan.")
        return

    print("Indexing knowledge base documents...")

    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = [content[i:i+500] for i in range(0, len(content), 500)]

            for idx, chunk in enumerate(chunks):
                doc_id = f"{filename}_{idx}"
                embedding = get_embedding(chunk)
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[chunk]
                )

    print("Indexing completed")

def search_knowledge_base(query, top_k=3):
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    if results["documents"] and results["documents"][0]:
        return "\n\n".join(results["documents"][0])
    return ""