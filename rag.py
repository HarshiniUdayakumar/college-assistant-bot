from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama

# Global variables (loaded once)
embedder = None
index = None
docs = None


# -------- TEXT CHUNKING --------
def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


# -------- LOAD RAG --------
def load_rag():
    global embedder, index, docs

    # Load only once
    if index is not None:
        return

    print("🔄 Loading RAG system...")

    # Load embedding model
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Read your data
    with open("data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Split into chunks
    docs = chunk_text(text)

    # Convert to embeddings
    embeddings = embedder.encode(
        docs,
        normalize_embeddings=True
    ).astype("float32")

    # Create FAISS index (cosine similarity)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print("✅ RAG system ready!")


# -------- FALLBACK LLM --------
def llm_only_answer(question: str) -> str:
    response = ollama.chat(
        model="qwen2.5:0.5b",
        messages=[
            {
                "role": "user",
                "content": f"Answer in one clear sentence:\n{question}"
            }
        ]
    )
    return response["message"]["content"].strip()



# -------- MAIN RAG FUNCTION --------
def rag_answer(question: str) -> str:
    load_rag()

    q_emb = embedder.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    distances, indices = index.search(q_emb, 3)

    # 🔑 DECISION POINT
    if distances[0][0] > 0.85:
        # Low relevance → general LLM answer
        return llm_only_answer(question)

    context = "\n\n".join([docs[i] for i in indices[0]])

    prompt = f"""
Answer ONLY using the context below.
If not present, say: Not found in document.

Context:
{context}

Question:
{question}

Answer briefly:
"""

    response = ollama.chat(
        model="qwen2.5:0.5b",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"].strip()
