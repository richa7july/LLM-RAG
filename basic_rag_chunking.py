# raw_rag.py
# pip install pypdf numpy fastembed

from pathlib import Path

import numpy as np
from pypdf import PdfReader
from fastembed import TextEmbedding

_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = _PROMPT_FILE.read_text(encoding="utf-8")

# ── Step 1: Load and chunk the PDF ───────────────────

def load_pdf(path: str) -> str:
    """Extract raw text from PDF"""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() for page in reader.pages)

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """
    Split text into overlapping chunks.
    overlap ensures context isn't lost at chunk boundaries.
    """
    words  = text.split()
    chunks = []
    start  = 0

    while start < len(words):
        end   = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append({
            "id":    len(chunks),
            "text":  chunk,
            "start": start,
            "end":   end
        })
        start += chunk_size - overlap  # slide with overlap

    return chunks

# ── Step 2: Embed with a local model ─────────────────

def embed_chunks(chunks: list[dict], model) -> np.ndarray:
    """
    Embed all chunks using a local fastembed (ONNX) model.
    Returns a matrix of shape (n_chunks, embedding_dim).
    No API call — runs entirely on your machine.
    """
    texts      = [c["text"] for c in chunks]
    embeddings = list(model.embed(texts))
    return np.array(embeddings)  # shape: (n_chunks, 384)

# ── Step 3: Cosine similarity — raw numpy, no library ─

def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """
    Cosine similarity = dot product of unit vectors.
    This is exactly what ChromaDB does internally.
    
    query_vec : (embedding_dim,)
    doc_vecs  : (n_chunks, embedding_dim)
    returns   : (n_chunks,) similarity scores in [-1, 1]
    """
    # Normalise to unit vectors
    query_norm = query_vec   / (np.linalg.norm(query_vec) + 1e-10)
    docs_norm  = doc_vecs    / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-10)

    # Dot product gives cosine similarity for unit vectors
    return docs_norm @ query_norm

def retrieve_top_k(
    query:          str,
    chunks:         list[dict],
    doc_vecs:       np.ndarray,
    model,
    k:              int = 3,
    min_similarity: float = 0.4
) -> list[dict]:
    """
    Embed the query, compute similarity against all chunks,
    return top-k most similar above min_similarity.
    """
    query_vec    = np.array(list(model.embed([query])))[0]
    similarities = cosine_similarity(query_vec, doc_vecs)

    top_k_idx = np.argsort(similarities)[::-1][:k]

    results = []
    for idx in top_k_idx:
        if float(similarities[idx]) < min_similarity:
            break
        results.append({
            "chunk_id":   chunks[idx]["id"],
            "text":       chunks[idx]["text"],
            "similarity": round(float(similarities[idx]), 4)
        })

    return results


# ── Step 4: Generate answer with retrieved context ────

def answer_with_context(
    question: str,
    retrieved: list[dict],
    llm_client
) -> str:
    """
    Standard RAG generation step —
    inject retrieved chunks into prompt, generate answer.
    """
    context = "\n\n---\n\n".join([r["text"] for r in retrieved])

    response = llm_client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        # Static instruction is cached — reused across every query in the loop
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }],
        # Dynamic context + question are never cached — they change every query
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        }],
    )

    usage = response.usage
    print(f"  [tokens: input={usage.input_tokens} "
          f"cache_write={usage.cache_creation_input_tokens} "
          f"cache_read={usage.cache_read_input_tokens}]")

    return response.content[0].text

# ── Main: wire it all together ────────────────────────

if __name__ == "__main__":
    import argparse
    import anthropic

    parser = argparse.ArgumentParser(description="RAG over a PDF document")
    parser.add_argument("pdf_path", help="Path to the PDF file to index")
    args = parser.parse_args()

    # Local ONNX model — downloads once (~40MB), runs offline after that
    model  = TextEmbedding("BAAI/bge-small-en-v1.5")
    client = anthropic.Anthropic()

    # Load and chunk
    print("Loading PDF...")
    text   = load_pdf(args.pdf_path)
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    print(f"Created {len(chunks)} chunks")

    # Embed
    print("Embedding chunks locally...")
    doc_vecs = embed_chunks(chunks, model)
    print(f"Embedding matrix shape: {doc_vecs.shape}")

    # Query loop
    while True:
        question = input("\nAsk a question (or 'quit'): ")
        if question == "quit":
            break

        # Retrieve
        retrieved = retrieve_top_k(question, chunks, doc_vecs, model, k=3)

        if not retrieved:
            print("\nAnswer: I don't have relevant information about that in this document.")
            continue

        print("\nRetrieved chunks:")
        for r in retrieved:
            print(f"  [{r['similarity']:.3f}] {r['text'][:100]}...")

        # Generate
        answer = answer_with_context(question, retrieved, client)
        print(f"\nAnswer: {answer}")