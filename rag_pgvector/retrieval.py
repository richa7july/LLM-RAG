# rag_pgvector/retrieval.py
import anthropic
import instructor
from instructor.core import InstructorRetryException
import numpy as np
import psycopg2
from pydantic import BaseModel, ValidationError
from fastembed import TextEmbedding
from typing import Literal

_client     = instructor.from_anthropic(anthropic.Anthropic())
_raw_client = anthropic.Anthropic()


class RAGAnswer(BaseModel):
    reasoning:  str                    # chain of thought before committing to an answer
    answer:     str
    sources:    list[str]              # excerpts from chunks that support the answer
    chunk_ids:  list[int]              # DB ids of cited chunks
    confidence: Literal["high", "medium", "low"]


def generate_answer(question: str, chunks: list[dict]) -> RAGAnswer:
    if not chunks:
        return RAGAnswer(reasoning="No chunks retrieved.", answer="I don't have relevant information about that in this document.",
                         sources=[], chunk_ids=[], confidence="low")

    context = "\n\n---\n\n".join(
        f"[chunk_id={c['id']}]\n{c['text']}" for c in chunks
    )
    try:
        return _client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            response_model=RAGAnswer,
            messages=[{"role": "user", "content": (
                f"Answer the question using only the context below.\n"
                f"Cite the chunk_ids and exact excerpts that support your answer.\n"
                f"If the answer is not in the context, say so and set confidence to low.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}"
            )}]
        )
    except InstructorRetryException as e:
        print(f"[warn] structured output failed after retries: {e.last_completion}")
        return RAGAnswer(reasoning="Instructor retry exhausted.", answer="Could not generate a structured answer. Please try rephrasing.",
                         sources=[], chunk_ids=[], confidence="low")
    except ValidationError as e:
        print(f"[warn] validation error: {e}")
        return RAGAnswer(reasoning="Pydantic validation failed.", answer="Answer validation failed. Please try again.",
                         sources=[], chunk_ids=[], confidence="low")
    except anthropic.APIError as e:
        print(f"[error] Anthropic API error: {e}")
        return RAGAnswer(reasoning="API error.", answer="API error — please check your connection and API key.",
                         sources=[], chunk_ids=[], confidence="low")

DB_CONFIG = {
    "dbname": "rag_db", "user": "richa",
    "password": "", "host": "localhost", "port": 5432
}

# RRF constant — 60 is standard, don't overthink it
RRF_K = 60


def dense_search(
    query_embedding: list[float],
    top_k: int = 20,
    cur = None
) -> list[dict]:
    """
    Vector similarity search using pgvector.
    Returns top_k chunks with cosine similarity scores.
    """
    cur.execute("""
        SELECT
            id,
            text,
            1 - (embedding <=> %s::vector) AS similarity,
            ROW_NUMBER() OVER (
                ORDER BY embedding <=> %s::vector
            ) AS rank
        FROM document_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (
        query_embedding,
        query_embedding,
        query_embedding,
        top_k
    ))
    rows = cur.fetchall()
    return [
        {"id": r[0], "text": r[1], "score": float(r[2]), "rank": r[3]}
        for r in rows
    ]


def bm25_search(
    query: str,
    top_k: int = 20,
    cur = None
) -> list[dict]:
    """
    Full text search using Postgres tsvector/tsquery.
    This approximates BM25 — Postgres uses a similar ranking function (ts_rank_cd).
    True BM25 requires pg_bm25 / ParadeDB extension; this is a strong approximation.
    """
    cur.execute("""
        SELECT
            id,
            text,
            ts_rank_cd(ts_vector, query) AS score,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(ts_vector, query) DESC
            ) AS rank
        FROM
            document_chunks,
            plainto_tsquery('english', %s) query
        WHERE
            ts_vector @@ query
        ORDER BY score DESC
        LIMIT %s
    """, (query, top_k))

    rows = cur.fetchall()
    return [
        {"id": r[0], "text": r[1], "score": float(r[2]), "rank": r[3]}
        for r in rows
    ]


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = RRF_K
) -> list[dict]:
    """
    RRF merges two ranked lists without needing to normalise scores.
    
    Formula: RRF_score(d) = Σ 1 / (k + rank(d))
    
    Why this works: rank position matters more than raw score magnitude.
    A document ranked #1 in dense and #5 in sparse will outscore one
    ranked #3 in both — even if the raw scores are incomparable.
    """
    scores = {}  # chunk_id → cumulative RRF score
    texts  = {}  # chunk_id → text

    for result in dense_results:
        cid = result["id"]
        scores[cid] = scores.get(cid, 0) + 1 / (k + result["rank"])
        texts[cid]  = result["text"]

    for result in sparse_results:
        cid = result["id"]
        scores[cid] = scores.get(cid, 0) + 1 / (k + result["rank"])
        texts[cid]  = result["text"]

    # Sort by RRF score descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [
        {
            "id":        cid,
            "text":      texts[cid],
            "rrf_score": round(score, 6)
        }
        for cid, score in ranked
    ]


def hybrid_search(
    query:             str,
    model:             TextEmbedding,
    top_k:             int = 5,
    dense_candidates:  int = 20,
    sparse_candidates: int = 20,
    min_score:         float = 0.02
) -> list[dict]:
    """
    Full hybrid search pipeline:
    1. Dense search via pgvector
    2. BM25 search via Postgres FTS
    3. Merge with RRF
    4. Filter by min_score and return top_k

    min_score=0.02 requires a chunk to rank well in at least one list
    (rank 1 in one list ≈ 0.016; rank 1 in both ≈ 0.033). Purely off-topic
    queries that only match one list at low ranks will be filtered out.
    """
    query_embedding = np.array(list(model.embed([query])))[0].tolist()

    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()

    try:
        dense_results  = dense_search(query_embedding, dense_candidates, cur)
        sparse_results = bm25_search(query, sparse_candidates, cur)

        merged = reciprocal_rank_fusion(dense_results, sparse_results)
        results = [r for r in merged[:top_k] if r["rrf_score"] >= min_score]
        return results

    finally:
        cur.close()
        conn.close()


SEARCH_TOOL = {
    "name": "hybrid_search",
    "description": (
        "Search the document for chunks relevant to a query. "
        "Call this one or more times with different queries to gather enough context before answering."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query to find relevant document chunks."}
        },
        "required": ["query"]
    }
}

AGENTIC_SYSTEM = (
    "You are a document Q&A assistant. Use the hybrid_search tool to find relevant "
    "information before answering. Search multiple times with different queries if needed. "
    "When you have enough context, provide a clear and complete answer."
)


def agentic_rag(
    question:       str,
    embed_model:    TextEmbedding,
    max_iterations: int = 3
) -> tuple[str, str]:
    """
    Returns (answer, context) where context is all retrieved chunk text
    concatenated — useful for downstream evaluation scoring.
    """
    messages      = [{"role": "user", "content": question}]
    all_chunks    = []

    for i in range(max_iterations):
        is_last = i == max_iterations - 1
        print(f"\n[iteration {i + 1}/{max_iterations}]")

        response = _raw_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=AGENTIC_SYSTEM,
            tools=[] if is_last else [SEARCH_TOOL],
            messages=messages,
        )

        if response.stop_reason == "end_turn" or is_last:
            answer  = next((b.text for b in response.content if hasattr(b, "text")), "No answer generated.")
            context = "\n\n---\n\n".join(all_chunks)
            return answer, context

        # Process tool calls
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type == "tool_use":
                query = block.input["query"]
                print(f"  searching: '{query}'")
                chunks = hybrid_search(query, embed_model, top_k=5, min_score=0.0)
                chunk_text = (
                    "\n\n---\n\n".join(c["text"] for c in chunks)
                    if chunks else "No relevant results found."
                )
                all_chunks.extend(c["text"] for c in chunks)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": chunk_text,
                })

        messages.append({"role": "user", "content": tool_results})

    return "Max iterations reached without a final answer.", "\n\n---\n\n".join(all_chunks)


if __name__ == "__main__":
    embed_model = TextEmbedding("BAAI/bge-small-en-v1.5")

    while True:
        query = input("\nAsk a question (or 'quit'): ").strip()
        if query == "quit":
            break

        answer, _ = agentic_rag(query, embed_model, max_iterations=3)
        print(f"\nAnswer: {answer}")