# LLM-RAG

A RAG (Retrieval-Augmented Generation) system built in two tiers: a simple in-memory prototype and a production-grade pipeline using PostgreSQL + pgvector.

---

## Project Structure

```
LLM-RAG/
├── basic_rag_chunking.py        # Tier 1: simple in-memory RAG
├── system_prompt.txt            # System prompt with domain context + few-shot examples
├── rag_pgvector/
│   ├── schema.sql               # PostgreSQL schema (pgvector + full-text search)
│   ├── ingest.py                # Chunk + embed PDF → store in PostgreSQL
│   ├── retrieval.py             # Hybrid search + agentic RAG loop
│   └── evaluate.py              # Automated evaluation using Claude as judge
```

---

## Tier 1 — Basic In-Memory RAG (`basic_rag_chunking.py`)

A self-contained prototype. No database required.

**Flow:**

```
PDF
 └─ load_pdf()          extract raw text
 └─ chunk_text()        split into 300-word overlapping windows (overlap=50)
 └─ embed_chunks()      fastembed BAAI/bge-small-en-v1.5 → (n_chunks, 384) matrix
 └─ retrieve_top_k()    cosine similarity → top-k chunks (min_similarity=0.4 threshold)
 └─ answer_with_context() → Claude API (claude-sonnet-4-6) with prompt caching
```

**Run:**
```bash
.venv/bin/python basic_rag_chunking.py "Building Effective AI Agents _ Anthropic.pdf"
```

**Key features:**
- Local ONNX embeddings via fastembed (no API call for embedding)
- Prompt caching on the system prompt — saves tokens across repeated queries
- Confidence threshold: skips LLM call if top similarity < 0.4

---

## Tier 2 — Production RAG (`rag_pgvector/`)

Persistent storage, hybrid retrieval, structured output, and an agentic loop.

### Setup

**1. Create the database:**
```bash
psql template1 -c "CREATE DATABASE rag_db;"
psql -d rag_db -f rag_pgvector/schema.sql
```

**2. Ingest a PDF:**
```bash
.venv/bin/python rag_pgvector/ingest.py "Building Effective AI Agents _ Anthropic.pdf"
```

**3. Run interactive Q&A:**
```bash
cd rag_pgvector && ../.venv/bin/python retrieval.py
```

**4. Run evaluation:**
```bash
cd rag_pgvector && ../.venv/bin/python evaluate.py
```

---

### Ingestion Flow (`ingest.py`)

```
PDF
 └─ load_and_chunk()    100-word overlapping windows (overlap=20)
 └─ fastembed           BAAI/bge-small-en-v1.5 → 384-dim vectors
 └─ PostgreSQL INSERT   stores text + embedding + auto-generated tsvector
```

The `ts_vector` column is a `GENERATED ALWAYS AS` column — PostgreSQL maintains it automatically for full-text search.

---

### Retrieval Flow (`retrieval.py`)

**Hybrid search pipeline:**

```
Query
 ├─ dense_search()      pgvector cosine similarity (IVFFlat index)
 ├─ bm25_search()       PostgreSQL tsvector/tsquery (GIN index)
 └─ reciprocal_rank_fusion()   RRF merges both ranked lists
        └─ min_score filter    drops low-confidence results
```

RRF formula: `score(chunk) = Σ 1 / (60 + rank)` — rank position matters more than raw score magnitude, making dense and sparse scores directly comparable without normalisation.

**Agentic RAG loop (`agentic_rag`):**

```
User question
 └─ [iteration 1]  Claude decides what to search → hybrid_search("query 1")
 └─ [iteration 2]  Claude evaluates results → hybrid_search("query 2") if needed
 └─ [iteration 3]  Tools removed → Claude produces final answer (hard cap)
```

Claude drives retrieval dynamically — it decides when results are sufficient and can issue multiple targeted searches before answering. The loop is capped at 3 iterations to bound cost.

**Structured output (`RAGAnswer`):**

```python
class RAGAnswer(BaseModel):
    reasoning:  str                          # chain of thought
    answer:     str
    sources:    list[str]                    # supporting excerpts
    chunk_ids:  list[int]                    # DB ids of cited chunks
    confidence: Literal["high", "medium", "low"]
```

Validated by [Instructor](https://github.com/jxnl/instructor) — if Claude returns a malformed response, Instructor retries automatically (up to 3×). Error handlers cover retry exhaustion, Pydantic validation failure, and API errors.

---

### Evaluation Flow (`evaluate.py`)

No external evaluation library — Claude grades itself.

```
Question + Ground Truth
 └─ agentic_rag()       generates answer + collects all retrieved context
 └─ score()             claude-haiku-4-5 scores 4 metrics in one call
        ├─ faithfulness        claims in answer supported by context?
        ├─ answer_relevancy    answer addresses the question?
        ├─ context_precision   retrieved context relevant to question?
        └─ context_recall      context contains ground truth information?
 └─ ragas_results.json  saves per-question scores + averages
```

**Latest results (chunk_size=100, top_k=5, agentic loop):**

| Metric | Score |
|---|---|
| faithfulness | 0.910 |
| answer_relevancy | 0.874 |
| context_precision | 0.861 |
| context_recall | 0.813 |

---

## Database Schema

```sql
CREATE TABLE document_chunks (
    id          SERIAL PRIMARY KEY,
    doc_name    TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector(384) NOT NULL,          -- pgvector
    ts_vector   tsvector GENERATED ALWAYS AS   -- auto full-text index
                (to_tsvector('english', text)) STORED
);
```

Indexes: IVFFlat (cosine, dense search) + GIN (full-text, sparse search) + btree on `doc_name`.

---

## Dependencies

```bash
.venv/bin/pip install anthropic fastembed pypdf numpy psycopg2-binary instructor
```

Requires Python 3.13+, PostgreSQL with pgvector extension.

---

## RAG Evolution in This Project

| Stage | Where | What was added |
|---|---|---|
| Naive RAG | `basic_rag_chunking.py` | chunk → embed → cosine similarity → generate |
| Advanced RAG | `rag_pgvector/` | hybrid search (dense + BM25 + RRF), confidence threshold, structured output |
| Agentic RAG | `retrieval.py` `agentic_rag()` | LLM-driven dynamic retrieval, multi-step tool-use loop |
