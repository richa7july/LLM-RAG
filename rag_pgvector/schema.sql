-- ── Prerequisites ────────────────────────────────────────────────────────────
-- Run as a superuser (e.g. postgres) inside the target database:
--   psql -U richa -c "CREATE DATABASE rag_db;"
--   psql -U richa -d rag_db -f schema.sql

-- ── Extensions ────────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector;   -- pgvector: dense similarity search

-- ── Table ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS document_chunks (
    id          SERIAL      PRIMARY KEY,
    doc_name    TEXT        NOT NULL,
    chunk_index INTEGER     NOT NULL,
    text        TEXT        NOT NULL,

    -- 384-dim embeddings from BAAI/bge-small-en-v1.5 (or all-MiniLM-L6-v2)
    embedding   vector(384) NOT NULL,

    -- Auto-maintained full-text search column (used by bm25_search in retrieval.py)
    ts_vector   tsvector    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

-- ── Indexes ───────────────────────────────────────────────────────────────────

-- IVFFlat index for fast approximate cosine search (pgvector)
-- lists = sqrt(expected row count) is a good starting point; tune later.
-- Re-run ANALYZE after bulk inserts so the planner picks this index.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON document_chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- GIN index for full-text search (used by bm25_search)
CREATE INDEX IF NOT EXISTS idx_chunks_ts_vector
    ON document_chunks
    USING GIN (ts_vector);

-- Optional: speed up the DELETE … WHERE doc_name = %s in ingest.py
CREATE INDEX IF NOT EXISTS idx_chunks_doc_name
    ON document_chunks (doc_name);
