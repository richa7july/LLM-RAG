# rag_pgvector/ingest.py
import argparse

import numpy as np
from fastembed import TextEmbedding
from pypdf import PdfReader
import psycopg2

DB_CONFIG = {
    "dbname":   "rag_db",
    "user":     "richa",
    "password": "",          # set yours
    "host":     "localhost",
    "port":     5432,
}


def load_and_chunk(
    pdf_path:   str,
    chunk_size: int = 100,
    overlap:    int = 20,
) -> list[str]:
    reader = PdfReader(pdf_path)
    text   = "\n".join(p.extract_text() for p in reader.pages)
    words  = text.split()
    chunks = []
    start  = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap

    return chunks


def ingest_pdf(pdf_path: str, model: TextEmbedding):
    doc_name = pdf_path.split("/")[-1].replace(".pdf", "")
    chunks   = load_and_chunk(pdf_path)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = np.array(list(model.embed(chunks)))

    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()

    cur.execute("DELETE FROM document_chunks WHERE doc_name = %s", (doc_name,))

    for i, (text, embedding) in enumerate(zip(chunks, embeddings)):
        cur.execute("""
            INSERT INTO document_chunks (doc_name, chunk_index, text, embedding)
            VALUES (%s, %s, %s, %s)
        """, (doc_name, i, text, embedding.tolist()))

    conn.commit()
    cur.close()
    conn.close()
    print(f"Ingested {len(chunks)} chunks for '{doc_name}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into pgvector")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    args = parser.parse_args()

    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    ingest_pdf(args.pdf_path, model)
