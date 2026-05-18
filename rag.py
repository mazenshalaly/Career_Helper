"""
rag.py — Resume ingestion → Pinecone vector store → semantic retrieval.

Flow:
  PDF / text  →  chunk  →  embed (text-embedding-004)  →  upsert to Pinecone
  Query       →  embed  →  Pinecone query  →  top-K text chunks returned

Uses Gemini embeddings (dim=768, model=text-embedding-004).
Free embedding quota: 1 500 RPM — not a concern.
Pinecone free serverless tier: 2 GB storage, unlimited queries.
"""

import os
import hashlib
import pdfplumber
from pinecone import Pinecone, ServerlessSpec

import settings
from llm import embed

# ── Pinecone client (lazy-connected) ─────────────────────────
_pc   = None
_idx  = None


def _get_index():
    global _pc, _idx
    if _idx is not None:
        return _idx

    _pc = Pinecone(api_key=settings.PINECONE_API_KEY)

    # Create index if it doesn't exist yet
    if not _pc.has_index(settings.PINECONE_INDEX):
        print(f"  [RAG] Creating Pinecone index '{settings.PINECONE_INDEX}'…")
        _pc.create_index(
            name=settings.PINECONE_INDEX,
            dimension=settings.EMBED_DIM,   # 768 for text-embedding-004
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait until ready
        import time
        for _ in range(15):
            info = _pc.describe_index(settings.PINECONE_INDEX)
            if info.status.get("ready", False):
                break
            time.sleep(2)
        print(f"  [RAG] Index ready.")

    _idx = _pc.Index(name=settings.PINECONE_INDEX)
    return _idx


# ── Text extraction ───────────────────────────────────────────

def _pdf_to_text(path: str) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n\n".join(
            p.extract_text() for p in pdf.pages if p.extract_text()
        )


def _chunk(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i: i + size]))
        i += size - overlap
    return [c for c in chunks if len(c.strip()) > 30]


# ── Ingest ────────────────────────────────────────────────────

def ingest_text(text: str, user_id: str) -> int:
    """
    Chunk, embed, and upsert text into Pinecone under a user namespace.
    Returns number of chunks upserted.
    """
    idx    = _get_index()
    chunks = _chunk(text)
    if not chunks:
        return 0

    vectors = []
    for i, chunk in enumerate(chunks):
        vec_id = hashlib.md5(f"{user_id}:{i}:{chunk[:40]}".encode()).hexdigest()
        vectors.append({
            "id":       vec_id,
            "values":   embed(chunk),
            "metadata": {"text": chunk, "user_id": user_id, "chunk_i": i},
        })

    # Upsert in batches of 50
    for start in range(0, len(vectors), 50):
        idx.upsert(vectors=vectors[start: start + 50], namespace=user_id)

    print(f"  [RAG] Upserted {len(chunks)} chunks for user '{user_id}'")
    return len(chunks)


def ingest_pdf(pdf_path: str, user_id: str) -> int:
    text = _pdf_to_text(pdf_path)
    return ingest_text(text, user_id)


# ── Retrieve ──────────────────────────────────────────────────

def retrieve(query: str, user_id: str, top_k: int = None) -> list[str]:
    """
    Embed the query and return the top-K most relevant resume chunks.
    Returns empty list if no vectors exist for this user yet.
    """
    top_k = top_k or settings.PINECONE_TOP_K
    idx   = _get_index()

    try:
        result = idx.query(
            vector=embed(query),
            top_k=top_k,
            namespace=user_id,
            include_metadata=True,
        )
        chunks = [
            m.metadata["text"]
            for m in result.matches
            if m.score > 0.35   # discard low-relevance hits
        ]
        return chunks
    except Exception as e:
        print(f"  [RAG] Retrieve error: {e}")
        return []


def has_resume(user_id: str) -> bool:
    """Quick check — does this user have any vectors in Pinecone?"""
    try:
        stats = _get_index().describe_index_stats()
        ns    = stats.namespaces or {}
        return user_id in ns and ns[user_id].vector_count > 0
    except Exception:
        return False
