from functools import lru_cache

import chromadb
from openai import OpenAI

from app.config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL

BATCH_SIZE = 100  # send up to 100 chunks per OpenAI request


@lru_cache
def get_openai() -> OpenAI:
    # Created once, on first use. Reads OPENAI_API_KEY from the environment.
    return OpenAI()


@lru_cache
def get_collection():
    # PersistentClient saves to disk, so data survives server restarts
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert texts into embedding vectors using OpenAI."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = get_openai().embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def add_chunks(filename: str, chunks: list[dict]) -> int:
    """Store chunks in ChromaDB. Re-uploading a file replaces its old chunks."""
    collection = get_collection()
    collection.delete(where={"source": filename})  # avoid duplicates

    texts = [c["text"] for c in chunks]
    collection.add(
        ids=[f"{filename}-{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[{"source": filename, "page": c["page"]} for c in chunks],
    )
    return len(chunks)


def search(query: str, k: int = 4) -> list[dict]:
    """Find the k chunks most similar in meaning to the query."""
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    results = collection.query(
        query_embeddings=embed_texts([query]),
        n_results=min(k, total),
    )

    hits = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(distance, 4),  # lower = more similar
        })
    return hits


def count_chunks() -> int:
    return get_collection().count()