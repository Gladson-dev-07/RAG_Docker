from pydantic import BaseModel, Field

from app import rag, vectorstore

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import OpenAIError

from app.config import UPLOAD_DIR
from app.ingest import ALLOWED_EXTENSIONS, chunk_pages, extract_pages

app = FastAPI(
    title="RAG Backend",
    description="API for document upload and question answering",
    version="0.1.0",
)
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Your question about the documents")
    k: int = Field(4, ge=1, le=10, description="How many chunks to retrieve")

@app.get("/")
def root():
    return {"message": "RAG backend is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "openai_key_loaded": bool(os.getenv("OPENAI_API_KEY")),
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Only {sorted(ALLOWED_EXTENSIONS)} files are allowed")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / Path(file.filename).name
    destination.write_bytes(await file.read())

    pages = extract_pages(destination)
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=422, detail="No text found. Is this a scanned (image-only) PDF?")

    # NEW: embed and store
    try:
        stored = vectorstore.add_chunks(destination.name, chunks)
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")

    return {
        "filename": destination.name,
        "pages": len(pages),
        "chunks_stored": stored,
    }


# NEW: test retrieval on its own, before adding the LLM
@app.get("/search")
def search(q: str, k: int = 4):
    try:
        return {"query": q, "results": vectorstore.search(q, k)}
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")


# NEW
@app.get("/stats")
def stats():
    return {"chunks_in_db": vectorstore.count_chunks()}

@app.post("/query")
def query(request: QueryRequest):
    try:
        return rag.answer_question(request.question, request.k)
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")