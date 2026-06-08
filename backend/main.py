"""
chatdocs Backend — FastAPI server for AI-powered document Q&A.

Endpoints:
  POST   /api/documents/upload   — upload a document
  GET    /api/documents          — list all documents
  DELETE /api/documents/{id}     — delete a document
  POST   /api/chat               — ask a question (streaming SSE response)
  GET    /api/health             — health check
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag.engine import RAGEngine

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="chatdocs", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()

# Temporary upload directory
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str

class DocumentOut(BaseModel):
    id: str
    filename: str
    chunk_count: int

class HealthOut(BaseModel):
    status: str
    documents: int

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health() -> HealthOut:
    return HealthOut(
        status="ok",
        documents=len(engine.list_documents()),
    )


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> DocumentOut:
    """Upload a text document (.txt, .md, .py, etc.) for indexing."""
    if not file.filename:
        raise HTTPException(400, "Filename required")

    content = (await file.read()).decode("utf-8", errors="replace")
    doc = await engine.ingest_text(file.filename, content)

    return DocumentOut(id=doc.id, filename=doc.filename, chunk_count=len(doc.chunks))


@app.get("/api/documents")
async def list_documents() -> list[DocumentOut]:
    return [
        DocumentOut(id=d.id, filename=d.filename, chunk_count=len(d.chunks))
        for d in engine.list_documents()
    ]


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    doc = engine.store.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    engine.remove_document(doc_id)
    return {"deleted": doc_id, "filename": doc.filename}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Streaming chat — returns SSE events."""

    async def event_stream() -> AsyncIterator[str]:
        yield f"data: {json.dumps({'type': 'start'})}\n\n"
        try:
            async for token in engine.query_stream(req.query):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            logger.exception("Chat error")
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
