"""
RAG Engine — document processing, embedding, vector search, and LLM generation.

Supports two modes:
  1. OpenAI (production) — uses text-embedding-3-small + gpt-4o-mini
  2. Local (demo)       — uses sentence-transformers + a mock LLM response
Switched via USE_LOCAL_EMBEDDING env var.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    embedding_dim: int = 384  # sentence-transformers all-MiniLM-L6-v2
    use_local: bool = True    # set False + OPENAI_API_KEY for production

    @classmethod
    def from_env(cls) -> RAGConfig:
        use_local = os.getenv("USE_LOCAL_EMBEDDING", "true").lower() != "false"
        return cls(
            chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "64")),
            top_k=int(os.getenv("TOP_K", "5")),
            use_local=use_local,
            embedding_dim=384 if use_local else 1536,
        )


# ---------------------------------------------------------------------------
# Embedding provider
# ---------------------------------------------------------------------------

class EmbeddingProvider:
    """Thin wrapper so the engine doesn't care about local vs API."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._model = None  # lazy via thread pool

    async def _ensure_model(self):
        """Lazy-load sentence-transformers in a thread to avoid blocking the event loop."""
        if self._model is not None:
            return
        import asyncio
        from sentence_transformers import SentenceTransformer

        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: SentenceTransformer("all-MiniLM-L6-v2"),
        )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.config.use_local:
            await self._ensure_model()
            import asyncio
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                lambda: self._model.encode(texts, normalize_embeddings=True).tolist(),
            )
        # --- OpenAI path ---
        import openai
        client = openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        resp = await client.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        return [d.embedding for d in resp.data]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    id: str
    doc_id: str
    content: str
    embedding: list[float] | None = None


@dataclass
class Document:
    id: str
    filename: str
    content: str
    chunks: list[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# In-memory vector store (swap for pgvector in production)
# ---------------------------------------------------------------------------

class VectorStore:
    """Simple in-memory cosine-similarity store — production should use pgvector."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._docs: dict[str, Document] = {}

    def add_document(self, doc: Document) -> None:
        self._docs[doc.id] = doc
        for c in doc.chunks:
            self._chunks[c.id] = c

    def remove_document(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        self._chunks = {k: v for k, v in self._chunks.items() if v.doc_id != doc_id}

    def list_documents(self) -> list[Document]:
        return list(self._docs.values())

    def get_document(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def search(self, query_emb: list[float], top_k: int) -> list[Chunk]:
        import numpy as np

        if not self._chunks:
            return []
        q = np.array(query_emb, dtype=np.float32)
        ids, embs = [], []
        for c in self._chunks.values():
            if c.embedding is not None:
                ids.append(c)
                embs.append(c.embedding)
        if not embs:
            return []
        scores = np.dot(np.array(embs, dtype=np.float32), q)
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [ids[i] for i in top_indices]


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

class RAGEngine:
    """Orchestrates document ingestion, retrieval, and generation."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig.from_env()
        self.embedder = EmbeddingProvider(self.config)
        self.store = VectorStore()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ---- ingestion ----

    async def ingest_text(self, filename: str, content: str) -> Document:
        doc_id = hashlib.sha256(content.encode()).hexdigest()[:16]
        doc = Document(id=doc_id, filename=filename, content=content)

        raw_chunks = self._splitter.split_text(content)
        chunk_texts = [c for c in raw_chunks if c.strip()]
        embeddings = await self.embedder.embed_texts(chunk_texts)

        for i, (text, emb) in enumerate(zip(chunk_texts, embeddings)):
            doc.chunks.append(
                Chunk(
                    id=f"{doc_id}:{i}",
                    doc_id=doc_id,
                    content=text,
                    embedding=emb,
                )
            )
        self.store.add_document(doc)
        logger.info("Ingested %s (%d chunks)", filename, len(doc.chunks))
        return doc

    async def ingest_file(self, filename: str, file_path: str) -> Document:
        content = Path(file_path).read_text(encoding="utf-8")
        return await self.ingest_text(filename, content)

    def remove_document(self, doc_id: str) -> None:
        self.store.remove_document(doc_id)

    def list_documents(self) -> list[Document]:
        return self.store.list_documents()

    # ---- retrieval ----

    async def retrieve(self, query: str) -> list[Chunk]:
        emb = await self.embedder.embed_query(query)
        return self.store.search(emb, self.config.top_k)

    # ---- generation ----

    async def query_stream(self, query: str) -> AsyncIterator[str]:
        """Yield answer tokens from LLM, given retrieved context."""
        chunks = await self.retrieve(query)
        context = "\n\n".join(
            f"[来自文档 {c.doc_id[:8]}] {c.content}" for c in chunks
        )

        if self.config.use_local:
            # Local mode: simulated LLM response
            yield self._build_local_response(query, chunks)
            return

        # --- OpenAI streaming path ---
        import openai
        client = openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        stream = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个文档问答助手。根据提供的上下文回答问题。"
                        "如果上下文不足以回答问题，请如实告知。请用中文回答。"
                    ),
                },
                {"role": "user", "content": f"上下文:\n{context}\n\n问题: {query}"},
            ],
            stream=True,
        )
        async for part in stream:
            token = part.choices[0].delta.content
            if token:
                yield token

    @staticmethod
    def _build_local_response(query: str, chunks: list[Chunk]) -> str:
        """Simple local fallback — shows retrieved chunks as a demo answer."""
        if not chunks:
            return "未检索到相关内容。请先上传文档。"

        lines = [
            f"📄 基于 {len(chunks)} 个相关片段回答：\n",
        ]
        for i, c in enumerate(chunks, 1):
            snippet = c.content[:150].replace("\n", " ")
            lines.append(f"  {i}. [{c.doc_id[:8]}] …{snippet}…\n")
        lines.append(
            "\n💡 提示：本地模式使用模拟 LLM。"
            "设置 OPENAI_API_KEY + USE_LOCAL_EMBEDDING=false 开启真实 LLM 回答。"
        )
        return "".join(lines)
