"""Configuration for the RAG document Q&A demo.

All settings come from environment variables with sensible local defaults,
so the demo runs out of the box with a local embedding model and a FAISS
index persisted on disk.
"""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    # Folder with source documents (.txt / .md / .pdf) and the FAISS index dir.
    data_dir: str = os.getenv("RAG_DATA_DIR", "sample_data")
    index_dir: str = os.getenv("RAG_INDEX_DIR", "index")

    # Embedding backend: "local" (sentence-transformers) or "openai".
    embedding_backend: str = os.getenv("RAG_EMBEDDINGS", "local")
    embedding_model: str = os.getenv(
        "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # LLM used to compose answers. If OPENAI_API_KEY is not set, the chain
    # falls back to an extractive answerer (best passage returned verbatim),
    # so the retrieval half of the demo works with zero API keys.
    llm_model: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")

    # Chunking / retrieval knobs.
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))


settings = Settings()
