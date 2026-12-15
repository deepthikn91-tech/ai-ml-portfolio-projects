"""Embedding model factory.

A single function returns a LangChain `Embeddings` object so the rest of the
pipeline never cares which backend is configured:

- "local"  -> HuggingFace sentence-transformers (default, no API key needed)
- "openai" -> OpenAI embeddings API (requires OPENAI_API_KEY)
"""
from langchain_core.embeddings import Embeddings

from .config import settings


def get_embeddings() -> Embeddings:
    if settings.embedding_backend == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)
