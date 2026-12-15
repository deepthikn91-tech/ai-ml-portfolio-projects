"""FAISS vector store: build, persist, load, and search the chunk index."""
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .config import settings
from .embeddings import get_embeddings
from .ingest import load_and_chunk


def build_index(data_dir: str | None = None, index_dir: str | None = None) -> FAISS:
    """Embed all chunks from the data directory and persist a FAISS index."""
    chunks = load_and_chunk(data_dir)
    store = FAISS.from_documents(chunks, get_embeddings())
    out = Path(index_dir or settings.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out))
    return store


def load_index(index_dir: str | None = None) -> FAISS:
    """Load a previously built index from disk."""
    path = Path(index_dir or settings.index_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build one first: python -m app.vectorstore"
        )
    return FAISS.load_local(
        str(path), get_embeddings(), allow_dangerous_deserialization=True
    )


def get_store() -> FAISS:
    """Return the on-disk index, building it on first use."""
    try:
        return load_index()
    except FileNotFoundError:
        return build_index()


def search(store: FAISS, question: str, k: int | None = None) -> list[Document]:
    """Return the top-k most relevant chunks for a question."""
    return store.similarity_search(question, k=k or settings.top_k)


if __name__ == "__main__":
    store = build_index()
    print(f"Index built with {store.index.ntotal} vectors -> {settings.index_dir}")
