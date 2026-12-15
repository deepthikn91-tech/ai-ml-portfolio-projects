"""Document loading and chunking.

Loads every .txt / .md / .pdf file in the data directory, tags each document
with its source filename, and splits it into overlapping chunks sized for
embedding-based retrieval.
"""
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

SUPPORTED = {".txt", ".md", ".pdf"}


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": page_no},
                )
            )
    return docs


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": path.name, "page": 1})]


def load_documents(data_dir: str | None = None) -> list[Document]:
    """Load all supported documents from `data_dir` (default: settings)."""
    folder = Path(data_dir or settings.data_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Data directory not found: {folder}")

    docs: list[Document] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            continue
        docs.extend(_load_pdf(path) if path.suffix.lower() == ".pdf" else _load_text(path))

    if not docs:
        raise ValueError(f"No supported documents found in {folder}")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks for indexing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def load_and_chunk(data_dir: str | None = None) -> list[Document]:
    return chunk_documents(load_documents(data_dir))


if __name__ == "__main__":
    chunks = load_and_chunk()
    print(f"Loaded {len(chunks)} chunks from {os.path.abspath(settings.data_dir)}")
