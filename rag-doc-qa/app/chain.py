"""Retrieval + answer chain.

Flow: question -> FAISS similarity search -> context assembly -> LLM answer
with source citations. If no OpenAI key is configured, an extractive fallback
returns the most relevant passage directly, so retrieval quality can still be
demoed and evaluated offline.
"""
import os

from langchain_core.documents import Document

from .config import settings
from .vectorstore import get_store, search

PROMPT_TEMPLATE = """Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know.
Cite the source filename for each fact you use.

Context:
{context}

Question: {question}

Answer:"""


def _format_context(docs: list[Document]) -> str:
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        parts.append(f"[{source} p.{page}] {doc.page_content}")
    return "\n\n".join(parts)


def _llm_answer(question: str, context: str) -> str | None:
    """Compose an answer with an LLM, or return None if no key is set."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings.llm_model, temperature=0)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return llm.invoke(prompt).content


def answer_question(question: str, k: int | None = None) -> dict:
    """Answer a question against the indexed documents.

    Returns {"answer": str, "sources": [...], "chunks": [...]} where sources
    are the filenames the answer was grounded in.
    """
    store = get_store()
    docs = search(store, question, k=k)
    context = _format_context(docs)

    answer = _llm_answer(question, context)
    mode = "llm"
    if answer is None:
        # Extractive fallback: the top retrieved passage is the answer.
        answer = docs[0].page_content.strip() if docs else "No relevant content found."
        mode = "extractive-fallback"

    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    return {
        "answer": answer,
        "sources": sources,
        "mode": mode,
        "chunks": [
            {"source": d.metadata.get("source"), "text": d.page_content} for d in docs
        ],
    }
