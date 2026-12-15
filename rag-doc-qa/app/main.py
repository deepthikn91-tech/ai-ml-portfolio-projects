"""FastAPI service for the RAG document Q&A demo.

Endpoints:
  GET  /health  -> service status
  POST /ingest  -> (re)build the FAISS index from the data directory
  POST /ask     -> {"question": "..."} -> grounded answer + sources

Run:  uvicorn app.main:app --reload --port 8000
Try:  curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
        -d '{"question": "How many vacation days do new employees get?"}'
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .chain import answer_question
from .vectorstore import build_index

app = FastAPI(title="RAG Document Q&A", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    mode: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "rag-doc-qa"}


@app.post("/ingest")
def ingest() -> dict:
    store = build_index()
    return {"status": "indexed", "vectors": store.index.ntotal}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    result = answer_question(req.question, k=req.top_k)
    return AskResponse(
        answer=result["answer"], sources=result["sources"], mode=result["mode"]
    )
