"""
app/main.py -- Small FastAPI model service.

A minimal text-classification service (keyword-based sentiment demo model)
that represents the kind of ML microservice the Kubernetes manifests in
../k8s deploy. It also demonstrates the service acting as an MCP *client*:
the /tools/search endpoint forwards a query to the MCP server tool logic
(in-process import for the demo; a production deployment would call the
MCP server over its transport instead).

Run locally:  uvicorn app.main:app --reload --port 8000
Endpoints:    GET /health, POST /predict, POST /tools/search
"""

import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from mcp_server import search_documents  # noqa: E402  (demo: in-process call)

app = FastAPI(title="Portfolio Model Service", version="1.0.0")

POSITIVE = {"great", "good", "excellent", "love", "fast", "happy", "best"}
NEGATIVE = {"bad", "slow", "broken", "hate", "poor", "worst", "buggy"}


class PredictRequest(BaseModel):
    text: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 2


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    """Toy sentiment model: transparent keyword scoring (demo stand-in for
    a trained classifier; the deployment shape around it is the point)."""
    words = set(request.text.lower().split())
    pos, neg = len(words & POSITIVE), len(words & NEGATIVE)
    label = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    return {"label": label, "positive_hits": pos, "negative_hits": neg}


@app.post("/tools/search")
def tools_search(request: SearchRequest) -> dict:
    """Invoke the MCP server's document-search tool and return its result."""
    import json

    return {"results": json.loads(search_documents(request.query, request.top_k))}
