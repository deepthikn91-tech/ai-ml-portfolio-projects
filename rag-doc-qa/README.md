# RAG Document Q&A

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/rag-doc-qa/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

A retrieval-augmented generation (RAG) service that answers questions over a
folder of documents. Documents are chunked, embedded, and stored in a FAISS
index; at query time the most relevant chunks are retrieved and passed to an
LLM, which answers with source citations. A FastAPI endpoint exposes the
whole pipeline, and an offline evaluation script measures retrieval quality.

**Stack:** Python · LangChain · FAISS · sentence-transformers / OpenAI embeddings · FastAPI

## Architecture

```
documents (.txt/.md/.pdf)
        |
        v
  ingest.py  -- load + RecursiveCharacterTextSplitter (800 chars, 120 overlap)
        |
        v
  embeddings.py -- sentence-transformers (local) or OpenAI embeddings
        |
        v
  vectorstore.py -- FAISS index, persisted to ./index
        |
        v
  chain.py -- similarity search (top-k) -> context assembly -> LLM answer
              (extractive fallback when no OPENAI_API_KEY is set)
        |
        v
  main.py -- FastAPI:  GET /health · POST /ingest · POST /ask
```

## Setup

```bash
cd rag-doc-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No API key is required for the default setup: embeddings run locally with
sentence-transformers and answers fall back to extractive mode. To use an
LLM for composed answers, set `OPENAI_API_KEY`. To switch embeddings to
OpenAI, set `RAG_EMBEDDINGS=openai`.

## Run

```bash
# 1. Build the index from sample_data/ (or drop in your own documents)
python -m app.vectorstore

# 2. Start the API
uvicorn app.main:app --reload --port 8000

# 3. Ask a question
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How many vacation days do new employees get?"}'
```

Response:

```json
{
  "answer": "New employees receive 15 days of paid vacation per year...",
  "sources": ["handbook.txt"],
  "mode": "llm"
}
```

## Evaluate

```bash
python evaluate.py
```

Reports retrieval hit-rate@k (did retrieval surface the evidence?) and a
mean answer keyword score over `sample_data/eval_questions.json`.

## Project layout

```
app/
  config.py       environment-driven settings
  ingest.py       document loading + chunking
  embeddings.py   embedding backend factory (local / OpenAI)
  vectorstore.py  FAISS build / load / search
  chain.py        retrieval + answer generation with citations
  main.py         FastAPI service
evaluate.py       retrieval hit-rate + answer scoring
sample_data/      fictional sample handbook + eval questions
```
