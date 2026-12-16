# MCP Server + Model Service Platform (Kubernetes, CI/CD)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/mcp-k8s-platform/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

A personal portfolio project (built December 2026) that connects three
pieces of the modern AI platform stack: a **Model Context Protocol (MCP)**
server that exposes tools to LLM applications, a **FastAPI** model service
with a **Streamlit** UI, and the deployment/CI scaffolding around them —
**Docker**, **Kubernetes** manifests, and a **GitHub Actions** pipeline.

## What it does

1. **`mcp_server.py`** — An MCP server (official Python SDK, FastMCP) with
   three tools any MCP host can discover and call:
   - `search_documents` — keyword search over a small local document index
   - `calculate` — safe arithmetic evaluation (AST-based, no raw `eval`)
   - `lookup_customer` — SQLite lookup in a demo database
2. **`app/main.py`** — A FastAPI model service (`/health`, `/predict`,
   `/tools/search`). The search endpoint invokes the MCP tool, showing the
   service acting as an MCP client.
3. **`app/streamlit_app.py`** — A Streamlit UI over the service.
4. **`k8s/`** — Kubernetes manifests: Deployment (2 replicas, resource
   requests/limits, liveness + readiness probes), Service, ConfigMap.
5. **`.github/workflows/ci.yml`** — GitHub Actions CI: install, flake8 lint,
   byte-compile, Docker image build on every push/PR.
6. **`Dockerfile`** — Container image for the FastAPI service.

## Architecture

```
MCP host / LLM app ──MCP (stdio)──> mcp_server.py
                                      ├─ search_documents
                                      ├─ calculate
                                      └─ lookup_customer (SQLite)

Browser ──> Streamlit UI ──HTTP──> FastAPI service ──> /predict (model)
                                                └────> /tools/search (MCP tool)
FastAPI service runs in Docker, deployed by k8s/ manifests;
GitHub Actions CI lints, compiles, and builds the image on every change.
```

## How to run

```bash
pip install -r requirements.txt
python mcp_server.py --seed                 # create the demo SQLite DB
python mcp_server.py                        # MCP server on stdio
uvicorn app.main:app --port 8000            # model service
streamlit run app/streamlit_app.py          # UI on http://localhost:8501
docker build -t portfolio/model-service .   # container image
kubectl apply -f k8s/                       # deploy to a local cluster
```

## Interview walkthrough

- **What is MCP and why does it matter?** Before MCP, every LLM app wired
  tools ad hoc. MCP is a standard protocol: servers advertise tools with
  JSON-Schema inputs, hosts (models) discover and call them uniformly, so
  one tool server works with any compliant client. This server uses the
  SDK's FastMCP decorator style — define a typed Python function, get a
  discoverable tool.
- **Tool design choices:** Tools return JSON strings so the calling model
  can parse results; the calculator parses an AST and whitelists operators
  instead of calling `eval` on model-generated text (a real injection risk
  when the input comes from an LLM); the SQLite lookup uses parameterised
  queries.
- **Deployment shape:** The Deployment runs 2 replicas with CPU/memory
  requests and limits (so the scheduler can place pods and noisy neighbours
  are contained), a liveness probe (restart a wedged pod) and a readiness
  probe (keep unready pods out of the Service's endpoints). Configuration
  lives in a ConfigMap, not the image, so the same image promotes across
  environments. The Service is ClusterIP — internal by default; external
  exposure is a separate, deliberate step (Ingress/LoadBalancer).
- **CI pipeline:** Every push runs lint + byte-compile + a Docker build,
  so a broken image is caught before it can be deployed; in a fuller setup
  the next stages would push to a registry and `kubectl rollout` the new
  image.
- **Why FastAPI + Streamlit?** FastAPI gives typed, async-friendly APIs
  with automatic OpenAPI docs from Pydantic models; Streamlit gives a
  shareable demo UI in pure Python — together they are the fastest honest
  path from "model" to "something a stakeholder can click".

## Skills demonstrated

MCP (Model Context Protocol) server development, Kubernetes (Deployments,
Services, ConfigMaps, probes, resource limits), GitHub Actions CI/CD,
Streamlit, FastAPI, Docker, SQLite, Python.
