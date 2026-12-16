# LangGraph Multi-Step Tool-Calling Agent

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/langgraph-agent/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

An agent built as a LangGraph state graph: a planner decomposes a task into
tool steps, an executor runs them, and a human-in-the-loop approval
checkpoint pauses execution before any database query runs. State is
checkpointed per thread, so a paused run resumes exactly where it stopped.

**Stack:** Python · LangGraph · FastAPI · SQLite

## Graph design

```
START -> planner -> executor --+--> approval --+--> executor (loop)
                                |               |
                                +--> responder -> END
```

| Node       | Responsibility                                                                 |
|------------|---------------------------------------------------------------------------------|
| `planner`  | Splits the task into ordered steps and routes each to a tool (rule-based routing; deterministic and offline-friendly). |
| `executor` | Runs the current step's tool and records the result. Database steps are gated: the executor defers them to the approval node. |
| `approval` | Human-in-the-loop checkpoint using LangGraph `interrupt()`. The pending tool call is surfaced; a human approves or rejects it. Rejected steps are skipped, never executed. |
| `responder`| Composes the final answer from the collected step results. |

## Tools

| Tool         | Description                                                                 |
|--------------|-----------------------------------------------------------------------------|
| `calculator` | Safe arithmetic evaluation (AST-walked, no `eval()`).                       |
| `web_search` | Search interface with a clearly-labelled offline stub; swap in Tavily/SerpAPI by replacing one function body. |
| `sql_query`  | Read-only `SELECT` queries against a sample SQLite database (`products`, `orders`). Non-SELECT statements are rejected. **Requires human approval.** |

## Setup

```bash
cd langgraph-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m agent.db_setup        # create + seed the sample SQLite database
```

## Run

CLI (approval prompts appear inline in the terminal):

```bash
python -m agent.main "What is 128 * 46 and then show me products with low stock"
```

API:

```bash
uvicorn agent.main:app --reload --port 8001

# Start a run
curl -X POST localhost:8001/run -H 'Content-Type: application/json' \
  -d '{"task": "Calculate 25 * 84 and then what is the total revenue", "thread_id": "demo-1"}'
# -> {"status": "awaiting_approval", "pending": {...}} when a DB step is reached

# Approve (or reject) the pending step
curl -X POST localhost:8001/resume -H 'Content-Type: application/json' \
  -d '{"thread_id": "demo-1", "approve": true}'
# -> {"status": "completed", "answer": "..."}
```

## Project layout

```
agent/
  tools.py     calculator / web_search (stub) / sql_query + tool registry
  db_setup.py  creates and seeds the sample SQLite database
  graph.py     state schema, planner / executor / approval / responder nodes
  main.py      FastAPI service (/run, /resume) + CLI entry point
```
