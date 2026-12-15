"""Entry points for the LangGraph agent demo: FastAPI service + CLI.

API:
  POST /run     {"task": "...", "thread_id": "demo-1"}
                -> {"status": "completed", "answer": "..."}
                or {"status": "awaiting_approval", "pending": {...}}
  POST /resume  {"thread_id": "demo-1", "approve": true}
                -> resumes a run paused at the approval checkpoint.

CLI:
  python -m agent.main "What is 128 * 46 and then show me low stock products"
  (the CLI prompts y/n inline when the approval checkpoint is hit)

Setup:  python -m agent.db_setup   # creates the sample SQLite database
Run:    uvicorn agent.main:app --reload --port 8001
"""
import sys
import uuid

from fastapi import FastAPI
from langgraph.types import Command
from pydantic import BaseModel, Field

from .graph import build_graph, initial_state

app = FastAPI(title="LangGraph Tool-Calling Agent", version="1.0.0")
graph = build_graph()


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3)
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    approve: bool


def _respond(result: dict, thread_id: str) -> dict:
    """Translate a graph result into an API response."""
    interrupts = result.get("__interrupt__") or []
    if interrupts:
        return {
            "status": "awaiting_approval",
            "thread_id": thread_id,
            "pending": interrupts[0].value,
        }
    return {
        "status": "completed",
        "thread_id": thread_id,
        "answer": result.get("final_answer", ""),
    }


@app.post("/run")
def run(req: RunRequest) -> dict:
    thread_id = req.thread_id or uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state(req.task), config)
    return _respond(result, thread_id)


@app.post("/resume")
def resume(req: ResumeRequest) -> dict:
    config = {"configurable": {"thread_id": req.thread_id}}
    result = graph.invoke(Command(resume={"approve": req.approve}), config)
    return _respond(result, req.thread_id)


# --------------------------------------------------------------------- CLI
def cli(task: str) -> None:
    thread_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state(task), config)

    # Approval loop: whenever the graph pauses, ask the human at the terminal.
    while result.get("__interrupt__"):
        pending = result["__interrupt__"][0].value
        print(f"\nAPPROVAL REQUIRED: {pending['message']}")
        choice = input("Approve? [y/N] ").strip().lower()
        result = graph.invoke(
            Command(resume={"approve": choice == "y"}), config
        )

    print("\n" + result["final_answer"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m agent.main "<task>"')
        raise SystemExit(1)
    cli(" ".join(sys.argv[1:]))
