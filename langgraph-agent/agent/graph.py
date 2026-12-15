"""LangGraph multi-step tool-calling agent.

Graph design:

    START -> planner -> executor --+--> approval --+--> executor (loop)
                                    |               |
                                    +--> responder -> END

- planner:   decomposes the task into an ordered list of tool steps.
             Rule-based routing by default (deterministic, runs offline);
             swap in an LLM planner by replacing `_plan`.
- executor:  runs the current step's tool and records the result.
- approval:  human-in-the-loop checkpoint. Steps that query the database
             pause here via LangGraph's interrupt() until a human approves
             or rejects them; rejected steps are skipped, not executed.
- responder: composes the final answer from the collected tool results.

State is checkpointed with MemorySaver, keyed by thread_id, which is what
makes the pause/resume approval flow possible.
"""
import re
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .tools import TOOLS

# Tools that must pass the human approval checkpoint before executing.
APPROVAL_REQUIRED = {"sql_query"}


class AgentState(TypedDict):
    task: str
    plan: list[dict]  # [{"tool": <name>, "input": <str>}]
    step_index: int
    results: list[str]
    approved_steps: list[int]
    pending_step: int  # step index waiting on approval, -1 when none
    final_answer: str


# ------------------------------------------------------------------ planner
def _sql_for(segment: str) -> str:
    """Map a natural-language data request to a canned read-only query."""
    s = segment.lower()
    if "revenue" in s or "sales" in s:
        return (
            "SELECT ROUND(SUM(p.price * o.quantity), 2) AS total_revenue "
            "FROM orders o JOIN products p ON p.id = o.product_id"
        )
    if "best" in s or "most ordered" in s or "top" in s:
        return (
            "SELECT p.name, SUM(o.quantity) AS units FROM orders o "
            "JOIN products p ON p.id = o.product_id "
            "GROUP BY p.name ORDER BY units DESC LIMIT 1"
        )
    if "stock" in s or "inventory" in s:
        return "SELECT name, stock FROM products WHERE stock < 50 ORDER BY stock"
    if "how many" in s and "product" in s:
        return "SELECT COUNT(*) AS product_count FROM products"
    return "SELECT id, name, category, price, stock FROM products"


def _route_segment(segment: str) -> dict:
    s = segment.lower()
    if any(w in s for w in ("product", "order", "sales", "revenue", "stock",
                            "inventory", "database", "sql")):
        return {"tool": "sql_query", "input": _sql_for(segment)}
    if any(w in s for w in ("search", "look up", "find out", "latest", "news")):
        return {"tool": "web_search", "input": segment}
    expr = re.search(r"\d[\d\s.+\-*/()%]*\d", segment)
    if expr:
        return {"tool": "calculator", "input": expr.group(0).strip()}
    return {"tool": "web_search", "input": segment}


def _plan(task: str) -> list[dict]:
    """Split a task into steps on 'and then' / ';' and route each segment."""
    segments = [s.strip() for s in re.split(r"\s+and then\s+|;", task) if s.strip()]
    return [_route_segment(seg) for seg in segments] or [
        {"tool": "web_search", "input": task}
    ]


def planner(state: AgentState) -> dict:
    if state["plan"]:
        return {}
    return {"plan": _plan(state["task"]), "step_index": 0, "pending_step": -1}


# ----------------------------------------------------------------- executor
def executor(state: AgentState) -> dict:
    idx = state["step_index"]
    if idx >= len(state["plan"]):
        return {}
    step = state["plan"][idx]

    # Gate: sensitive tools pause for the approval node instead of running.
    if step["tool"] in APPROVAL_REQUIRED and idx not in state["approved_steps"]:
        return {"pending_step": idx}

    fn, _desc = TOOLS[step["tool"]]
    output = fn(step["input"])
    return {
        "results": state["results"]
        + [f"{step['tool']}({step['input']}) -> {output}"],
        "step_index": idx + 1,
        "pending_step": -1,
    }


def route_after_executor(state: AgentState) -> str:
    if state.get("pending_step", -1) >= 0:
        return "approval"
    if state["step_index"] < len(state["plan"]):
        return "executor"
    return "responder"


# ----------------------------------------------------------------- approval
def approval(state: AgentState) -> dict:
    """Human-in-the-loop checkpoint (LangGraph interrupt).

    Execution pauses here and the pending tool call is surfaced to the
    caller. Resume with Command(resume={"approve": True/False}).
    """
    idx = state["pending_step"]
    step = state["plan"][idx]
    decision = interrupt(
        {
            "action": "approve_tool_call",
            "tool": step["tool"],
            "input": step["input"],
            "message": f"Approve running {step['tool']} with input: {step['input']}?",
        }
    )
    approved = bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)
    if approved:
        return {"approved_steps": state["approved_steps"] + [idx], "pending_step": -1}
    return {
        "results": state["results"]
        + [f"{step['tool']}({step['input']}) -> SKIPPED (rejected by human reviewer)"],
        "step_index": idx + 1,
        "pending_step": -1,
    }


# ---------------------------------------------------------------- responder
def responder(state: AgentState) -> dict:
    lines = [f"Task: {state['task']}", "", "Steps executed:"]
    lines += [f"  {i}. {r}" for i, r in enumerate(state["results"], start=1)]
    return {"final_answer": "\n".join(lines)}


# -------------------------------------------------------------------- graph
def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner)
    builder.add_node("executor", executor)
    builder.add_node("approval", approval)
    builder.add_node("responder", responder)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_conditional_edges(
        "executor",
        route_after_executor,
        {"approval": "approval", "executor": "executor", "responder": "responder"},
    )
    builder.add_edge("approval", "executor")
    builder.add_edge("responder", END)

    # The checkpointer persists state per thread_id so an interrupted run
    # can be resumed exactly where it paused for approval.
    return builder.compile(checkpointer=MemorySaver())


def initial_state(task: str) -> AgentState:
    return {
        "task": task,
        "plan": [],
        "step_index": 0,
        "results": [],
        "approved_steps": [],
        "pending_step": -1,
        "final_answer": "",
    }
