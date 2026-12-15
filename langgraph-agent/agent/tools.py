"""Tools available to the agent.

Three tools, each a plain function returning a string:

- calculator: safe arithmetic evaluation (AST-walked, no eval()).
- web_search: search interface. Ships with a deterministic stub so the demo
  runs offline; plug in a real provider (Tavily, SerpAPI, ...) by replacing
  the body of `web_search` - the graph does not care.
- sql_query: read-only SELECT queries against a sample SQLite database
  (created by db_setup.py). Non-SELECT statements are rejected.
"""
import ast
import operator
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "sample.db"

# ---------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '128 * 46 + 7'."""
    try:
        tree = ast.parse(expression, mode="eval")
        return f"{expression} = {_eval_node(tree):g}"
    except Exception as exc:  # noqa: BLE001 - surface any parse/eval error
        return f"Calculator error: {exc}"


# --------------------------------------------------------------- web search
def web_search(query: str) -> str:
    """Search the web for `query`.

    STUB implementation: returns a clearly-labelled placeholder so the agent
    graph can be demoed offline. Replace this body with a real search API
    call (the function signature and return format stay the same).
    """
    return (
        f"[web_search stub] No live search provider configured. "
        f"Query received: '{query}'. Plug a provider into agent/tools.py "
        f"to return real results here."
    )


# -------------------------------------------------------------------- SQL
def sql_query(sql: str) -> str:
    """Run a read-only SELECT against the sample SQLite database.

    Tables: products(id, name, category, price, stock),
            orders(id, product_id, quantity, order_date).
    """
    if not DB_PATH.exists():
        return "Database not initialised. Run: python -m agent.db_setup"
    if not sql.strip().lower().startswith("select"):
        return "Rejected: only SELECT queries are allowed."
    try:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(sql).fetchall()
    except sqlite3.Error as exc:
        return f"SQL error: {exc}"
    if not rows:
        return "Query returned no rows."
    return "\n".join(" | ".join(str(col) for col in row) for row in rows[:20])


# Registry used by the executor node: name -> (function, description)
TOOLS = {
    "calculator": (calculator, "arithmetic, e.g. '128 * 46'"),
    "web_search": (web_search, "look something up on the web"),
    "sql_query": (sql_query, "SELECT queries over the sample products/orders DB"),
}
