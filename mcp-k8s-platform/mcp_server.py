"""
mcp_server.py -- A Model Context Protocol (MCP) server.

Exposes three tools over MCP (stdio transport) that any MCP client (an LLM
host such as Claude Desktop, or the FastAPI service in app/) can call:

  * search_documents -- keyword search over a small local document index
  * calculate        -- safe arithmetic evaluation
  * lookup_customer  -- SQLite lookup in a small demo database

MCP standardises how LLM applications discover and call external tools:
the server advertises tools with JSON-Schema inputs, the host model decides
when to call them, and results come back as structured content. This server
uses the official Python SDK's FastMCP helper.

Run standalone:   python mcp_server.py        (speaks MCP over stdio)
Seed the demo DB: python mcp_server.py --seed
"""

import ast
import json
import operator
import sqlite3
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "demo.db"

mcp = FastMCP("portfolio-tools")

# --- A tiny in-memory document index (stands in for a vector store) ---------
DOCUMENTS = [
    {"id": "doc-1", "title": "RAG overview",
     "text": "Retrieval augmented generation grounds an LLM by retrieving "
             "relevant document chunks from a vector store at query time."},
    {"id": "doc-2", "title": "LoRA fine-tuning",
     "text": "LoRA freezes base model weights and trains low-rank adapter "
             "matrices, making fine-tuning cheap and adapters portable."},
    {"id": "doc-3", "title": "Kafka basics",
     "text": "Kafka is a distributed event streaming platform; producers "
             "publish records to topics and consumer groups read them with "
             "managed offsets."},
    {"id": "doc-4", "title": "Model monitoring",
     "text": "Monitoring tracks drift and accuracy of deployed models so "
             "teams can retrain before production performance degrades."},
]


@mcp.tool()
def search_documents(query: str, top_k: int = 2) -> str:
    """Search the local document index for chunks relevant to a query."""
    query_words = set(query.lower().split())
    scored = []
    for doc in DOCUMENTS:
        words = set((doc["title"] + " " + doc["text"]).lower().split())
        overlap = len(query_words & words)
        if overlap:
            scored.append((overlap, doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [
        {"id": doc["id"], "title": doc["title"], "text": doc["text"],
         "score": score}
        for score, doc in scored[:top_k]
    ]
    return json.dumps(results, indent=2)


# --- Safe calculator: parse the expression tree, never eval() raw input ----
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    raise ValueError("Unsupported expression")


@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '12 * (3 + 4)'."""
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
        return str(result)
    except Exception as exc:  # surfaced to the calling model as tool output
        return f"Error: {exc}"


@mcp.tool()
def lookup_customer(customer_id: int) -> str:
    """Look up a customer record by ID in the demo SQLite database."""
    if not DB_PATH.exists():
        return "Database not seeded yet; run: python mcp_server.py --seed"
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT id, name, plan, region FROM customers WHERE id = ?",
            (customer_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return f"No customer with id {customer_id}"
    return json.dumps(
        {"id": row[0], "name": row[1], "plan": row[2], "region": row[3]},
        indent=2)


def seed_db() -> None:
    """Create the demo customers table with a few sample rows."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS customers "
        "(id INTEGER PRIMARY KEY, name TEXT, plan TEXT, region TEXT)")
    conn.executemany(
        "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?)",
        [(1, "Asha Rao", "growth", "us-east"),
         (2, "Ben Carter", "starter", "us-west"),
         (3, "Mei Lin", "enterprise", "eu-central")])
    conn.commit()
    conn.close()
    print(f"Seeded {DB_PATH}")


if __name__ == "__main__":
    if "--seed" in sys.argv:
        seed_db()
    else:
        mcp.run()  # stdio transport by default
