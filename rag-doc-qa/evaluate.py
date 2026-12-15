"""Offline evaluation for the RAG demo.

Two lightweight metrics over the sample eval set (sample_data/eval_questions.json):

1. Retrieval hit-rate@k - fraction of questions where at least one retrieved
   chunk contains the expected keyword (i.e. retrieval surfaced the evidence).
2. Answer keyword score - fraction of expected keywords present in the final
   answer (works for both the LLM and extractive-fallback modes).

Run:  python evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.chain import answer_question  # noqa: E402
from app.vectorstore import get_store, search  # noqa: E402

EVAL_FILE = Path(__file__).parent / "sample_data" / "eval_questions.json"


def main() -> None:
    cases = json.loads(EVAL_FILE.read_text())
    store = get_store()

    hits, scores = 0, []
    for case in cases:
        question = case["question"]
        expected = [kw.lower() for kw in case["expected_keywords"]]

        chunks = search(store, question)
        retrieved_text = " ".join(c.page_content.lower() for c in chunks)
        hit = any(kw in retrieved_text for kw in expected)
        hits += int(hit)

        result = answer_question(question)
        answer_text = result["answer"].lower()
        score = sum(kw in answer_text for kw in expected) / len(expected)
        scores.append(score)

        print(f"[{'HIT ' if hit else 'MISS'}] {question}  (answer score {score:.2f})")

    n = len(cases)
    print(f"\nRetrieval hit-rate@{len(chunks)}: {hits}/{n} = {hits / n:.2f}")
    print(f"Mean answer keyword score:       {sum(scores) / n:.2f}")


if __name__ == "__main__":
    main()
