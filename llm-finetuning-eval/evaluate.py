"""
evaluate.py -- Base vs LoRA fine-tuned model evaluation harness.

Generates answers from the base model and from the LoRA-adapted model on a
small held-out prompt set, then scores both with RAGAS-style metrics
implemented in plain Python:

  * faithfulness        -- fraction of answer claims supported by the context
                           (approximated by content-word overlap per sentence)
  * context precision   -- fraction of retrieved context chunks that are
                           relevant to the question (rank-aware)
  * answer relevancy    -- overlap between the question and the answer

In production you would swap these approximations for the RAGAS library
(LLM-judge based); the harness structure -- generate, score, compare, log --
is identical. Results are logged to Weights & Biases (wandb) so base vs
fine-tuned runs can be compared in one experiment-tracking dashboard.

Usage:
    python evaluate.py                 # scores both models, logs to W&B
    python evaluate.py --offline       # skips W&B logging
"""

import argparse
import json
import re
from pathlib import Path

BASE_MODEL = "distilgpt2"
ADAPTER_DIR = Path(__file__).parent / "lora-out"

# Tiny held-out eval set: question + gold context the answer must stay
# faithful to. Kept deliberately small so the harness runs in minutes.
EVAL_SET = [
    {
        "question": "What does a RAG pipeline do?",
        "context": [
            "Retrieval augmented generation retrieves relevant documents "
            "from a vector store and conditions the language model on them.",
            "The sky is blue because of Rayleigh scattering.",
        ],
        "reference": "It retrieves relevant documents and uses them to ground the model's answer.",
    },
    {
        "question": "What is LoRA?",
        "context": [
            "LoRA freezes the base model weights and trains low-rank "
            "adapter matrices injected into attention layers.",
            "Gradient descent updates model parameters using a loss function.",
        ],
        "reference": "A parameter-efficient fine-tuning method that trains low-rank adapters.",
    },
    {
        "question": "Why monitor a deployed model?",
        "context": [
            "Monitoring detects data drift and performance degradation "
            "so teams can retrain before accuracy drops in production.",
            "Docker packages applications into containers.",
        ],
        "reference": "To detect drift and degradation early and trigger retraining.",
    },
]

STOPWORDS = set("the a an is are was were do does did what why how of to in on for and or it its".split())


def content_words(text: str) -> set:
    """Lowercased content words (stopwords removed) for overlap scoring."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS}


def faithfulness(answer: str, context_chunks: list) -> float:
    """Share of answer sentences whose content words appear in the context.

    A sentence counts as 'supported' when at least half of its content words
    occur somewhere in the retrieved context -- a cheap proxy for the
    claim-extraction + entailment check RAGAS performs with an LLM judge.
    """
    context_vocab = set()
    for chunk in context_chunks:
        context_vocab |= content_words(chunk)
    sentences = [s for s in re.split(r"[.!?]", answer) if s.strip()]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        words = content_words(sentence)
        if words and len(words & context_vocab) / len(words) >= 0.5:
            supported += 1
    return supported / len(sentences)


def context_precision(question: str, context_chunks: list) -> float:
    """Rank-aware precision of the retrieved chunks.

    A chunk is 'relevant' if it shares content words with the question.
    Precision@k is averaged with a rank weight so relevant chunks ranked
    earlier score higher (the RAGAS context-precision idea).
    """
    q_words = content_words(question)
    hits = [1 if content_words(c) & q_words else 0 for c in context_chunks]
    if not hits:
        return 0.0
    score, found = 0.0, 0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            found += 1
            score += found / rank
    return score / found if found else 0.0


def answer_relevancy(question: str, answer: str) -> float:
    """Cosine-style overlap between question and answer content words."""
    q, a = content_words(question), content_words(answer)
    if not q or not a:
        return 0.0
    return len(q & a) / (len(q) * len(a)) ** 0.5


def generate(model, tokenizer, question: str, context_chunks: list) -> str:
    """Greedy-decode a short answer conditioned on the retrieved context."""
    import torch

    prompt = (
        "Context: " + " ".join(context_chunks)
        + f"\nInstruction: {question}\nResponse:"
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    return text.strip()


def score_model(model, tokenizer) -> dict:
    """Run the full eval set through one model and average the metrics."""
    totals = {"faithfulness": 0.0, "context_precision": 0.0, "answer_relevancy": 0.0}
    for item in EVAL_SET:
        answer = generate(model, tokenizer, item["question"], item["context"])
        totals["faithfulness"] += faithfulness(answer, item["context"])
        totals["context_precision"] += context_precision(item["question"], item["context"])
        totals["answer_relevancy"] += answer_relevancy(item["question"], answer)
    return {k: round(v / len(EVAL_SET), 4) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA model.")
    parser.add_argument("--offline", action="store_true",
                        help="Skip Weights & Biases logging.")
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    print("Scoring base model...")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    base_scores = score_model(base, tokenizer)

    print("Scoring LoRA fine-tuned model...")
    tuned = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    tuned_scores = score_model(tuned, tokenizer)

    results = {"base": base_scores, "lora_finetuned": tuned_scores}
    print(json.dumps(results, indent=2))

    if not args.offline:
        # Experiment tracking: one W&B run, both models' metrics logged so
        # the comparison lives in a single dashboard/table.
        import wandb

        wandb.init(project="llm-finetuning-eval", name="base-vs-lora")
        for model_name, scores in results.items():
            for metric, value in scores.items():
                wandb.log({f"{model_name}/{metric}": value})
        wandb.finish()
        print("Metrics logged to Weights & Biases (project: llm-finetuning-eval).")


if __name__ == "__main__":
    main()
