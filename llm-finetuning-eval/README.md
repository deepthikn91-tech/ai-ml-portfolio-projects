# LLM Fine-Tuning (LoRA/PEFT) + Evaluation Harness

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepthikn91-tech/ai-ml-portfolio-projects/blob/main/llm-finetuning-eval/run_in_colab.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/deepthikn91-tech/ai-ml-portfolio-projects)

Codespaces opens the whole repo - cd into this folder and follow the Run steps below.

A personal portfolio project (built December 2026) that demonstrates the full
fine-tuning workflow on a small scale: parameter-efficient fine-tuning of an
open language model, followed by a structured evaluation comparing the base
model against the fine-tuned model, with experiment tracking.

## What it does

1. **`finetune_lora.py`** — Fine-tunes `distilgpt2` on a small instruction
   dataset (`data/sample_instructions.jsonl`) using **LoRA adapters** via the
   Hugging Face **PEFT** library and the **TRL** `SFTTrainer`. Only the
   low-rank adapter weights are trained and saved.
2. **`evaluate.py`** — Runs a held-out question/context set through both the
   base model and the LoRA-adapted model, scores the outputs with
   **RAGAS-style metrics implemented in plain Python** (faithfulness, context
   precision, answer relevancy), prints a comparison table, and logs all
   metrics to **Weights & Biases** for experiment tracking.

## Architecture

```
data/sample_instructions.jsonl
        |
        v
finetune_lora.py  (transformers + peft LoRA + trl SFTTrainer)
        |
        v
   lora-out/  (adapter weights only, a few MB)
        |
        v
evaluate.py  ->  base model vs PeftModel(base + adapter)
        |            |
        v            v
  RAGAS-style    Weights & Biases
  metric fns     (wandb run: base/* and lora_finetuned/*)
```

## How to run

```bash
pip install -r requirements.txt
python finetune_lora.py --epochs 3     # writes adapter to ./lora-out
python evaluate.py                     # scores both models, logs to W&B
python evaluate.py --offline           # same, without W&B logging
```

## Interview walkthrough

- **Why LoRA instead of full fine-tuning?** Full fine-tuning updates every
  weight and needs a full model copy per task. LoRA freezes the base model
  and learns a low-rank update `W' = W + BA` in the attention projections
  (`c_attn`/`c_proj` for GPT-2). Trainable parameters drop to ~0.1%, the
  adapter file is a few MB, and one base model can serve many adapters.
- **Rank and alpha:** `r=8` sets the adapter capacity; `lora_alpha=16` scales
  the update (effective scale alpha/r = 2). Higher rank fits more task
  behaviour but risks overfitting small datasets like this one.
- **Why SFT (supervised fine-tuning)?** The dataset is instruction/response
  pairs, so the training objective is next-token prediction on the rendered
  prompt template — the standard first stage before any preference tuning
  (RLHF/DPO).
- **Evaluation design:** Accuracy alone says little about a RAG-style system,
  so the harness scores *faithfulness* (are answer claims supported by the
  retrieved context?), *context precision* (were the retrieved chunks
  relevant, and ranked well?), and *answer relevancy*. These mirror the
  RAGAS framework's metrics; here they are approximated with content-word
  overlap instead of an LLM judge so the harness runs offline, and the
  scoring functions can be swapped for real RAGAS without changing the
  harness structure.
- **Experiment tracking:** Both models' metrics go into a single W&B run
  under namespaced keys (`base/faithfulness`, `lora_finetuned/faithfulness`,
  ...) so runs are comparable across experiments instead of living in
  terminal output.

## Skills demonstrated

LLM fine-tuning (LoRA/PEFT), supervised fine-tuning (TRL SFTTrainer),
LLM evaluation frameworks (RAGAS-style metrics), Weights & Biases experiment
tracking, Hugging Face ecosystem (transformers, datasets, PEFT), Python.
