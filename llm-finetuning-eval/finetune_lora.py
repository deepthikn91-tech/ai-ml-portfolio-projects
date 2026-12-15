"""
finetune_lora.py -- LoRA/PEFT fine-tuning of a small open model.

Fine-tunes `distilgpt2` (small enough to run on a laptop CPU/GPU) on a tiny
instruction dataset using parameter-efficient fine-tuning (LoRA adapters
injected into the attention projections) and the TRL SFTTrainer.

Only the LoRA adapter weights are trained (~0.1% of parameters), which is the
core idea of PEFT: freeze the base model, learn a low-rank update
W' = W + BA, and ship a few MB of adapter weights instead of a full model copy.

Usage:
    python finetune_lora.py                 # trains, saves adapter to ./lora-out
    python finetune_lora.py --epochs 1      # quick smoke run

Requires: transformers, peft, trl, datasets, torch (see requirements.txt).
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "distilgpt2"
DATA_PATH = Path(__file__).parent / "data" / "sample_instructions.jsonl"
OUTPUT_DIR = Path(__file__).parent / "lora-out"


def load_dataset(path: Path) -> Dataset:
    """Load the JSONL instruction file into a HF Dataset with a `text` field.

    Each record is {"instruction": ..., "response": ...}; we render it into a
    simple prompt/response template the causal LM learns to complete.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    texts = [
        f"Instruction: {r['instruction']}\nResponse: {r['response']}"
        for r in rows
    ]
    return Dataset.from_dict({"text": texts})


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune a small LM.")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 family has no pad token

    model = AutoModelForCausalLM.from_pretrained(args.base_model)

    # --- LoRA configuration -------------------------------------------------
    # r=8: rank of the low-rank update. alpha scales it (effective lr factor).
    # target_modules: for GPT-2 the fused attention projection is "c_attn".
    # task_type CAUSAL_LM tells PEFT to wrap for language modelling.
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["c_attn", "c_proj"],
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        logging_steps=5,
        save_strategy="epoch",
        report_to=[],  # evaluate.py handles experiment tracking via W&B
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=load_dataset(DATA_PATH),
        peft_config=lora_config,
    )
    trainer.train()

    # Saves ONLY the adapter weights + tokenizer, not the full base model.
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
