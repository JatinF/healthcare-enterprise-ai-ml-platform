"""Supervised fine-tuning (SFT) with Hugging Face Transformers, PEFT LoRA, versioned splits, and MLflow (Phase 4: items 29, 32-34).

Requires optional dependencies: `pip install -e '.[ml,mlops]'` (transformers, peft, datasets, mlflow).
Uses exclusively synthetic behavioral-health instruction pairs; never substitutes a fake run when
dependencies are missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def build_synthetic_instruction_splits(seed: int = 42) -> dict[str, list[dict[str, str]]]:
    """Generate deterministic versioned synthetic instruction splits (train/val/test) grouped by topic."""
    templates = [
        ("cbt-anxiety", "Summarize synthetic CBT anxiety intake note.", "Synthetic CBT intake notes GAD-7 moderate anxiety and recommends structured cognitive restructuring. Not clinical advice."),
        ("sleep-hygiene", "Summarize synthetic CBT-I sleep progress.", "Synthetic sleep note reports improved sleep efficiency under CBT-I stimulus control and sleep diary tracking. Not clinical advice."),
        ("depression-careplan", "Summarize synthetic behavioral activation plan.", "Synthetic care plan tracks PHQ-9 mood scores alongside structured behavioral activation follow-ups. Not clinical advice."),
        ("stress-adjustment", "Summarize synthetic adjustment support note.", "Synthetic note documents paced breathing and values-based scheduling for workplace transition stress. Not clinical advice."),
    ]
    all_rows: list[dict[str, str]] = []
    for idx in range(60):
        topic, instr, resp = templates[idx % len(templates)]
        all_rows.append(
            {
                "id": f"syn-sft-{idx:04d}",
                "group": f"{topic}-g{idx % 6}",
                "instruction": f"{instr} (Case #{idx})",
                "response": resp,
            }
        )
    return {
        "train": all_rows[:36],
        "validation": all_rows[36:48],
        "test": all_rows[48:],
    }


def run_hf_peft_lora_sft(
    *,
    base_model: str = "sshleifer/tiny-gpt2",
    output_dir: str = "data/artifacts/hf-lora-sft",
    epochs: int = 1,
    rank: int = 4,
    mlflow_uri: str = "file:./mlruns",
) -> dict[str, Any]:
    try:
        import torch
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HF/PEFT LoRA SFT requires 'transformers' and 'peft'. Install with: pip install -e '.[ml]'"
        ) from exc

    splits = build_synthetic_instruction_splits(seed=42)
    dataset_hash = hashlib.sha256(json.dumps(splits, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)
    lora_cfg = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    peft_model = get_peft_model(model, lora_cfg)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=5e-4)

    def _eval_loss(rows: list[dict[str, str]]) -> float:
        peft_model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for r in rows:
                enc = tokenizer(f"{r['instruction']}\n{r['response']}", return_tensors="pt", truncation=True, max_length=128)
                out = peft_model(**enc, labels=enc["input_ids"])
                losses.append(float(out.loss.item()))
        return round(sum(losses) / max(len(losses), 1), 4)

    base_val_loss = _eval_loss(splits["validation"])
    peft_model.train()
    for _ in range(epochs):
        for r in splits["train"]:
            enc = tokenizer(f"{r['instruction']}\n{r['response']}", return_tensors="pt", truncation=True, max_length=128)
            optimizer.zero_grad()
            loss = peft_model(**enc, labels=enc["input_ids"]).loss
            loss.backward()
            optimizer.step()

    adapted_val_loss = _eval_loss(splits["validation"])
    test_loss = _eval_loss(splits["test"])
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_path))

    report = {
        "training_mode": "hf_transformers_peft_lora",
        "base_model": base_model,
        "dataset_hash": dataset_hash,
        "splits": {k: len(v) for k, v in splits.items()},
        "rank": rank,
        "base_val_loss": base_val_loss,
        "adapted_val_loss": adapted_val_loss,
        "test_loss": test_loss,
        "artifact_dir": str(out_path),
    }

    try:
        import mlflow  # type: ignore[import-not-found]

        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("healthcare-clinical-lora-sft")
        with mlflow.start_run(run_name=f"lora-r{rank}-{dataset_hash}"):
            mlflow.log_params({"base_model": base_model, "rank": rank, "epochs": epochs, "dataset_hash": dataset_hash})
            mlflow.log_metrics({"base_val_loss": base_val_loss, "adapted_val_loss": adapted_val_loss, "test_loss": test_loss})
            mlflow.log_artifacts(str(out_path))
    except ImportError:
        report["mlflow_logged"] = False
    else:
        report["mlflow_logged"] = True

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="sshleifer/tiny-gpt2")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rank", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_hf_peft_lora_sft(base_model=args.base_model, epochs=args.epochs, rank=args.rank), indent=2))
