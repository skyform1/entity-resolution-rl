"""Stage 1: supervised fine-tuning (LoRA, 4-bit) to teach the output format and the basic task.

Free-tier target: one Kaggle T4 (16 GB). Unsloth keeps a 1.5-3B model + LoRA well inside that.

    python -m erg.train.sft --config configs/default.yaml
"""
from __future__ import annotations

import argparse

import yaml

from ..data.prompts import build_prompt, target_completion
from ..data.schema import read_jsonl


def to_sft_rows(path: str, limit: int | None = None) -> list[dict]:
    rows = []
    for p in read_jsonl(path)[:limit]:
        msgs = build_prompt(p) + [{"role": "assistant", "content": target_completion(p)}]
        rows.append({"messages": msgs})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    m, s = cfg["model"], cfg["sft"]

    from unsloth import FastLanguageModel  # must be imported before trl/transformers
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    bf16 = torch.cuda.get_device_capability()[0] >= 8  # T4/P100 lack bf16 -> fp16

    model, tok = FastLanguageModel.from_pretrained(
        m["base"], max_seq_length=m["max_seq_len"], load_in_4bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model, r=m["lora_r"], lora_alpha=m["lora_alpha"], lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=cfg["seed"],
    )
    train = Dataset.from_list(to_sft_rows(cfg["data"]["train"], s.get("limit")))

    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=train,
        args=SFTConfig(
            output_dir=s["output_dir"], per_device_train_batch_size=s["batch_size"],
            gradient_accumulation_steps=s["grad_accum"], learning_rate=s["lr"], num_train_epochs=s["epochs"],
            logging_steps=10, save_steps=200, save_total_limit=2, seed=cfg["seed"], report_to="none", bf16=bf16, fp16=not bf16,
        ),
    )
    trainer.train(resume_from_checkpoint=s.get("resume", False) or None)  # free GPUs disconnect: resume
    model.save_pretrained(s["output_dir"] + "/final")
    tok.save_pretrained(s["output_dir"] + "/final")


if __name__ == "__main__":
    main()
