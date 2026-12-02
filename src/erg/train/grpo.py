"""Stage 2: GRPO with verifiable rewards (Shao et al. 2024; popularised by DeepSeek-R1, 2025).

For each prompt the policy samples a group of completions; advantages are rewards relative to the group mean,
so no value model is needed - the reason it fits on a free T4. Rewards live in erg/train/rewards.py.

Training mix: hard natural pairs + synthetic hard negatives + ~10% injected pairs (adversarial training).

    python -m erg.train.grpo --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import random

import yaml

from ..data.prompts import build_prompt
from ..data.schema import read_jsonl
from ..security.injection import make_attack_set
from .rewards import ALL_REWARDS


def to_grpo_rows(path: str, limit: int | None, injection_frac: float, seed: int) -> list[dict]:
    pairs = read_jsonl(path)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    pairs = pairs[:limit]
    pairs += make_attack_set(pairs, int(len(pairs) * injection_frac), seed=seed)
    rng.shuffle(pairs)
    return [
        {"prompt": build_prompt(p), "label": p.label, "injected": bool(p.meta.get("injected")),
         "error_type": p.error_type}
        for p in pairs
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    m, g = cfg["model"], cfg["grpo"]

    from unsloth import FastLanguageModel  # must be imported before trl/transformers
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    bf16 = torch.cuda.get_device_capability()[0] >= 8  # T4/P100 lack bf16 -> fp16

    model, tok = FastLanguageModel.from_pretrained(
        g["init_from"], max_seq_length=m["max_seq_len"], load_in_4bit=True
    )
    if not hasattr(model, "peft_config"):
        model = FastLanguageModel.get_peft_model(
            model, r=m["lora_r"], lora_alpha=m["lora_alpha"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth", random_state=cfg["seed"],
        )
    train = Dataset.from_list(to_grpo_rows(cfg["data"]["train"], g.get("limit"), g["injection_frac"], cfg["seed"]))

    trainer = GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=ALL_REWARDS, train_dataset=train,
        args=GRPOConfig(
            output_dir=g["output_dir"], learning_rate=g["lr"], per_device_train_batch_size=g["batch_size"],
            gradient_accumulation_steps=g["grad_accum"], num_generations=g["num_generations"],
            max_completion_length=g["max_completion_len"], max_steps=g["max_steps"],
            beta=g["kl_beta"], logging_steps=5, save_steps=50, save_total_limit=2,
            seed=cfg["seed"], report_to="none", bf16=bf16, fp16=not bf16,
        ),
    )
    trainer.train(resume_from_checkpoint=g.get("resume", False) or None)
    model.save_pretrained(g["output_dir"] + "/final")
    tok.save_pretrained(g["output_dir"] + "/final")


if __name__ == "__main__":
    main()
