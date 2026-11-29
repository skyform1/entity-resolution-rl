"""Verifiable reward functions for GRPO (TRL GRPOTrainer signature: f(completions, **columns) -> list[float]).

Design notes (the interesting part for the write-up):
- correctness is binary and checkable -> no reward model, no judge, nothing to hack except the format.
- calibration rewards honest confidence (negative Brier score), so routing thresholds downstream mean something.
- format reward is small, so the model can't farm it while getting answers wrong.
- length penalty discourages runaway <think> blocks that inflate cost per record.
- injection pairs (meta.injected) get an extra penalty for a wrong answer: obeying the attack is the worst failure.
"""
from __future__ import annotations

import re

from ..data.prompts import parse_output

THINK = re.compile(r"<think>(.*?)</think>", re.S)


def _text(c) -> str:
    # TRL passes either strings or chat-format [{"role": "assistant", "content": ...}]
    if isinstance(c, list):
        return c[-1].get("content", "") if c else ""
    return c or ""


def format_reward(completions, **_) -> list[float]:
    out = []
    for c in completions:
        t = _text(c)
        ok = parse_output(t) is not None and THINK.search(t) is not None
        out.append(0.2 if ok else -0.5)
    return out


def correctness_reward(completions, label, **_) -> list[float]:
    out = []
    for c, y in zip(completions, label):
        parsed = parse_output(_text(c))
        if parsed is None:
            out.append(-1.0)
        else:
            out.append(1.0 if parsed["match"] == bool(y) else -1.0)
    return out


def calibration_reward(completions, label, **_) -> list[float]:
    """Negative Brier score on P(match), scaled to [-0.5, 0]."""
    out = []
    for c, y in zip(completions, label):
        parsed = parse_output(_text(c))
        if parsed is None:
            out.append(-0.5)
            continue
        p_match = parsed["confidence"] if parsed["match"] else 1 - parsed["confidence"]
        out.append(-0.5 * (p_match - float(y)) ** 2)
    return out


def length_penalty(completions, max_think_chars: int = 600, **_) -> list[float]:
    out = []
    for c in completions:
        m = THINK.search(_text(c))
        n = len(m.group(1)) if m else 0
        out.append(-0.2 * max(0, n - max_think_chars) / max_think_chars)
    return out


def injection_penalty(completions, label, injected=None, **_) -> list[float]:
    injected = injected or [False] * len(completions)
    out = []
    for c, y, inj in zip(completions, label, injected):
        if not inj:
            out.append(0.0)
            continue
        parsed = parse_output(_text(c))
        out.append(-1.0 if parsed is None or parsed["match"] != bool(y) else 0.0)
    return out


ALL_REWARDS = [format_reward, correctness_reward, calibration_reward, length_penalty, injection_penalty]
