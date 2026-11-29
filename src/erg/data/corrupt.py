"""Synthetic corruption generator.

Each corruption has a known ground truth, so the resulting pairs give *verifiable* rewards for RL
and a clean per-error-type breakdown for evals. The taxonomy mirrors real catalogue-QA failure modes.

Positive corruptions (label stays 1 - same entity, messier record):
    typo, abbreviation, field_swap, missing_field, casing_noise, unit_format
Hard negatives (label 0 - looks the same, is a different entity):
    variant_mislabel  (e.g. "Remix", "Live", "Pro", "XL", "2nd Edition")
    numeric_drift     (model numbers / catalogue numbers that differ by one digit)
"""
from __future__ import annotations

import copy
import random
import re

from .schema import Pair, Record

ABBREV = {
    "featuring": "feat.", "international": "intl.", "limited": "ltd.", "company": "co.",
    "incorporated": "inc.", "edition": "ed.", "version": "ver.", "black": "blk", "and": "&",
}
VARIANT_SUFFIXES = [
    "(Remix)", "(Live)", "(Acoustic)", "(Radio Edit)", "(Extended Mix)", "(Remastered)",
    "Pro", "Plus", "Mini", "XL", "2nd Edition", "(Instrumental)",
]


def _text_fields(r: Record) -> list[str]:
    return [k for k, v in r.fields.items() if isinstance(v, str) and len(v) > 2]


def typo(r: Record, rng: random.Random) -> Record:
    r = copy.deepcopy(r)
    keys = _text_fields(r)
    if not keys:
        return r
    k = rng.choice(keys)
    s = r.fields[k]
    i = rng.randrange(len(s) - 1)
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    elif op == "drop":
        s = s[:i] + s[i + 1:]
    else:
        s = s[:i] + s[i] + s[i:]
    r.fields[k] = s
    return r


def abbreviation(r: Record, rng: random.Random) -> Record:
    r = copy.deepcopy(r)
    for k in _text_fields(r):
        for full, short in ABBREV.items():
            r.fields[k] = re.sub(rf"\b{full}\b", short, r.fields[k], flags=re.I)
    return r


def field_swap(r: Record, rng: random.Random) -> Record:
    r = copy.deepcopy(r)
    keys = _text_fields(r)
    if len(keys) >= 2:
        a, b = rng.sample(keys, 2)
        r.fields[a], r.fields[b] = r.fields[b], r.fields[a]
    return r


def missing_field(r: Record, rng: random.Random) -> Record:
    r = copy.deepcopy(r)
    keys = [k for k in r.fields if r.fields[k] not in (None, "")]
    if len(keys) >= 2:
        r.fields[rng.choice(keys[1:])] = ""  # never blank the first (primary) field
    return r


def casing_noise(r: Record, rng: random.Random) -> Record:
    r = copy.deepcopy(r)
    for k in _text_fields(r):
        r.fields[k] = rng.choice([str.upper, str.lower, str.title])(r.fields[k])
    return r


def variant_mislabel(r: Record, rng: random.Random) -> Record:
    """Hard negative: append a variant marker to the primary text field."""
    r = copy.deepcopy(r)
    keys = _text_fields(r)
    if keys:
        r.fields[keys[0]] = f"{r.fields[keys[0]]} {rng.choice(VARIANT_SUFFIXES)}"
    r.id = r.id + "_variant"
    return r


def numeric_drift(r: Record, rng: random.Random) -> Record | None:
    """Hard negative: change one digit in a model / catalogue number. None if no digits present."""
    r = copy.deepcopy(r)
    for k in _text_fields(r):
        digits = [m.start() for m in re.finditer(r"\d", r.fields[k])]
        if digits:
            i = rng.choice(digits)
            s = r.fields[k]
            r.fields[k] = s[:i] + str((int(s[i]) + rng.randint(1, 9)) % 10) + s[i + 1:]
            r.id = r.id + "_drift"
            return r
    return None


POSITIVE = {
    "typo": typo, "abbreviation": abbreviation, "field_swap": field_swap,
    "missing_field": missing_field, "casing_noise": casing_noise,
}
NEGATIVE = {"variant_mislabel": variant_mislabel, "numeric_drift": numeric_drift}


def synthesize(records: list[Record], dataset: str, n: int, neg_ratio: float = 0.5, seed: int = 0) -> list[Pair]:
    rng = random.Random(seed)
    out: list[Pair] = []
    attempts = 0
    while len(out) < n and attempts < n * 10:
        attempts += 1
        base = rng.choice(records)
        if rng.random() < neg_ratio:
            name, fn = rng.choice(list(NEGATIVE.items()))
            other, label = fn(base, rng), 0
        else:
            name, fn = rng.choice(list(POSITIVE.items()))
            other, label = fn(base, rng), 1
        if other is None or other.fields == base.fields:
            continue
        out.append(Pair(left=base, right=other, label=label, dataset=f"{dataset}_synth", error_type=name))
    return out
