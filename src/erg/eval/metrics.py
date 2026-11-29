"""Metrics with uncertainty. A results table without confidence intervals is a vibe, not a finding."""
from __future__ import annotations

import random
from collections import defaultdict


def prf(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


def bootstrap_ci(y_true, y_pred, metric="f1", n=1000, alpha=0.05, seed=0) -> tuple[float, float]:
    rng = random.Random(seed)
    idx = list(range(len(y_true)))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(prf([y_true[i] for i in s], [y_pred[i] for i in s])[metric])
    vals.sort()
    return vals[int(alpha / 2 * n)], vals[int((1 - alpha / 2) * n) - 1]


def expected_calibration_error(y_true, p_match, bins=10) -> float:
    buckets = defaultdict(list)
    for y, p in zip(y_true, p_match):
        buckets[min(int(p * bins), bins - 1)].append((y, p))
    n = len(y_true)
    return sum(
        len(b) / n * abs(sum(y for y, _ in b) / len(b) - sum(p for _, p in b) / len(b))
        for b in buckets.values()
    )


def by_slice(rows: list[dict], key: str) -> dict[str, dict[str, float]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = {}
    for k, g in sorted(groups.items()):
        m = prf([r["label"] for r in g], [r["pred"] for r in g])
        m["n"] = len(g)
        out[k] = m
    return out
