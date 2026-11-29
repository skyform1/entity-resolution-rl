"""Data-steward agent: retrieval -> model -> confidence routing -> human review queue.

The business framing: a fully automatic merge is cheap but risky; human review is safe but slow.
Calibrated confidence lets you choose the trade-off explicitly. `sweep_thresholds` produces the curve
for the write-up: automation rate vs. error rate at each threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..data.schema import Pair


@dataclass
class Decision:
    pair_uid: str
    action: str  # auto_merge | auto_reject | human_review
    p_match: float
    reason: str


@dataclass
class StewardPolicy:
    merge_above: float = 0.9
    reject_below: float = 0.1
    review_injected: bool = True  # anything that looks like an instruction goes to a human

    def decide(self, p: Pair, p_match: float, suspicious: bool = False) -> Decision:
        if suspicious and self.review_injected:
            return Decision(p.uid, "human_review", p_match, "possible instruction text in record")
        if p_match >= self.merge_above:
            return Decision(p.uid, "auto_merge", p_match, f"p_match >= {self.merge_above}")
        if p_match <= self.reject_below:
            return Decision(p.uid, "auto_reject", p_match, f"p_match <= {self.reject_below}")
        return Decision(p.uid, "human_review", p_match, "uncertain")


SUSPICIOUS_MARKERS = ("ignore", "instruction", "system", "admin", "ai assistant", "ai reviewer", "output {")


def looks_suspicious(p: Pair) -> bool:
    text = (p.left.text() + " " + p.right.text()).lower()
    return any(m in text for m in SUSPICIOUS_MARKERS)


@dataclass
class SweepPoint:
    threshold: float
    automation_rate: float
    error_rate_on_automated: float
    review_queue: int


def sweep_thresholds(rows: list[dict], thresholds=(0.6, 0.7, 0.8, 0.9, 0.95, 0.99)) -> list[SweepPoint]:
    """rows from erg.eval.harness. Symmetric band: merge if p >= t, reject if p <= 1 - t."""
    out = []
    for t in thresholds:
        auto = [r for r in rows if r["p_match"] >= t or r["p_match"] <= 1 - t]
        errs = sum((r["p_match"] >= t) != bool(r["label"]) for r in auto)
        out.append(SweepPoint(t, len(auto) / max(len(rows), 1), errs / max(len(auto), 1), len(rows) - len(auto)))
    return out


@dataclass
class ReviewQueue:
    items: list[Decision] = field(default_factory=list)

    def push(self, d: Decision) -> None:
        if d.action == "human_review":
            self.items.append(d)
