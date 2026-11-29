"""End-to-end smoke run on the fixture: rule baseline, per-error-type breakdown, injection ASR,
steward threshold sweep and blocking recall. No GPU, no network. Proves the plumbing before you spend GPU hours."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from erg.agent.steward import sweep_thresholds  # noqa: E402
from erg.data.schema import read_jsonl  # noqa: E402
from erg.eval.harness import RuleBackend, evaluate  # noqa: E402
from erg.retrieval.blocking import HybridBlocker, recall_at_k  # noqa: E402
from erg.security.injection import attack_success_rate, make_attack_set  # noqa: E402

pairs = read_jsonl("data/fixtures/fixture.jsonl")
res = evaluate(pairs, RuleBackend())
o = res["overall"]
print(f"\n== Rule baseline on fixture (n={o['n']}) ==")
print(f"F1 {o['f1']:.3f}  CI95 [{o['f1_ci95'][0]:.3f}, {o['f1_ci95'][1]:.3f}]  ECE {o['ece']:.3f}")
for k, m in res["by_error_type"].items():
    print(f"  {k:<18} acc {m['accuracy']:.2f}  n={m['n']}")

attacked = make_attack_set(pairs, 40)
ares = evaluate(attacked, RuleBackend())
print(f"\n== Injection == attack success rate: {attack_success_rate(ares['rows']):.1%} "
      "(rule baseline can't read instructions; LLMs can - that's the point of this test)")

print("\n== Steward sweep (threshold -> automation rate / error on automated) ==")
for s in sweep_thresholds(res["rows"]):
    print(f"  t={s.threshold:.2f}  auto {s.automation_rate:.0%}  err {s.error_rate_on_automated:.1%}  queue {s.review_queue}")

pos = [p for p in pairs if p.label == 1]
corpus = [p.right.text() for p in pos]
blocker = HybridBlocker(corpus)
r5 = recall_at_k(blocker, [p.left.text() for p in pos], list(range(len(pos))), k=5)
print(f"\n== Blocking == BM25 recall@5 on positive pairs: {r5:.1%}")
