"""Fixed, balanced comparison sample. Every system (rule, base, SFT, GRPO, frontier) is scored on this exact file.

    python scripts/make_sample.py data/processed/test.jsonl data/processed/test_sample_300.jsonl 300
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from erg.data.schema import read_jsonl, write_jsonl  # noqa: E402


def main(src, dst, n="300", seed="7"):
    n, rng = int(n), random.Random(int(seed))
    pairs = sorted(read_jsonl(src), key=lambda p: p.uid)  # stable order before sampling
    pos = [p for p in pairs if p.label == 1]
    neg = [p for p in pairs if p.label == 0]
    sample = rng.sample(pos, min(n // 2, len(pos))) + rng.sample(neg, min(n - n // 2, len(neg)))
    rng.shuffle(sample)
    write_jsonl(sample, dst)
    print(f"{dst}: {len(sample)} pairs ({sum(p.label for p in sample)} matches)")


if __name__ == "__main__":
    main(*sys.argv[1:])
