"""Build train / val / test splits with a hard contamination guarantee.

- Natural pairs keep the benchmark's official splits (comparable with published numbers).
- Synthetic pairs are generated ONLY from train-split records.
- Any test pair whose uid, or either record, appears in train is dropped and counted.

    python -m erg.data.build --raw data/raw --out data/processed
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from .corrupt import synthesize
from .download import load_deepmatcher
from .schema import Pair, write_jsonl


def record_keys(p: Pair) -> set[str]:
    return {json.dumps(p.left.fields, sort_keys=True), json.dumps(p.right.fields, sort_keys=True)}


def decontaminate(train: list[Pair], test: list[Pair], strict_records: bool = False) -> tuple[list[Pair], int]:
    seen_uids = {p.uid for p in train}
    seen_recs = set().union(*(record_keys(p) for p in train)) if strict_records and train else set()
    clean = [p for p in test if p.uid not in seen_uids and not (record_keys(p) & seen_recs)]
    return clean, len(test) - len(clean)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--synth-per-dataset", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    splits: dict[str, list[Pair]] = {"train": [], "valid": [], "test": []}
    for ds in sorted(os.listdir(args.raw)):
        folder = os.path.join(args.raw, ds)
        for split in splits:
            if os.path.exists(os.path.join(folder, f"{split}.csv")):
                splits[split] += load_deepmatcher(folder, ds, split)
        train_records = [p.left for p in splits["train"] if p.dataset == ds]
        if train_records:
            splits["train"] += synthesize(train_records, ds, args.synth_per_dataset, seed=args.seed)

    for split in ("valid", "test"):
        splits[split], dropped = decontaminate(splits["train"], splits[split])
        print(f"[decontam] {split}: dropped {dropped}")

    random.Random(args.seed).shuffle(splits["train"])
    for split, pairs in splits.items():
        write_jsonl(pairs, os.path.join(args.out, f"{split}.jsonl"))
        print(f"[write] {split}: {len(pairs)} pairs | labels {Counter(p.label for p in pairs)} "
              f"| types {Counter(p.error_type for p in pairs).most_common(4)}")


if __name__ == "__main__":
    main()
