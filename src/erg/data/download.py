"""Download public entity-matching benchmarks.

Sources (all free, research use):
- DeepMatcher benchmark suite (Mudgal et al., SIGMOD 2018): Abt-Buy, Amazon-Google, Walmart-Amazon, DBLP-ACM
- MusicBrainz: open music metadata (CC0 core data) - used for the music-catalogue slice

Run on Kaggle/Colab (internet on) or locally:
    python -m erg.data.download --out data/raw
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import urllib.request
import zipfile

DEEPMATCHER_ROOT = "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data"
DEEPMATCHER_BASE = f"{DEEPMATCHER_ROOT}/Structured"
DATASETS = {
    "abt_buy": f"{DEEPMATCHER_ROOT}/Textual/Abt-Buy/abt_buy_exp_data.zip",
    "amazon_google": f"{DEEPMATCHER_BASE}/Amazon-Google/amazon_google_exp_data.zip",
    "walmart_amazon": f"{DEEPMATCHER_BASE}/Walmart-Amazon/walmart_amazon_exp_data.zip",
    "dblp_acm": f"{DEEPMATCHER_BASE}/DBLP-ACM/dblp_acm_exp_data.zip",
}
# NOTE: URLs on academic hosts move. If one 404s, search "deepmatcher datasets <name>" and update here.


def fetch(name: str, url: str, out: str) -> str:
    target = os.path.join(out, name)
    if os.path.exists(target) and os.listdir(target):
        print(f"[skip] {name} already present")
        return target
    os.makedirs(target, exist_ok=True)
    print(f"[get ] {name} <- {url}")
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.namelist():
            if member.endswith(".csv"):
                with open(os.path.join(target, os.path.basename(member)), "wb") as f:
                    f.write(z.read(member))
    return target


def load_deepmatcher(folder: str, dataset: str, split: str):
    """DeepMatcher layout: tableA.csv, tableB.csv, train/valid/test.csv with ltable_id, rtable_id, label."""
    from .schema import Pair, Record

    def table(fn):
        with open(os.path.join(folder, fn), encoding="utf-8-sig", errors="replace") as f:
            return {row["id"]: row for row in csv.DictReader(f)}

    a, b = table("tableA.csv"), table("tableB.csv")
    pairs = []
    with open(os.path.join(folder, f"{split}.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            la, rb = dict(a[row["ltable_id"]]), dict(b[row["rtable_id"]])  # copy: rows are reused across pairs
            pairs.append(
                Pair(
                    left=Record(id=la.pop("id"), fields=la, source=f"{dataset}:A"),
                    right=Record(id=rb.pop("id"), fields=rb, source=f"{dataset}:B"),
                    label=int(row["label"]),
                    dataset=dataset,
                )
            )
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--only", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    for name in args.only:
        try:
            fetch(name, DATASETS[name], args.out)
        except Exception as e:  # keep going; one dead link shouldn't block the rest
            print(f"[fail] {name}: {e}")


if __name__ == "__main__":
    main()
