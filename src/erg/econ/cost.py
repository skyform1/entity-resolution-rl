"""Cost per 10,000 records: the number executives remember.

API cost uses list prices per million tokens (fill PRICES from the provider's pricing page on the day you run,
and record that date in the results). Self-hosted cost uses GPU hourly price x measured throughput.
On free Kaggle/Colab GPUs the cash cost is 0; report the equivalent rented-GPU cost too, so the claim
holds up for a company that would have to pay for hardware.
"""
from __future__ import annotations

# USD per 1M tokens: (input, output). PLACEHOLDERS - update from official pricing pages before publishing.
PRICES: dict[str, tuple[float, float]] = {
    "frontier-large": (0.0, 0.0),
    "frontier-small": (0.0, 0.0),
}
# Equivalent on-demand rental, USD/hour. PLACEHOLDERS - check current marketplace prices.
GPU_HOURLY: dict[str, float] = {"T4": 0.0, "L4": 0.0, "A100-40GB": 0.0}


def api_cost_per_10k(tokens_in: int, tokens_out: int, n_records: int, model: str) -> float:
    pin, pout = PRICES[model]
    per_record = (tokens_in * pin + tokens_out * pout) / 1e6 / max(n_records, 1)
    return per_record * 10_000


def selfhost_cost_per_10k(seconds_per_record: float, gpu: str, concurrency: int = 1) -> float:
    hours = 10_000 * seconds_per_record / concurrency / 3600
    return hours * GPU_HOURLY[gpu]


def cost_table(results: dict[str, dict]) -> list[dict]:
    """results: {name: {"overall": {...}, "pricing": ("api", model) | ("gpu", gpu, concurrency)}}"""
    rows = []
    for name, r in results.items():
        o, pricing = r["overall"], r["pricing"]
        if pricing[0] == "api":
            c = api_cost_per_10k(o["tokens_in"], o["tokens_out"], o["n"], pricing[1])
        else:
            c = selfhost_cost_per_10k(o["seconds_per_record"], pricing[1], pricing[2] if len(pricing) > 2 else 1)
        rows.append({"system": name, "f1": o["f1"], "usd_per_10k": c})
    return sorted(rows, key=lambda x: x["usd_per_10k"])
