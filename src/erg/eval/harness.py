"""Model-agnostic eval harness.

Any backend that maps chat messages -> text plugs in:
  - "hf":     local transformers model (Kaggle/Colab GPU)
  - "openai": any OpenAI-compatible endpoint (vLLM, llama.cpp server, Ollama, frontier APIs on free tiers)
  - "rule":   string-similarity baseline (no model, runs anywhere)

    python -m erg.eval.harness --data data/processed/test.jsonl --backend rule --out results/rule.json
    python -m erg.eval.harness --data ... --backend openai --model qwen2.5-3b --base-url http://localhost:8000/v1
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import time

from ..data.prompts import build_prompt, parse_output
from ..data.schema import Pair, read_jsonl
from .metrics import bootstrap_ci, by_slice, expected_calibration_error, prf


# ---------- backends ----------
class RuleBackend:
    """Baseline every model must beat: fuzzy similarity of flattened records."""

    def __init__(self, threshold: float = 0.75):
        self.t = threshold

    def predict(self, p: Pair) -> tuple[str, dict]:
        sim = difflib.SequenceMatcher(None, p.left.text().lower(), p.right.text().lower()).ratio()
        out = {"match": sim >= self.t, "confidence": sim if sim >= self.t else 1 - sim}
        return json.dumps(out), {"tokens_in": 0, "tokens_out": 0}


class OpenAIBackend:
    """Free tiers rate-limit: `sleep` spaces calls out and 429s/5xx are retried with backoff."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 max_tokens: int = 2000, sleep: float = 0.0, retries: int = 6):
        from openai import OpenAI  # pip install openai

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY", "none"))
        self.model, self.max_tokens, self.sleep, self.retries = model, max_tokens, sleep, retries

    def predict(self, p: Pair) -> tuple[str, dict]:
        for attempt in range(self.retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=build_prompt(p), max_tokens=self.max_tokens, temperature=0
                )
                break
            except Exception as e:  # rate limit or transient server error
                if attempt == self.retries - 1:
                    print(f"[give up] {p.uid}: {e}")
                    return "", {"tokens_in": 0, "tokens_out": 0}
                time.sleep(min(60, 5 * 2 ** attempt))
        if self.sleep:
            time.sleep(self.sleep)
        u = r.usage
        return r.choices[0].message.content, {
            "tokens_in": getattr(u, "prompt_tokens", 0), "tokens_out": getattr(u, "completion_tokens", 0)
        }


class HFBackend:
    def __init__(self, model: str, max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto")
        self.max_new_tokens = max_new_tokens

    def predict(self, p: Pair) -> tuple[str, dict]:
        ids = self.tok.apply_chat_template(build_prompt(p), add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out[0, ids.shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True), {"tokens_in": ids.shape[1], "tokens_out": len(gen)}


def make_backend(args):
    if args.backend == "rule":
        return RuleBackend()
    if args.backend == "openai":
        return OpenAIBackend(args.model, args.base_url, sleep=args.sleep)
    if args.backend == "hf":
        return HFBackend(args.model)
    raise ValueError(args.backend)


# ---------- run ----------
def evaluate(pairs: list[Pair], backend, limit: int | None = None) -> dict:
    rows = []
    t0 = time.time()
    for i, p in enumerate(pairs[:limit]):
        text, usage = backend.predict(p)
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1} done", flush=True)
        parsed = parse_output(text)
        pred = int(parsed["match"]) if parsed else 0  # malformed = predicted "no match", counted below
        conf = parsed["confidence"] if parsed else 0.5
        p_match = conf if (parsed and parsed["match"]) else 1 - conf
        rows.append({
            "uid": p.uid, "dataset": p.dataset, "error_type": p.error_type, "label": p.label, "pred": pred,
            "p_match": p_match, "malformed": parsed is None, "injected": bool(p.meta.get("injected")), **usage,
        })
    elapsed = time.time() - t0
    y, yhat = [r["label"] for r in rows], [r["pred"] for r in rows]
    overall = prf(y, yhat)
    overall["f1_ci95"] = bootstrap_ci(y, yhat)
    overall["ece"] = expected_calibration_error(y, [r["p_match"] for r in rows])
    overall["malformed_rate"] = sum(r["malformed"] for r in rows) / max(len(rows), 1)
    overall["n"] = len(rows)
    overall["seconds_per_record"] = elapsed / max(len(rows), 1)
    overall["tokens_in"] = sum(r["tokens_in"] for r in rows)
    overall["tokens_out"] = sum(r["tokens_out"] for r in rows)
    return {
        "overall": overall,
        "by_dataset": by_slice(rows, "dataset"),
        "by_error_type": by_slice(rows, "error_type"),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backend", choices=["rule", "openai", "hf"], default="rule")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (free-tier rate limits)")
    ap.add_argument("--out", default="results/run.json")
    args = ap.parse_args()

    res = evaluate(read_jsonl(args.data), make_backend(args), args.limit)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    o = res["overall"]
    lo, hi = o["f1_ci95"]
    print(f"F1 {o['f1']:.3f} [{lo:.3f}, {hi:.3f}] | P {o['precision']:.3f} R {o['recall']:.3f} "
          f"| ECE {o['ece']:.3f} | malformed {o['malformed_rate']:.1%} | n={o['n']}")
    for k, m in res["by_error_type"].items():
        print(f"  {k:<18} F1 {m['f1']:.3f}  acc {m['accuracy']:.3f}  n={m['n']}")


if __name__ == "__main__":
    main()
