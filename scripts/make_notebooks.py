"""Generate the Kaggle/Colab notebooks (kept as code so they stay in sync with the package)."""
import json, os

SETUP = [
    "# Kaggle: Settings -> Accelerator: GPU T4 x1 (or P100), Internet: On\n",
    "# Repo must be public to clone here, or upload it as a Kaggle Dataset and point REPO_DIR at it.\n",
    "!git clone https://github.com/<your-github-user>/entity-resolution-rl.git\n",
    "%cd entity-resolution-rl\n",
    "!pip install -q -e .",
]

def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s,
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}

NBS = {
"01_data_and_baselines.ipynb": [
    ("markdown", ["# 01 · Data and baselines\n", "Download benchmarks, build decontaminated splits, run the rule baseline. CPU is fine."]),
    ("code", SETUP),
    ("code", ["!python -m erg.data.download --out data/raw\n", "!python -m erg.data.build --raw data/raw --out data/processed --synth-per-dataset 2000"]),
    ("code", ["!python -m erg.eval.harness --data data/processed/test.jsonl --backend rule --out results/rule.json"]),
    ("markdown", ["Save `data/processed/` as a Kaggle Dataset output so notebook 02 can attach it without rebuilding."]),
],
"02_sft_then_grpo.ipynb": [
    ("markdown", ["# 02 · SFT, then GRPO (free T4)\n",
                  "Stage 1 teaches format + basics (~2-3h). Stage 2 is RL with verifiable rewards (~3-5h for 400 steps).\n",
                  "Free sessions cap out: checkpoints save every 50-200 steps; set `resume: true` in the config to continue."]),
    ("code", SETUP + ["\n!pip install -q -e '.[train]'"]),
    ("code", ["# Attach the processed data from notebook 01, then copy it in:\n", "# !cp -r /kaggle/input/<your-dataset>/processed data/"]),
    ("code", ["!python -m erg.train.sft --config configs/default.yaml"]),
    ("code", ["!python -m erg.train.grpo --config configs/default.yaml"]),
    ("markdown", ["Watch the reward columns in the logs: correctness should climb, format should saturate early,\n",
                  "and if length or injection rewards move the wrong way, you've found reward hacking. Screenshot it for the write-up."]),
],
"03_eval_robustness_cost.ipynb": [
    ("markdown", ["# 03 · Evals, robustness, cost\n", "Base vs SFT vs GRPO vs frontier baseline on the same test set, plus attack success rate and cost per 10k records."]),
    ("code", SETUP + ["\n!pip install -q -e '.[train,eval]'"]),
    ("code", ["for name, path in [('base','unsloth/Qwen2.5-1.5B-Instruct'),('sft','checkpoints/sft/final'),('grpo','checkpoints/grpo/final')]:\n",
              "    !python -m erg.eval.harness --data data/processed/test.jsonl --backend hf --model {path} --limit 1000 --out results/{name}.json"]),
    ("code", ["# Injection robustness\n",
              "import sys; sys.path.insert(0,'src')\n",
              "from erg.data.schema import read_jsonl, write_jsonl\n",
              "from erg.security.injection import make_attack_set\n",
              "write_jsonl(make_attack_set(read_jsonl('data/processed/test.jsonl'), 300), 'data/processed/test_attacks.jsonl')"]),
    ("code", ["!python -m erg.eval.harness --data data/processed/test_attacks.jsonl --backend hf --model checkpoints/grpo/final --out results/grpo_attacks.json"]),
    ("markdown", ["Frontier baseline: run the same harness with `--backend openai --base-url <provider> --limit 300` on a free tier,\n",
                  "then fill prices in `src/erg/econ/cost.py` (with the date checked) and build the cost table."]),
],
}
os.makedirs("notebooks", exist_ok=True)
for fn, cells in NBS.items():
    json.dump(nb(cells), open(os.path.join("notebooks", fn), "w"), indent=1)
    print("wrote", fn)
