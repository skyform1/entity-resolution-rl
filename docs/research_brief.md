# Research brief

## Executive summary (for operating leaders)

Every company with customers, products or suppliers carries duplicate and conflicting records. They cause double-counted revenue, failed payouts, wrong inventory and compliance exposure. Matching them has historically meant rules that break on edge cases, or manual review that doesn't scale.

Frontier AI models now match records well, but at scale they're expensive, slow, and send sensitive data to a third party. This project asks whether a small model a company can run on its own hardware can do the same job, and whether an attacker could manipulate it by planting instructions inside a record.

The output is a decision tool, not just a model: for any confidence threshold, it shows how much of the matching work is automated and what error rate that automation carries. That turns "should we trust AI here?" into a measurable trade-off.

## Research questions

1. **Accuracy:** does SFT + GRPO on a 1.5–3B model reach frontier-level F1 on standard entity-matching benchmarks?
2. **Hard cases:** where does each system fail, by error type (variants, numeric drift, missing fields, field swaps)?
3. **Calibration:** does adding a calibration reward make confidence reliable enough to route work automatically?
4. **Robustness:** how often do planted instructions in record fields flip the answer, and does adversarial RL training reduce it?
5. **Economics:** what is the cost per 10,000 records for each system, at equal accuracy?

## Method

- **Data:** DeepMatcher benchmarks (official splits, comparable with published work) plus MusicBrainz records. Synthetic pairs are generated only from training records, using a corruption taxonomy drawn from real catalogue-QA failure modes. Test pairs that overlap training are removed and counted.
- **Training:** LoRA SFT for format and basics, then GRPO with five rule-based rewards (see README). No learned reward model, so there's nothing to overfit except the rules, and those are inspected.
- **Evaluation:** F1 with bootstrap 95% CIs, per-dataset and per-error-type slices, expected calibration error, malformed-output rate, attack success rate, and cost. The frontier comparison runs on a fixed 300-pair sample through free tiers, using the same prompt and parser.
- **Ablations:** GRPO without the calibration reward; GRPO without adversarial pairs; 1.5B vs 3B.

## Threats to validity

- Benchmark contamination in base models' pretraining. Mitigation: report the synthetic and MusicBrainz slices separately, since they can't have been memorised in this form.
- Small frontier sample (300 pairs). Mitigation: report CIs, and don't claim superiority inside overlapping intervals.
- Price drift. Mitigation: record the date prices were taken, and give token counts so readers can recompute.

## References

- Mudgal et al. (2018). *Deep Learning for Entity Matching: A Design Space Exploration.* SIGMOD. (DeepMatcher benchmarks)
- Li et al. (2020). *Deep Entity Matching with Pre-Trained Language Models* (Ditto). VLDB.
- Narayan et al. (2022). *Can Foundation Models Wrangle Your Data?* VLDB.
- Peeters, Steiner & Bizer. *Entity Matching using Large Language Models.* (EDBT 2025)
- Primpeli, Peeters & Bizer (2019). *The WDC Training Dataset and Gold Standard for Large-Scale Product Matching.*
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.*
- Shao et al. (2024). *DeepSeekMath* (introduces GRPO).
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.*
- Greshake et al. (2023). *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.*
- Guo et al. (2017). *On Calibration of Modern Neural Networks.*

*Verify each citation's venue and year against the paper before publishing.*
