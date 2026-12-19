# Does Jev-guided sampling help a local skill judge?

A common dispatch error is to approve an agent that can read a reservation but cannot change it. We tested whether operation categories assigned by Jev 1.16 could help a small local model distinguish these cases. The trained network takes only a task and skill descriptions. It has no dependency on Jev at inference.

## What improved?

[Validation winner](lora-tagged/) · [Adaptive weights](lora-robust/) · [Uniform control](lora-uniform/) · [Complete results](scores.csv) · [Paper](../paper/main.pdf)

| Accuracy / Yes F1 (%) | V3 | Uniform | Tagged | Robust |
|---|---:|---:|---:|---:|
| Earlier sectors | 90.10 / 90.16 | 89.06 / 89.45 | 91.15 / 91.37 | 90.10 / 90.45 |
| Earlier actions | 72.92 / 76.36 | 79.17 / 81.48 | 79.17 / 81.48 | 79.17 / 81.48 |
| NearAction | 85.00 / 84.81 | 87.29 / 87.97 | 87.29 / 87.82 | 88.75 / 88.98 |
| Original CrossAction | 94.75 / 94.78 | 93.70 / 93.75 | 93.49 / 93.53 | 93.91 / 93.92 |

Tagged won on validation. On earlier actions it recovered four of twelve decisions that Jev 1.16 got right and v3 missed, losing one previous success. Uniform recovered the same number. On earlier sectors, Tagged improved by 2.08 points over Uniform (task bootstrap interval +0.52 to +4.17). Robust performed best on NearAction, with 32 false positives and 22 false negatives versus 33 and 39 for v3. Its 1.46-point lead over Uniform has an interval from −0.63 to +3.54. Treat these comparisons as exploratory. Multiple outcomes and one seed limit attribution.

The earlier action and sector results remain below the [archived Jev results](../../decision/generalist/results/metrics.csv). Tagged also drops from 84.98% to 82.67% on BFCL. Neither continuation solves AgentSearchBench. Keep v3 as the general default until you have evaluated the adapters on your own workloads.

In a fresh RTX 3090 timing run with 32 warm-up decisions and 240 measured decisions, the median / p95 latencies in milliseconds were [3.46 / 3.89 for v3](agentdecision-time.csv), [3.49 / 3.58 for Tagged](lora-tagged-time.csv) and [3.46 / 3.57 for Robust](lora-robust-time.csv). This includes tokenization and excludes networking.

## How Jev influences the weights

For each of the 500 hard training blocks, Jev saw two alphabetically ordered skill descriptions. It received no task, reference panel, binary sufficiency label or local prediction. [Three questions](tag.py) identify overlapping attributes. We threshold each answer at 0.5 and freeze [the resulting tags](training-tags.jsonl) by input hash.

| Attribute | Tagged blocks | Example distinction |
|---|---:|---|
| Read versus change | 340 | Check eligibility versus perform the change |
| Scope | 295 | Different target, direction, duration or permissions |
| Opposing effects | 37 | Reserve versus release |

The three continuations use the same v3 adapter initialization, seed 312, AdamW learning rate 0.00006, four epochs and 68 optimizer updates per epoch. All see each hard training block once per epoch. The difference is how they draw **500 additional blocks with replacement**.

* Uniform samples every hard block with probability 1/500.
* Tagged draws half its probability mass uniformly, then spreads the other half equally over the three categories, uniformly within each. A multi-tagged block can be drawn through any applicable category.
* Robust starts with the tagged distribution. After each epoch it multiplies category weights by exp(6 × mean training cross-entropy for that category) and renormalizes. Only original task labels determine this risk. Opposing operations received 73.49% of category-specific mass in the final epoch.

Each epoch also replays 250 original CrossAction blocks, 300 SGD pairs and 600 shortened AgentSelect pairs. All methods optimize the same [binary, Brier and interaction losses](fit.py). Jev changes the training distribution. Its answers are never sufficiency targets. The local model learns from the frozen positive and negative panels. No new Jev test calls are required to reproduce these training runs.

## Evaluation

NearAction is an additional synthetic diagnostic, separate from the seven-source benchmark. We retained 100 blocks in ten development sectors and 120 blocks in twelve test sectors from the earlier hard-contrast generation run. The [holdout](holdout.json) follows the same ordered sector partition as CrossAction. There are four decisions per block. All 440 task strings are distinct after normalization. These blocks share a generator with the training data and can contain ambiguous operations. Some examples were previously inspected. They have no independent human certification.

For each epoch, thresholds from −1.5 to 1.5 in steps of 0.1 compete on mean accuracy across NearAction development, CrossAction development, shortened AgentSelect validation and the first 400 auxiliary SGD validation pairs. [Model selection](selection.json) uses that same mean. The old action and sector tests motivated the study and are exploratory. [Paired intervals](gains.csv) use 5,000 bootstrap replicates with sectors held together on both synthetic tracks. The legacy tests cluster by task. Training variance is unmeasured. The [gap analysis](gap.csv) uses previously archived Jev decisions only after model selection.

## Run locally

From the repository root, follow the [base download and uv setup](../README.md#run-the-judge). Each new adapter already includes the starting adapter parameters. Merge it directly into ModernBERT v2.

```bash
py=decision/generalist/.venv/bin/python
OMP_NUM_THREADS=2 "$py" -m agentdecision.curriculum.export --mode lora-tagged
SKILL_MODEL=dist/generalist/lora-tagged "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

Use the same POST /decide boolean API. These experimental models leave the original release untouched. No request is forwarded to an external service.

## Reproduce

The [scores](scores.csv) and intervals can be rebuilt from the tracked logits alone. The integrity tests and training require the earlier [data preparation and token caches](../README.md#retrain-on-cuda). Training replaces the local copies of these experiments. Reuse the frozen tags. The optional annotation client requires an OpenCode Go key only for regeneration.

```bash
uv run --locked python -m agentdecision.curriculum.report
uv run --locked python -m agentdecision.curriculum.gap
uv run --locked python -m unittest agentdecision.curriculum.test_sampling
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py=decision/generalist/.venv/bin/python
for method in lora-uniform lora-tagged lora-robust; do
  "$py" -m agentdecision.curriculum.fit "$method"
  "$py" -m agentdecision.training.score "$method"
done
uv run --locked python -m agentdecision.curriculum.report --pack
"$py" -m agentdecision.curriculum.evaluate
uv run --locked python -m agentdecision.curriculum.report
uv run --locked python -m agentdecision.curriculum.gap
```
