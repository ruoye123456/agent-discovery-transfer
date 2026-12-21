# Single-pass decision experiments

[Seven-track results and speed](results/full.md) · [Action diagnostics](results/diagnostics.md) · [New checkpoints and protocol](BENCHMARK.md)

This directory is an experimental alternative to the [released ensemble](../frontier/). Each call gets one task and one skill list. It produces a Boolean without generation, retrieval, access to another team, or a teacher at inference time.

For the full benchmark, the development-selected [scaled checkpoint](artifacts/scaled.json) scores 74.52% accuracy and 74.13% positive F1. The [expanded checkpoint](artifacts/expanded.json) has the higher five-action mean at 89.91% / 89.36%. Use `scaled` or `expanded` in the CLI below. Both use the same Kev base. The following sections document the original action-only experiments.

## First-stage checkpoint

The highest action-only development score among the first-stage 0.8B runs was 0.885 for [kev-reference](artifacts/kev-reference.json). This is a supervised rank-8 [update](artifacts/kev-reference.safetensors) with 565,248 trained parameters on top of the merged Kev backbone. Its threshold is −0.6. The domain training run uses binary cross-entropy with the reference labels. The original 0.8B Kev pointer head remains frozen.

| Single-backbone configuration | Five-test accuracy | Positive F1 | Dock median / p95 (ms) |
|---|---:|---:|---:|
| Kev before domain adaptation | 52.90 | 67.58 | — |
| Kev with reference labels | 88.16 | 87.94 | 11.76 / 12.10 |
| Kev with transfer and robust loss | 87.99 | 88.11 | 11.79 / 11.99 |
| Same with noncausal full attention | 88.43 | 87.80 | 11.82 / 11.94 |
| Causal with additional midpoint loss | 88.09 | 87.93 | 11.80 / 12.05 |

The transfer and robust loss bundle changes accuracy by −0.17 points (paired 95% interval −0.81 to +0.48) and F1 by +0.17 (−0.55 to +0.94) relative to supervised training. The selected checkpoint still trails Jev 1.16 (92.03 / 92.35) and Trio (92.16 / 92.15). One of the 240 selected-model predictions changed between offline and batch-one Dock evaluation. Timings use a warmed, shared RTX 3090 with CUDA graphs and 128-token padding. The selected model ranks 689/718 pairs correctly, yet accepts both teams 71 times and rejects both 71 times. Only seven pairs are fully reversed.

From the repository root with the existing uv environment and a BF16 CUDA GPU, fetch the pinned public weights once. Each JSON line produces one Boolean. Inputs over 512 tokens raise an error. The program reads the bundled update first, then falls back to the experiment cache for other variants.

```bash
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.single.fetch kev
echo '{"task":"Send the approved invoice.","skills":["Email a finalized invoice."]}' | "$py" -m agentdecision.single.decide kev-reference
```

## Evaluation

The [secondary evaluation](results/kev-reference-secondary.csv) uses the frozen supervised checkpoint. Its Go pooled accuracy / F1 is 69.37 / 66.57, below the released curated encoder's 82.83 / 82.90. The pool reuses Earlier sectors and Close actions and adds 1,216 AgentSelect decisions. The six public subsets average 63.66 / 60.28 across 700 decisions, including 12 AgentSelect request IDs also in Go. AgentSearchBench accuracy is 48.44%. Keep these results separate from the five action diagnostics. This experimental model is not a replacement for the released defaults.

See [per-test scores](results/action.csv) and [paired uncertainty vs Jev and Trio](results/differences.csv). The target is to beat both reference systems on both macro accuracy and macro positive F1. The five action diagnostics receive equal weight regardless of size.

| Test | Decisions | Scope |
|---|---:|---|
| NearAction | 480 | Similar operations |
| CrossAction | 476 | Reuses the complete synthetic track of AgentDecision |
| Earlier sectors | 192 | Also in the Go comparison |
| Close actions | 48 | Also in the Go comparison, just 24 requests |
| Dock (blind in logs) | 240 | Development-visible diagnostic |

These results do not cover the Go pool, the full benchmark or observed execution. All diagnostics use English text. The test sets were inspected in earlier work. Intervals resample paired sector groups or requests 5,000 times with the [published grouping rules](../frontier/evaluation/report.py), sharing sector draws across NearAction and CrossAction. They do not account for training randomness or repeated research use. The same 400 dev requests (800 decisions) select a single threshold by the mean of decision accuracy and the fraction of requests with both teams correctly classified. Raw external baselines use their default argmax. One training seed (291).

## Implementations and research sources

* [Kev](https://github.com/jaredpalmer/kev) uses a pointer head. The single-question implementation scores the decision query against the difference of the two option keys. The common key bias cancels. This is a local BF16 implementation of the published no/yes format with the adapter merged and saved temperature applied. It is not the official inference server.
* [Chinese Decision](https://huggingface.co/quincyqiang/chinese-decision-0.8b) uses the difference of the B and A vocabulary rows with the published Chinese chat wrapper and temperature. The question and evidence remain in English. The upstream [training code](https://github.com/yanqiangmiffy/chinese-decision/blob/main/scripts/train.py) supports multiple losses. This does not establish that the released 0.8B weights used RLCD.
* [The noncausal 27B experiment](https://huggingface.co/jsaurabh/qwen-decision-27b-noncausal-lora/blob/main/autojev_lora_train.py) lifts causality only for full attention. Our 0.8B comparison preserves the recurrent layers, rejects oversized requests and masks right padding in bidirectional attention. The separate Qwen3 0.6B pilot only changes the last four layers.
* [MLX Community](https://huggingface.co/mlx-community/Qwen3.5-0.8B-decision) trains LoRA and a joint schema head with distributional targets. We inspected the [OptiQ 0.9 source](https://pypi.org/project/mlx-optiq/0.9.0/) for multi-question scoring. For the later CUDA port and broader benchmark see the [comparison protocol](BENCHMARK.md).

## Training

[Teacher construction](teachers.py) uses 1,000 hard requests, 1,000 augmented replays, 998 base requests and 2,492 curated requests. These are 2,745 crossed blocks with two requests and two teams per block. We reuse the [training exclusions](../frontier/data.py). Both teachers have seen related training examples. Their scores are in-sample guidance, not new ground truth.

The transfer condition uses the existing Duo logistic weights on the curated ModernBERT and adapted Qwen3 reranker scores. It mixes 80% reference target and 20% teacher probability. Jev supplies only [training taxonomy tags](../curriculum/training-tags.jsonl) for scope, state and conflict. Rare categories and large teacher errors get more weight. No paid calls, archived test answers or Trio test logits enter optimization. The 0.6B pilot starts from the existing small-clean adapter, so one teacher is its initial model.

For robust training, two independent Gaussian perturbations of the option logits give a log-odds perturbation with variance twice the individual variance. We approximate the expected log and spherical scores by seven-point Gauss–Hermite quadrature with per-option standard deviation 0.35. This avoids sampled policy gradients. We average that loss with ordinary soft-label cross-entropy and add 0.25 times a matched ranking loss, softplus(1 + negative score − positive score). The additive spherical reward permits negative training losses. Only one team is scored at deployment.

The compact configuration changes the prompt to short English, uses yes/no directions on the Chinese Decision backbone, increases trainable depth from five to nine layers, trains on all blocks and changes the objective and learning rate. Gains between these configurations cannot be attributed to one change. Within each matched causal/bidirectional pair only the attention mask changes.

## Reproduce from the repository root

Use the existing uv environment in decision/generalist and the [prepared benchmark and teacher bases](../frontier/#retrain-and-validate). Select an available BF16 GPU. The first-stage experiments cap PyTorch at 23% of the selected GPU's memory. The Qwen3.5 implementation uses Transformers' PyTorch fallback for recurrent operations in this environment.

```bash
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.single.fetch chinese
"$py" -m agentdecision.single.fetch kev
"$py" -m agentdecision.single.teachers
run() { "$py" -m agentdecision.single.experiment "$@"; }
run chinese-base --mode base
run kev-base --arch kev --mode base
run rerank-reference --arch small --blocks 1000
run rerank-causal --arch small --blocks 1000 --transfer
run rerank-bi --arch small --blocks 1000 --transfer --bi
run zh-causal --blocks 1000 --lr 0.00025 --transfer
run zh-bi --blocks 1000 --lr 0.00025 --transfer --bi
run compact --arch compact --transfer --robust --depth 9 --lr 0.00035 --blocks 2745
run compact-bi --arch compact --transfer --robust --depth 9 --lr 0.00035 --blocks 2745 --bi
run kev-fit --arch kev --blocks 2745 --depth 9 --lr 0.00035 --transfer --robust
run kev-bi --arch kev --bi --blocks 2745 --depth 9 --lr 0.00035 --transfer --robust
run kev-center --arch kev --blocks 2745 --depth 9 --lr 0.00035 --transfer --robust --center
run kev-reference --arch kev --blocks 2745 --depth 9 --lr 0.00035
```

Run each trained configuration with `--mode eval` and optionally `--mode bench` after evaluation. All checkpoints and per-decision outputs are local under `cache/single/`. The report reads frozen predictions. A warm timing pass precedes the 240 synchronous batch-one calls on Dock, including tokenization, CPU/GPU transfers and the Boolean readout, excluding HTTP. GPU sharing, recurrent kernel availability and width buckets affect these measurements. Count changed decisions between the serving graph and offline batches separately.

```bash
for model in rerank-reference rerank-causal rerank-bi zh-causal zh-bi compact compact-bi kev-fit kev-bi kev-center kev-reference; do
  run "$model" --mode eval
done
for model in rerank-bi zh-bi compact compact-bi kev-fit kev-bi kev-center kev-reference; do
  run "$model" --mode bench
done
"$py" -m agentdecision.single.report rerank-reference rerank-causal rerank-bi chinese-base zh-causal zh-bi compact compact-bi kev-base kev-fit kev-bi kev-center kev-reference
"$py" -m agentdecision.single.transfer kev-reference
"$py" -m unittest agentdecision.single.test_protocol
```

[Development scores](results/development.csv) record the training logs. [Timing](results/timing.csv) includes the initial fixed-width 192 compact trial when its archived latency file exists. The current implementation also supports a 128-token bucket for compact and Kev. Widths are padded without truncation.

## Why ranking can hide errors

For a negative score n and positive score p, define the midpoint m = (p + n)/2 and half-gap g = (p − n)/2. Correct ranking requires g > 0. With acceptance at threshold t, both decisions are correct exactly when −g ≤ m − t < g. A model can therefore rank correctly and reject both teams or accept both. The [pair counts](results/pairs.csv) separate these failures.

In the causal Kev adaptation, the positive scores higher on 691 of 718 requests. Both decisions are correct on 564. The 154 failed requests consist of 90 double acceptances, 56 double rejections and eight reversals. These counts pool requests and do not use the five-test macro weighting. The center ablation adds 0.15 times the smooth L1 loss of the training midpoint relative to zero. All thresholds still come from development data. No request pair is needed at inference.

The center ablation was motivated by errors on these diagnostics and is exploratory. It needs independent evidence before claiming an improvement on new distributions.
