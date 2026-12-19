# AgentDecision

[English paper](paper/main.pdf) · [Results by source](results/metrics.csv) · [Model update](model/update.safetensors) · [Pair manifest](results/index.csv) · [Evidence audit](paper/PAPER_CLAIM_AUDIT.md)

[Follow-up study and adapters](curriculum/) · [Operation-category sampling results](curriculum/scores.csv) · The main study below describes the original v3 release.

**One task, one set of capabilities, one boolean.** The model screens proposed teams without retrieving previous jobs. It can test a single candidate even when there is no shortlist to rank.

Two teams at a festival both know how to find the schedule. Only one can print it. The other can post it to a group chat. Our model gave the following decisions on a held-out block.

| Request | Lookup + print | Lookup + post |
|---|---|---|
| Print Saturday's lineup | Yes | No |
| Share Saturday's lineup with fans | No | Yes |

Both rows contain the same teams. Both columns contain the same requests. A rule that considers only the team or only the request gets two out of four correct. The selected model passed **97 of 119** such blocks, up from **68** for ModernBERT v2. A failure in Table 3 of the paper shows why ranking alone can mislead. The model prefers the correct operation for reserving and releasing kennels but approves all four combinations.

## Run the judge

Run commands from the repository root with uv. The 1.6 MB adapter is in this repository. The [ModernBERT v2 base](https://github.com/ruoye123456/agent-discovery-transfer/releases/tag/skill-judge-v2.0.0) is a separate download. Skip the first command if it is already extracted. The exporter verifies the base, tokenizer and adapter hashes before merging them.

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
OMP_NUM_THREADS=2 "$py" -m agentdecision.training.export
SKILL_MODEL=dist/generalist/agentdecision "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  -d '{"task":"Find the lineup schedule for Saturday and print a copy for me.","skills":["Look up a festival day schedule by date.","Print a document from the schedule."]}'
```

The response is the JSON boolean `true`. Replace the printer with `Post the schedule to a group chat.` and it returns `false`. The merged folder is self-contained for the [offline service](../decision/generalist/service.py). CPU uses FP32, CUDA uses FP16. Set `CUDA_GRAPH=0` to disable graph capture. The service accepts 1–2,400 characters for the request, at most 32 skills of 1–1,200 characters and returns false for no skills. The encoder truncates at 224 tokens. Check for loss of critical constraints before deploying on long specifications.

**Operating limits.** On a warmed RTX 3090, 240 sequential calls to the merged judge measured 3.39 ms median and 3.44 ms p95 including tokenization. These [timings](results/time-agentdecision.csv) exclude HTTP. Test inputs are mostly English. Accuracy on other languages, production traffic and unrestricted teams is unknown. The threshold was tuned for balanced pairs. Keep authorization and execution checks separate.

## Data sources

The frozen evaluation contains 10,881 matched pairs. These are derived slices with a new evaluation protocol. Scores are not directly comparable to upstream leaderboards.

| Source | Pairs | Construction |
|---|---:|---|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 3,546 | Panel-disjoint Part II test. Match complete reference panels against same-size substitutions. |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 2,411 | Single-agent query validation. Sample one explicitly positive and one explicitly negative ranked description by hash. Exclude partial team relevance. |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 66 | Resolve numbered tools uniquely. Substitute one tool, preferring another from the same server. |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 1,235 | Single-user multiple and parallel-multiple requests, including live variants. Substitute an offered distractor for a called function. |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 345 | Seven test collections. Replace a relevant tool with a different tool from that collection. |
| [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 3,040 | Explicit first-turn intent versus a different intent from the same service. |
| [CrossAction](data/contrasts.json) | 238 | Two requests per block from twelve held-out synthetic sectors. The labels reverse across requests. |

Only AgentSearchBench provides execution-derived judgments here. For the coverage tracks, other solutions can exist. We exclude indistinguishable or unequal-size panels and repeated normalized requests. Exact normalized request and panel overlap tests cover the materialized examples listed in [the integrity checks](test_benchmark.py). Similar text, individual capabilities and pretraining exposure can recur. Generated blocks have structural checks and sampled inspection, with no exhaustive human adjudication. See [builder](data/build.py) and [checksums](data/inputs.sha256). Upstream terms apply to each source. Raw external datasets stay in the local cache.

```bash
uv sync --locked
bash agentselect/scripts/fetch.sh
uv run --locked python -m decision.data
uv run --locked python -m decision.generalist.data
uv run --locked python -m agentdecision.data.fetch
uv run --locked python -m agentdecision.data.build
uv run --locked python -m agentdecision.data.prepare
uv run --locked python -m unittest agentdecision.test_benchmark
```

The build checks every reconstructed hash against [index.csv](results/index.csv). Missing IDs and upstream changes should be investigated before comparing results. The [GLM-5.3-Flash prompts](data/generate.py) are provided for provenance. Reproduction uses the committed blocks and requires no API key.

## Evaluate another model

```bash
uv run --locked python -m agentdecision.benchmark > cache/ad/blind.jsonl
# Predict each row and save one {"key":"...","yes":true} or {"key":"...","yes":false} per line.
uv run --locked python -m agentdecision.benchmark cache/ad/answers.jsonl
```

Send only `task` and `skills` to the judge. Copy the key into the result without passing it to the model. The scorer enforces one boolean per key. It reports accuracy, positive-class F1 and the fraction of requests for which both decisions are correct. The public reconstruction includes labels. This is a repeatable benchmark, not a private leaderboard.

## Training

The [prior judge](../decision/generalist/REPRODUCE.md) is the starting point. The first curriculum uses 499 crossed blocks from 50 training sectors plus AgentSelect and synthetic replay. Mixed runs add 500 [hard blocks](data/near.json) and 1,440 real SGD pairs. We reserve 10 synthetic sectors for validation and 12 for testing. Auxiliary SGD training, validation and evaluation use distinct service IDs and disjoint complete skill descriptions. We do not assume the industries are unseen in pretraining.

| Method | CrossAction accuracy | SGD accuracy | Earlier 48 action decisions |
|---|---:|---:|---:|
| V2 | 84.45% | 75.95% | 68.75% |
| Top three blocks, first curriculum, BCE | 92.44% | 73.8% | 62.50% |
| Top three blocks, mixed, combined loss | 93.28% | 85.4% | 66.67% |
| LoRA, mixed, BCE | 94.12% | 85.5% | 70.83% |
| **LoRA, mixed, combined loss** | **94.75%** | **86.32%** | **72.92%** |

The combined loss adds a Brier term and a margin on the diagonal versus off-diagonal scores. Additive team and task preferences cancel in the margin. Both labels are available, so we train directly with supervised gradients. [Jev's overview](https://typesafe.ai/blog/introducing-system-one-models-and-jev) motivated the calibration check. No Jev outputs were used for fitting or model selection. We did not reproduce its proprietary RLCD method. On earlier cross-sector examples our adapter reached 90.10% versus 96.35% for Jev 1.14. On close actions it reached 72.92% versus 97.92% for Jev 1.16. These [historical Go results](../decision/generalist/results/metrics.csv) cover different samples from the new benchmark.

Across the 12 held-out sectors the paired 95% interval for the gain over V2 is +6.30 to +14.92 percentage points. Against matched LoRA BCE it is −0.42 to +1.68 points. The added loss has no established advantage here. [Five-fold calibration](results/folds.csv) holds out two validation sectors at a time. Threshold-centered Brier changes from 0.06149 to 0.06210. This re-fits only temperature with a fixed encoder and threshold. Use nested, grouped splits for end-to-end model selection in a future study. Splitting individual rows would leak the paired examples.

### Recompute without training

```bash
uv run --locked python -m agentdecision.training.calibrate --replay
uv run --locked python -m agentdecision.report
uv run --locked python -m agentdecision.analysis
uv run --locked python -m agentdecision.tables
(cd agentdecision/paper && tectonic main.tex)
```

[Validation logits](results/validation.npz) retain the selected epoch per run. [Test logits](results/logits.npz) have shape (11001, 8, 2), in manifest order followed by 96 and 24 historical pairs. Models follow [report.py](report.py), with negative before positive. [Intervals](results/intervals.csv) resample sectors, SGD services, ToolRet collections or requests 5,000 times. [Epoch logs](results/epochs.json) record trainable parameters followed by epoch, threshold, validation subset accuracies and their mean. All trials use one seed.

### Retrain on CUDA

First reconstruct the data and obtain the base as above. Also download the MiniLM comparison model. The following commands replace local results and the adapter. Use a separate checkout to retain the published artifacts.

```bash
bash decision/generalist/download.sh joint
mkdir -p cache/modern
cp dist/generalist/modern-final/tokenizer.json cache/modern/
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py=decision/generalist/.venv/bin/python
"$py" -m decision.generalist.inputs modern
for mode in bce square mixed-bce mixed-square lora-bce lora-square; do
  "$py" -m agentdecision.training.train "$mode"
done
uv run --locked python -m agentdecision.training.calibrate
"$py" -m agentdecision.training.export
"$py" -m agentdecision.training.score mini v2 bce square mixed-bce mixed-square lora-bce lora-square
"$py" -m agentdecision.training.score timing
uv run --locked python -m agentdecision.report --collect
```

Rebuild the plot and paper as above. Thresholds can shift across CUDA and library versions. The [model metadata](model/config.json) pins the released inputs. The update is derived from [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) under [Apache 2.0](model/LICENSE).
