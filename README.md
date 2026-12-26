<a name="agentdecision--can-this-team-finish-the-job"></a>

# AgentDecision · Can this team complete the task?

**English** · [简体中文](README.zh-CN.md)

[Interactive report](https://ruoye123456.github.io/agent-discovery-transfer/) · [Paper](paper/main.pdf) · [Quick start](#run-the-judge) · [Models](#which-model-should-i-use) · [Benchmark](#what-is-in-agentdecision) · [Go results](#head-to-head-with-opencode-go) · [Adapters](agentdecision/frontier/artifacts/)

**AgentDecision** tests whether a team has the skills to complete every step of a task. Our local models take a request and a skill list and return `true` or `false`.

## Why ranking is not enough

A rail dispatcher needs to keep a hazardous shipment off the coastal line. Only one team is available. It can find the shipment and display its route. Should it get the job?

**No.** The team can display the route but cannot block it. A second team can block the route but cannot display it.

| Request for the same shipment | Find + display route | Find + restrict line |
|---|:---:|:---:|
| Show the planned route | **Yes** | No |
| Block the shipment from the coastal line | No | **Yes** |

These are [synthetic reference labels](agentdecision/data/contrasts.json#L4783-L4789) for a shortened task. [Run the example](#run-the-judge).

Even a perfect ranking can leave the job unassigned. After both teams gained an optional skill, our ensemble Trio [ranked all 238 CrossAction pairs correctly](#the-same-extra-skill-can-change-both-decisions) but rejected both teams on 31 requests.

## Which model should I use?

**For a fast API, start with [ModernBERT (curated)](#run-the-judge).** Among the models below, it had the lowest local GPU latency on Dock (**3.58 ms median**) and led the OpenCode Go comparison (**82.83% accuracy, 82.90% F1**).

* **Best overall on the benchmark.** [ModernBERT v3](agentdecision/#run-the-judge) led all 18 configurations on 21,762 decisions across seven tracks (76.35% accuracy, 75.71% F1).
* **Similar actions on a single 0.8B model.** [Expanded](#single-model) and Scaled both got 46/48 close actions right, versus 38/48 for the curated encoder. Expanded led Scaled on mean accuracy across five action tests (89.91% vs. 89.05%).

[Compare error costs and latency budgets](https://ruoye123456.github.io/agent-discovery-transfer/#deploy) · [Results by dataset](agentdecision/single/results/full.md) · [Five action tests](agentdecision/single/results/diagnostics.md) · [Methods and uncertainty](paper/main.pdf#page=12)

### Speed and quality at a glance

**Dock** tests similar actions on 120 synthetic requests we inspected during development. **Go** is a separate comparison in which 83.5% of decisions come from AgentSelect. Scores show accuracy / positive F1 (%).

| Model | Local Dock<br>median / p95 (ms) | Remote<br>median / p95 (ms) | Dock · 240<br>Acc / F1 (%) | Go · 1,456<br>Acc / F1 (%) |
|---|---:|---:|---:|---:|
| [ModernBERT (curated)](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 | — | 77.50 / 79.39 | **82.83 / 82.90** |
| [Expanded 0.8B](#single-model) | 11.16 / 11.38 | — | 82.50 / 81.74 | 75.82 / 77.44 |
| [Scaled 0.8B](#single-model) | 11.47 / 11.58 | — | 81.25 / 80.18 | 77.95 / 78.67 |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 | — | 82.92 / 83.53 | 80.15 / 78.95 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio)¹ | 106.93 / 123.71 | — | 85.83 / 85.95 | 78.71 / 77.92 |
| LiquidAI d1-2B | 14.60 / 14.88 | — | 82.08 / 78.82 | 72.05 / 66.06 |
| Jev 1.16 (Dock · 240, remote) | — | 1,275.81 / —² | 93.75 / 93.45³ | — |
| Jev 1.16 (Go · 1,456) | — | 384.92 / 532.60 | — | 76.72 / 76.11 |
| Jev 1.14 (Go · 1,456) | — | 388.53 / 544.78 | — | 74.86 / 71.67 |
| GPT-6 Luna Decision (Go · 1,456) | — | 472.54 / 621.72 | — | 72.25 / 69.30 |
| Gemini Decision 2 (Go · 1,456) | — | 562.11 / 1,179.79 | — | 76.51 / 73.61 |
| Gemini Decision 1 (Go · 1,456) | — | 613.53 / 1,178.30 | — | 77.40 / 75.90 |

On Dock, the curated encoder made 38 false approvals, **Duo** made 25 and **Trio** made 18. Each rejected 16 capable teams. Expanded made only 16 false approvals but rejected 26 capable teams.

We scored batches offline and timed individual calls. Local latency includes tokenization and transfers on a warmed RTX 3090 with CUDA graphs, excluding HTTP. Remote latency includes network and queueing. These times cannot establish a hardware speedup. [Seven-track timings, including v3 and 27B](agentdecision/single/results/full.md)

<details>
<summary>How we measured latency and counted errors</summary>

Dock errors use offline scores. FP counts incomplete teams approved and FN counts capable teams rejected. Δ is the accuracy gain over the curated encoder in percentage points. A dash marks an unavailable or inapplicable value.

| Model | FP | FN | Δ (pp) |
|---|---:|---:|---:|
| ModernBERT (curated) | 38 | 16 | Base |
| Expanded 0.8B | 16 | 26 | +5.00 |
| Scaled 0.8B | 16 | 29 | +3.75 |
| Duo | 25 | 16 | +5.42 |
| Trio | 18 | 16 | +8.33 |
| LiquidAI d1-2B | 3 | 40 | — |
| Jev 1.16 (Dock · 240, remote) | 2 | 13 | — |

**Dock.** We timed the same 240 decisions locally and remotely (`blind` in [scores.csv](agentdecision/frontier/results/scores.csv)). ¹Trio shared its GPU. ²Jev 1.16 has no reported Dock p95. ³[Table 2](paper/main.pdf#page=4) gives offline scores.

Compared with offline batches, single calls changed no decisions for the curated encoder or Trio, two each for Duo and Scaled, and one each for Expanded and d1. Native d1 took 38.37 / 49.26 ms (median / p95).

[Appendix C](paper/main.pdf#page=11) · [Expanded and Scaled](agentdecision/single/results/timing.csv) · [d1](agentdecision/single/results/d1-timing.csv) · [All Dock scores](agentdecision/single/results/diagnostics.md)

**Go.** We timed successful attempts only, excluding failed calls and retry waits. We computed p95 by linear interpolation over the combined logs. On the shared split we skipped the first 128 calibration calls in each Gemini log.

[Go logs](decision/generalist/results/) · [Gemini logs](decision/results/) · [Comparison protocol](agentdecision/frontier/evaluation/go_comparison.py#L33-L37)

</details>

<a name="run-the-judge"></a>

## Run the judge

<a name="which-local-model-should-i-use"></a>

Start the curated encoder on CPU or CUDA from the repository root. Skip the download if the v2 base is already extracted.

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.frontier.export
SKILL_MODEL=dist/generalist/modern-clean "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

In another terminal, send the task and the team’s skills.

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}
JSON
```

The [reference answer](agentdecision/data/squares.py#L5-L10) is `true`. Replace the first skill with `Display a load's planned route.` and the reference answer becomes `false`. Change the request to `Find the hazardous cargo load moving this week and show its route plan.` and the answers reverse.

<a name="single-model"></a>

### Run one 0.8B judge

Use a BF16 CUDA GPU. Fetch the Kev base once. Pass `scaled` instead of `expanded` for the development-selected checkpoint. Each JSON line returns one Boolean. The limit is 512 tokens including the prompt.

```bash
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.single.fetch kev
echo '{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}' | "$py" -m agentdecision.single.decide expanded
```

On this CrossAction example Expanded returned `true`, while Scaled incorrectly returned `false`. [Model code and checkpoints](agentdecision/single/)

[Duo and Trio](agentdecision/frontier/#serve-duo-or-trio) also require BF16 CUDA and additional Qwen weights.

---

<a name="what-we-built"></a>

<a name="what-is-in-agentdecision"></a>

## What is in AgentDecision?

Each of **10,881 requests** comes with two skill lists that differ by one entry. One meets the source’s criterion and the other fails it. We judge the lists separately for **21,762 decisions**. A deterministic rule using only the task or list size scores exactly 50%. Only AgentSearchBench uses observed runs. A positive label on the other tracks does not guarantee execution.

**What does ranking miss?** Of the 4,001 requests with multiple entries per list, the original ModernBERT v3 ranked the positive team higher 3,716 times but judged both teams correctly only 2,668 times. That leaves **1,048 correct rankings** where the judge accepted both teams or rejected both. Even with the test labels, the best single threshold raises the number of fully correct pairs from 2,668 to just 2,684. [Counts by source](agentdecision/results/by_skill_count.csv) · [Reproduce the gap](paper/README.md#reproduce-the-ranking-gap-in-appendix-a) · [Try different thresholds](https://ruoye123456.github.io/agent-discovery-transfer/#diagnosis) · [Ceilings by dataset](agentdecision/results/threshold.csv)

| Source | Decisions | What counts as a positive | Original v3 Acc. / F1 (%) |
|---|---:|---|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | Preserves reference capabilities | 83.53 / 83.88 |
| [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | Matches requested service intent | 86.32 / 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | Positive observed execution judgment | 47.86 / 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | Covers called functions | 84.98 / 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | Contains listed relevant tools | 72.75 / 73.30 |
| [CrossAction (ours)](agentdecision/data/contrasts.json) | 476 | Exact operation in a held-out synthetic sector | 94.75 / 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | Includes annotated MCP tools | 55.30 / 47.79 |

Table 1 reports the original v3 run (threshold `-0.2`, positive label `true`). The full comparison reruns v3 in BF16. Precision and batch size can affect individual decisions. The website keeps all 18 configurations. Appendix D reports 17, excluding the MLX port because native parity was unverified.

[Construction](agentdecision/#data-sources) · [Manifest](agentdecision/results/index.csv) · [Full metrics](agentdecision/results/metrics.csv)

## Key experiments

<a name="head-to-head-with-opencode-go"></a>

### OpenCode Go comparison (1,456 decisions)

On the same 728 requests, the curated encoder made **79 fewer errors** than Gemini Decision 1. It made 98 fewer on AgentSelect but 19 more across the two action tests.

We compared frozen local predictions with archived replies from all five decision models in the [OpenCode Go catalog](https://opencode.ai/zen/go/v1/models). Each cell shows accuracy / positive F1 (%).

| Model | All · 1,456 | AgentSelect · 1,216 | Earlier sectors · 192 | Close actions · 48 |
|---|---:|---:|---:|---:|
| **ModernBERT (curated)** | **82.83 / 82.90** | **81.74 / 81.74** | 90.62 / 90.62 | 79.17 / 81.48 |
| Duo (ours) | 80.15 / 78.95 | 77.88 / 76.17 | 94.27 / 94.24 | 81.25 / 83.02 |
| Trio (ours) | 78.71 / 77.92 | 75.74 / 74.72 | 94.79 / 94.74 | 89.58 / 89.36 |
| [Scaled 0.8B](agentdecision/single/results/scaled-secondary.csv) | 77.95 / 78.67 | 75.99 / 77.40 | 85.94 / 83.83 | 95.83 / 95.65 |
| [Expanded 0.8B](agentdecision/single/results/expanded-secondary.csv) | 75.82 / 77.44 | 73.19 / 75.74 | 87.50 / 85.88 | 95.83 / 95.65 |
| [LiquidAI d1-2B](agentdecision/single/results/d1-scores.csv) | 72.05 / 66.06 | 68.09 / 60.08 | 95.31 / 95.19 | 79.17 / 75.00 |
| Gemini Decision 1 | 77.40 / 75.90 | 73.68 / 71.73 | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 76.51 / 73.61 | 73.03 / 69.29 | 93.75 / 93.41 | 95.83 / 95.65 |
| Jev 1.14 | 74.86 / 71.67 | 70.64 / 66.16 | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 76.72 / 76.11 | 73.03 / 72.39 | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 72.25 / 69.30 | 68.67 / 65.27 | 90.10 / 89.02 | 91.67 / 91.30 |

Jev 1.14 led on earlier sectors (96.35% accuracy). Jev 1.16 and Gemini Decision 1 tied on close actions (47/48).

<details>
<summary>How large was the lead over Go?</summary>

The strongest Go baseline differs by metric. The curated encoder beat Gemini Decision 1 by 5.43 accuracy points (95% CI +3.23 to +7.49) and Jev 1.16 by 6.79 F1 points (+4.51 to +9.05).

We bootstrapped whole requests 5,000 times within five groups. Three disjoint AgentSelect samples (only the first names providers) and two action tests make up the pool.

[Per-split results & timings](agentdecision/frontier/results/go_comparison.csv) · [Intervals](agentdecision/frontier/results/go_intervals.csv) · [Reproduce](agentdecision/frontier/#opencode-go-comparison)

</details>

### Action diagnostics & public subsets

The noncausal 27B model had the best five-test mean (94.01% accuracy, 94.42% F1). It ran on three GPUs. [Trio](agentdecision/frontier/#serve-duo-or-trio) led NearAction at 93.75% accuracy.

Trio and Jev 1.16 differed by just **0.13 points** on mean accuracy. The gap was much larger on individual tests. Trio led by 14.58 points on NearAction and trailed by 7.92 on Dock.

<details>
<summary>Test averages and shared samples</summary>

The five synthetic tests (1,436 decisions) each count for 20%. We inspected them during development. Trio averaged 92.16% / 92.15% and Jev 1.16 averaged 92.03% / 92.35%. The paired 95% interval for the accuracy gap spans −2.40 to +2.60 points.

On six equally weighted public subsets (700 decisions), Trio scored 73.98% / 66.62% and Jev 1.16 scored 72.51% / 70.28%.

Do not add the sample sizes. CrossAction contributes the same 476 decisions to both the benchmark and the action tests. Go reuses Earlier sectors (192) and Close actions (48). The six public subsets come from the remaining six tracks and share 12 AgentSelect request IDs with Go.

[`macro.csv`](agentdecision/frontier/results/macro.csv) · [Full table (paper Table 2)](paper/main.pdf#page=4) · [Scores](agentdecision/frontier/results/scores.csv) · [Paired intervals](agentdecision/frontier/results/paired.csv)

</details>

<a name="how-we-train-the-local-judges"></a>

## How the local judges are trained

In our crossed examples, two requests share the same two teams, as in the rail example. A rule that sees only the task or only the team gets exactly two of four decisions right. On CrossAction, the number of blocks with all four decisions correct rose from 68/119 for v2 to 97/119 for v3. The gain in individual accuracy was 10.29 points ([95% interval across 12 sectors](agentdecision/results/intervals.csv) +6.30 to +14.92).

We pursued two goals. Duo and Trio combine different models to reduce false approvals on similar actions. Our 0.8B models try to distinguish those actions in one forward pass while retaining accuracy on other tasks.

### What did the 0.8B model learn?

We froze Kev’s binary readout and trained rank-8 adapters in its last nine layers. Training on similar actions alone gave 59.82% accuracy across the seven tracks. From that checkpoint we mixed in AgentSelect and SGD requests. With the same training mix, causal attention reached 70.99% and bidirectional full-attention layers reached 72.19%. Expanded and Scaled continued from the bidirectional branch with more requests and a loss that gives extra weight to the harder decision in a pair.

| Checkpoint | All 21,762 · Acc / F1 (%) | Five-test mean · Acc / F1 (%) |
|---|---:|---:|
| [Expanded](agentdecision/single/artifacts/expanded.json) | 74.02 / 74.21 | **89.91 / 89.36** |
| [Scaled](agentdecision/single/artifacts/scaled.json) | 74.52 / 74.13 | 89.05 / 88.26 |

Scaled had the highest average development score. On the five action tests, Expanded led our 0.8B models but trailed Trio and Jev 1.16.

[Training recipe and adapters](agentdecision/single/BENCHMARK.md) · [Training and paired comparisons](paper/main.pdf#page=5)

<details>
<summary>How we trained the encoder, Duo and Trio</summary>

Word overlap alone ranks the right team first on 92.52% of curated pairs and 65.00% on Dock (half credit for ties).

We continued training ModernBERT v3 with rank-8 LoRA on 823 original examples and 423 rewrites from GLM-5.3-Flash after filtering.

[Duo](agentdecision/frontier/artifacts/duo.json) combines the curated encoder and Qwen3-Reranker-0.6B. [Trio](agentdecision/frontier/artifacts/trio.json) combines those two raw scores and a third from Qwen3-4B-Instruct-2507. We adapt both Qwen models with low-rank updates and fit a separate logistic regression for each ensemble.

In five-fold validation (400 requests, 10 sectors), the curated encoder, Duo and Trio got both teams right on 79.25%, 85.25% and 87.25% of requests. Only the final classifiers were cross-validated. The underlying models used development labels for checkpoint selection.

[Training & formulas](paper/main.pdf#page=3) · [Reproduce](agentdecision/frontier/#retrain-and-validate) · [Folds](agentdecision/frontier/results/folds.csv)

</details>

---

## What changes a dispatch decision?

<a name="optional-skills-break-acceptance-even-when-ranking-holds"></a>

### Why would an extra skill get a team rejected?

<a name="the-same-extra-skill-can-change-both-decisions"></a>

Each dot in the CrossAction plot represents one request. All 238 dots sit above the diagonal, so Trio always ranks the capable team first. But only dots in the upper left represent two correct decisions. After both teams gained an optional skill, Trio rejected both on **31 requests, up from 10**.

![CrossAction score pairs before and after inserting one skill. All pairs are ranked correctly, but both teams are rejected for 31 requests after insertion.](paper/ranking.png)

Across 598 requests from Dock, NearAction and CrossAction, Trio withdrew 59 correct approvals and gained only 3. Ranking accuracy stayed at or above 97.5% on each test while decision accuracy fell by 4.58–5.42 points. No encoder input was truncated.

<details>
<summary>Can checking smaller teams help?</summary>

For a three-skill team, accept if any pair of skills passes. This check is off by default and takes up to four calls. On Dock, Trio got the full team and both deletions right on 86/120 requests instead of 51/120. False approvals on incomplete controls rose from 14 to 21 of 120.

On CrossAction the check raised accuracy from 92.23% to 96.01%. On NearAction it added 24 correct and 22 false approvals. If a false approval costs twice as much as a false rejection, that small accuracy gain comes at a loss.

[Paper §6](paper/main.pdf#page=5) · [Deletion](agentdecision/frontier/results/deletion.csv) · [Insertion](agentdecision/frontier/results/insertion.csv) · [Controls](agentdecision/frontier/results/closure.csv) · [Changes](agentdecision/frontier/results/skill_changes.csv) · [Docs](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)

</details>

<a name="execution-outcomes-remain-near-chance"></a>

### Can skill descriptions predict success?

On AgentSearchBench, simply picking the shorter description wins 66.11% of 2,411 pairs. That rises to 88.96% across platforms but falls to 52.58% within a platform.

We matched agents from the same platform and limited the longer description to 1.2 times the shorter one. Trio ranked the successful agent first 49.12% of the time, close to chance. Even with the test labels, the best single threshold gave just **50.42% decision accuracy**.

| Model | Requests | Ranked correctly | Decision accuracy |
|---|---:|---:|---:|
| ModernBERT v3 | 2,169 | 49.75% | 49.93% |
| Trio | 2,168 | 49.12% | 49.58% |

One request exceeded the reranker’s input limit. Trio rejected both candidates on 1,533 requests. [Paper §7](paper/main.pdf#page=6) · [Rematching CSV](agentdecision/frontier/results/transfer_match.csv)

---

<a name="extension-to-tool-selection-under-outages"></a>

## Extension: tool selection under outages

An extra retrieval module can vote a useful passage out of the results. In a [separate study](discovery/) of 2,100 questions, removing a module restored missing evidence on 1,586 questions for at least one choice of modules.

We chose four of eight modules and tested every single-module outage. Compared with Maximin, selecting for shared evidence improved coverage across all five runs from 69.24% to 70.24% (**21 more questions**). With all four modules available, coverage fell from 77.52% to 73.67%.

<details>
<summary>Retrieval datasets and trade-offs</summary>

We observed 28,971 reversals in 588,000 comparisons. HotpotQA, 2WikiMultiHopQA and MuSiQue contributed 700 questions each. MuSiQue accounted for 16 of the 21 net gains. The paired 95% interval for the gain was +0.48 to +1.57 points. For a random single outage, Mean led at 76.01%.

[Paper §8](paper/main.pdf#page=7) · [Quick start](discovery/#quick-start) · [Scores](discovery/results/scores.csv)

</details>

---

[Reproduce the ensemble results](agentdecision/frontier/) · [Tool routing](discovery/#quick-start) · [Earlier tag-based training](agentdecision/curriculum/) · [Paper & sources](paper/) · [Agent reuse study](agentselect/)
