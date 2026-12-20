# AgentDecision · Can this team finish the job?

**English** · [简体中文](README.zh-CN.md)

[Paper (PDF)](paper/main.pdf) · [Seven benchmark tracks](#what-is-in-agentdecision) · [All five Go models](#head-to-head-with-opencode-go) · [Run locally](#run-the-judge) · [Trained adapters](agentdecision/frontier/artifacts/)

AgentDecision asks whether **one proposed team can perform every operation in a request**. Given a task and a list of skills in plain text, the local judge returns yes or no, even when there is no other team to rank.

**ModernBERT is the fastest local judge. Duo and Trio reject more incomplete teams on Dock.** On the same 120 requests (240 decisions), false approvals fell from **38 to 25 to 18** while all three models incorrectly rejected 16 sufficient teams each.

| Model | Timing scope | Median (ms) | p95 (ms) | Dock accuracy / positive F1 (%) |
|---|---|---:|---:|---:|
| [ModernBERT (curated)](agentdecision/frontier/artifacts/modern-clean.safetensors) | Local · Dock | 3.58 | 3.69 | 77.50 / 79.39 |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | Local · Dock | 13.55 | 14.13 | 82.92 / 83.53 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio) | Local · Dock | 106.93 | 123.71 | **85.83 / 85.95** |
| Jev 1.16 | Go · 1,456 decisions | 384.92 | 532.60 | — |
| Jev 1.14 | Go · 1,456 decisions | 388.53 | 544.78 | — |
| GPT-6 Luna Decision | Go · 1,456 decisions | 472.54 | 621.72 | — |
| Gemini Decision 2 | Go · 1,456 decisions | 562.11 | 1,179.79 | — |
| Gemini Decision 1 | Go · 1,456 decisions | 613.53 | 1,178.30 | — |

**Accuracy gains on Dock.** Duo adds a trained reranker to the curated encoder and gains **5.42 accuracy points** on Dock. Trio adds an instruction model and gains **8.33 points** over the same encoder. Jev 1.16 still leads on Dock (93.75% accuracy, 93.45% F1). Dashes keep Dock scores separate from Go timings.

**Dock measurements.** [Table 2](paper/main.pdf#page=4) reports offline scores on a synthetic diagnostic used during development. The [error counts](agentdecision/frontier/results/scores.csv) are in the `blind` rows. We timed the same inputs separately, with 240 sequential calls per model on a warmed RTX 3090 including tokenization and excluding HTTP. Trio shared its GPU with another workload. [Appendix C](paper/main.pdf#page=11) reports two decisions that differed between offline batches and single-request inference for Duo, and none for the encoder or Trio.

**Separate [Go comparison](#head-to-head-with-opencode-go).** On 1,456 decisions (83.5% AgentSelect), ModernBERT leads with **82.83% accuracy / 82.90% F1**. Duo and Trio trail it at 80.15% / 78.95% and 78.71% / 77.92%, respectively.

**Go endpoint latency** covers the successful attempt for each of [1,456 decisions per model](agentdecision/frontier/results/go_comparison.csv), including network and queue time but excluding prior failures and retry waits. We pool the [recorded milliseconds](decision/generalist/results/) across five splits and use linear interpolation for p95. For Gemini’s shared split we skip the first 128 calibration calls in each [original log](decision/results/), following the [comparison protocol](agentdecision/frontier/evaluation/go_comparison.py#L33-L37). The local and remote tests use different inputs and timing scopes, so their ratios cannot establish a hardware speedup.

**A rail dispatcher needs to keep this week’s hazardous cargo off the coastal line. Can a team that finds the shipment and displays its planned route take the assignment?**

No. The dispatcher could see the route plan, but the shipment could still be assigned to the coastal line. Both teams can find loads by cargo class. Only one can impose a restriction on a specific line.

| Request for the same shipment | Find + display route | Find + restrict line |
|---|:---:|:---:|
| Show the planned route | **Yes** | No |
| Block the shipment from the coastal line | No | **Yes** |

These are **reference labels** for a [synthetic CrossAction test case](agentdecision/data/contrasts.json#L4783-L4789). The table shortens the requests. The [API example](#run-the-judge) uses the original text. The judge returns a Boolean and cannot change railway operations.

## What we built

1. **[A benchmark for team sufficiency](agentdecision/)** with 10,881 matched tasks and 21,762 decisions across seven tracks. Each task tests whether a judge can accept a sufficient team and reject a plausible alternative.
2. **[Local decision models](agentdecision/frontier/)** trained on pairs of requests that reverse which team is correct. The fast encoder takes **3.58 ms** per request at the median on Dock. Trio averages **92.16% accuracy and 92.15% positive F1** across five action tests.
3. **[Tests of how decisions change](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)** when a skill is added or removed, or when we match agents by platform and description length. On CrossAction, Trio ranks every pair correctly after insertion but rejects both teams for 31 requests.

## What is in AgentDecision?

Each task has a positive team and an equally sized negative team. The judge sees each separately. We remove duplicate normalized requests and indistinguishable teams. These labels measure different things. A missing reference capability can leave another solution open. Only AgentSearchBench uses judgments of observed executions. The last two columns report **ModernBERT v3** on the full benchmark.

| Source | Decisions | What a positive label means | Accuracy | F1 |
|---|---:|---|---:|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | Preserves the reference capabilities | 83.53 | 83.88 |
| [Schema-Guided Dialogue (SGD)](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | Matches the requested service intent | 86.32 | 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | Received a positive execution judgment | 47.86 | 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | Covers the called functions | 84.98 | 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | Contains the listed relevant tools | 72.75 | 73.30 |
| [CrossAction (ours)](agentdecision/data/contrasts.json) | 476 | Covers the exact operation in a held-out sector | 94.75 | 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | Includes the annotated MCP tools | 55.30 | 47.79 |

[Dataset construction](agentdecision/#data-sources) · [Pair manifest](agentdecision/results/index.csv) · [Full benchmark results](agentdecision/results/metrics.csv)

## How we train the local judges

We hold the teams fixed and change the requested action, as in the rail dispatch example. To distinguish similar operations, we continue training v3 on curated contrasts and rewrites using low-rank adapters. **ModernBERT** in the Go table is this updated encoder. The original v3 checkpoint remains the baseline in the full benchmark and action tables.

Ranking the sufficient team first still allows both teams to pass. We trained two additional judges to test whether their scores help the encoder accept the right team **and** reject the other. We adapted each Qwen model with low-rank updates for binary decisions. [Duo](agentdecision/frontier/artifacts/duo.json) combines the curated encoder and Qwen3-Reranker-0.6B. [Trio](agentdecision/frontier/artifacts/trio.json) adds Qwen3-4B-Instruct-2507. Each combination fits its own logistic regression to the raw scores and evaluates one team at a time.

On 400 NearAction and CrossAction development pairs, the fraction with **both decisions correct** rose from 79.25% with the encoder score alone to 85.25% with two scores and 87.25% with three. We cross-validated only the final classifier in five folds grouped by industry, then refit on all 400 pairs. The underlying models already used development data for checkpoint selection. [Training and evaluation](agentdecision/frontier/#retrain-and-validate) · [Fold results](agentdecision/frontier/results/folds.csv)

## Head-to-head with OpenCode Go

**ModernBERT led all five Go models on both pooled metrics across 1,456 decisions.** AgentSelect accounted for 1,216 decisions (83.5%) and drove the overall lead.

- **Accuracy improved by 5.43 percentage points** over Gemini Decision 1, the most accurate Go model (82.83% vs. 77.40%). ModernBERT made **79 fewer errors**. The paired 95% confidence interval for the gain was +3.23 to +7.49 points.
- **Positive F1 improved by 6.79 points** over Jev 1.16, the strongest Go model on this metric (82.90% vs. 76.11%). The paired 95% confidence interval for the gain was +4.51 to +9.05 points. [Paired intervals](agentdecision/frontier/results/go_intervals.csv)

We compared the local models with all five decision models in the [Go catalog](https://opencode.ai/zen/go/v1/models). Each system judged the **same 728 tasks and 1,456 candidates**. The table combines frozen local predictions with archived Go responses matched by task ID and candidate. Each cell gives **accuracy / positive F1 (%)**.

| Model | All 1,456 | AgentSelect · 1,216 | Cross-sector · 192 | Close actions · 48 |
|---|---:|---:|---:|---:|
| ModernBERT (ours) | **82.83 / 82.90** | **81.74 / 81.74** | 90.62 / 90.62 | 79.17 / 81.48 |
| Duo (ours) | 80.15 / 78.95 | 77.88 / 76.17 | 94.27 / 94.24 | 81.25 / 83.02 |
| Trio (ours) | 78.71 / 77.92 | 75.74 / 74.72 | 94.79 / 94.74 | 89.58 / 89.36 |
| Gemini Decision 1 | 77.40 / 75.90 | 73.68 / 71.73 | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 76.51 / 73.61 | 73.03 / 69.29 | 93.75 / 93.41 | 95.83 / 95.65 |
| Jev 1.14 | 74.86 / 71.67 | 70.64 / 66.16 | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 76.72 / 76.11 | 73.03 / 72.39 | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 72.25 / 69.30 | 68.67 / 65.27 | 90.10 / 89.02 | 91.67 / 91.30 |

**Where the lead came from.** Compared with Gemini Decision 1, ModernBERT made 98 fewer errors on AgentSelect and 19 more across the two action tests combined. **Jev 1.14 led on the 192 cross-sector decisions.** Jev 1.16 and Gemini Decision 1 each answered 47 of 48 close-action cases correctly.

Each decision has equal weight. The three disjoint AgentSelect samples reuse 256, 192 and 160 benchmark requests. Only the first retains explicit provider names, so a shared request ID need not imply identical skill text. The two remaining tests also appear below. [Per-split scores, error counts and remote timings](agentdecision/frontier/results/go_comparison.csv) · [Reproduce the comparison](agentdecision/frontier/#opencode-go-comparison)

## Which local model should I use?

Choose **ModernBERT** for fast screening. **Trio** has the highest action average among our models. The paper compares local models with Jev 1.16 on two groups of tests, averaging each metric equally across tracks within a group.

- **Action diagnostics (1,436 decisions).** CrossAction reuses all 476 benchmark decisions. Earlier sectors (192) and earlier close actions (48) are the two action tests in the Go table. NearAction (480) and Dock (240) add similar operations and independently written scenarios. Trio averages **92.16% accuracy / 92.15% F1**, versus **92.03% / 92.35%** for Jev.
- **Public subsets (700 decisions).** We filter the other six benchmark tracks for length and sensitive text, then sample by hash. Five contribute 64 pairs each and LiveMCPBench contributes 30. The AgentSelect sample shares 12 request IDs with the Go comparison. Trio averages **73.98% accuracy / 66.62% F1**, versus **72.51% / 70.28%** for Jev.

These 2,136 decisions overlap the other evaluations. The averages describe different task mixes and cannot measure improvement over the pooled Go score. [Evaluation samples](agentdecision/frontier/results/index.csv) · [Macro averages](agentdecision/frontier/results/macro.csv)

<details>
<summary>Five action tests in the paper · Trio vs Jev 1.16</summary>

| Action test | Decisions | Encoder v3 | Duo | Trio | Jev 1.16 |
|---|---:|---:|---:|---:|---:|
| NearAction · similar operations | 480 | 85.00 / 84.81 | 91.25 / 91.50 | **93.75 / 93.90** | 79.17 / 81.41 |
| CrossAction · held-out sectors | 476 | 94.75 / 94.78 | 94.96 / 94.96 | **96.85 / 96.82** | 94.54 / 94.47 |
| Earlier sectors | 192 | 90.10 / 90.16 | 94.27 / 94.24 | 94.79 / 94.74 | 94.79 / 94.57 |
| Dock · independently written scenarios | 240 | 71.25 / 71.84 | 82.92 / 83.53 | 85.83 / 85.95 | **93.75 / 93.45** |
| Earlier close actions | 48 | 72.92 / 76.36 | 81.25 / 83.02 | 89.58 / 89.36 | **97.92 / 97.87** |

**The strongest gain is on NearAction.** Trio leads Jev by 14.58 accuracy points, with a paired 95% interval of +10.00 to +18.54. On Dock, Jev leads by 7.92 points. Across the five equally weighted tests the accuracy difference has an interval of −2.40 to +2.60 points. The means are close. We have no proof of equivalence. These are inspected synthetic diagnostics with no exhaustive human adjudication.

[Complete action and public-source results](agentdecision/frontier/results/scores.csv) · [Paired intervals](agentdecision/frontier/results/paired.csv)

</details>

## What changes a dispatch decision?

**Execution outcomes.** On 2,168 AgentSearchBench requests, Trio scored 49.84% with the original candidates and 49.58% after matching platform and description length. The best common threshold chosen with test labels reached only 50.42% after matching. This diagnostic reuses observed outcomes. A dispatcher still needs to verify execution. [Rematching experiment](agentdecision/frontier/results/transfer_match.csv)

**Skill changes.** We reuse the 120 Dock requests for deletion tests. For insertion, we also include 240 NearAction and 238 CrossAction requests. These interventions change the teams while keeping the requests fixed.

<details>
<summary>Why a correct ranking can still lead to a failed dispatch</summary>

A team that can already complete a task should still be able to do so with an optional tool. We test the full team, then remove an optional skill and a required skill in separate calls. **All three answers must be correct.** A separate negative control adds an unrelated skill to an incomplete team.

| System | Perfect triples ↑ | Incorrect approvals on controls ↓ |
|---|---:|---:|
| Trio | 51 / 120 | 14 / 120 |
| Trio with subset checks | **86 / 120** | 21 / 120 |
| Jev 1.16 | 105 / 120 | 5 / 120 |

The optional rule accepts a three-skill team if any two-skill subset passes. It fixes contradictions but propagates some mistakes and can require four calls. It is disabled by default. [Deletion tests](agentdecision/frontier/results/deletion.csv) · [Matched controls](agentdecision/frontier/results/closure.csv)

### The same extra skill can change both decisions

We gave both teams the same optional skill from their industry on 598 requests. Trio withdrew **59 correct approvals** and gained three. None of the 1,196 expanded descriptions was truncated by the encoder.

![CrossAction score pairs before and after inserting one skill. All pairs are ranked correctly, but both teams are rejected for 31 requests after insertion.](paper/ranking.png)

On CrossAction, subset checks bring accuracy from 92.23% to 96.01%. On NearAction they add 24 correct approvals and 22 false approvals. This small net benefit disappears when a false approval costs twice as much as a false rejection. [Paired comparisons](agentdecision/frontier/results/insertion.csv) · [Changes by label](agentdecision/frontier/results/skill_changes.csv)

</details>

## Extension to tool selection under outages

A team can ignore an optional skill. A retrieval module that votes on the next passage can instead displace evidence. In a separate experiment we select four of eight modules and rerun retrieval after each single deletion. Success requires all supporting passages in the original run and in every deletion.

On **2,100 multi-hop questions** (700 each from HotpotQA, 2WikiMultiHopQA and MuSiQue), selecting tools by shared evidence preserved all required passages on **21 more questions** than maximin routing (69.24% → 70.24%). Normal coverage fell by 3.86 percentage points. These percentages measure joint retrieval success, separate from the judge’s accuracy. [Routing method](discovery/) · [Retrieval results](discovery/results/scores.csv)

## Run the judge

The fast encoder works on CPU or CUDA. From the repository root, skip the download if the v2 base is already extracted.

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.frontier.export
SKILL_MODEL=dist/generalist/modern-clean "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{"task":"Find the hazardous cargo load moving this week and block it from the coastal line.","skills":["Restrict a load from a track line.","Search loads by cargo class."]}
JSON
```

The [benchmark label](agentdecision/data/squares.py#L5-L10) is `true`. Replace the first skill with `Display a load's planned route.` and the label becomes `false`. To test the first row, use `Find the hazardous cargo load moving this week and show its route plan.` The labels reverse. We did not run the API for this example.

[Reproduce training and evaluation](agentdecision/frontier/) · [Tool routing model](discovery/#quick-start) · [Earlier tag-based training](agentdecision/curriculum/) · [Research workflow and sources](paper/) · [Agent reuse study](agentselect/)
