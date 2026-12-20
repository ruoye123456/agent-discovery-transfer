# AgentDecision · Can this team finish the job?

[Paper (PDF)](paper/main.pdf) · [All five Go models](#head-to-head-with-opencode-go) · [Seven benchmark tracks](#what-is-in-agentdecision) · [Run locally](#run-the-judge) · [Trained adapters](agentdecision/frontier/artifacts/)

**82.83% accuracy · 82.90% F1 · 1,456 decisions shared with five Go models** — our local ModernBERT encoder leads on this comparison.

**Checkout is down. The top-ranked team can find the faulty release and preview a rollback. Should the dispatcher hand it the recovery job?**

No. The team can explain what would change, but it cannot restore checkout. A dispatcher that accepts it loses time before anyone starts the recovery. AgentDecision checks whether one proposed team covers every requested operation, even when there is no second candidate to rank.

| Same incident, different assignment | Trace + preview | Trace + execute |
|---|:---:|:---:|
| Identify the bad release and preview the rollback | **Yes** | No |
| Identify the bad release and roll it back | No | **Yes** |

These are the local encoder’s responses to the [example below](#run-the-judge). The model reads free-text skills and returns a Boolean. It never executes a rollback or grants permission.

## Three contributions

1. **[Choose tools that survive outages.](discovery/)** We score the evidence retained across every single-tool deletion. On 2,100 retrieval tasks this preserved all required passages on **21 more tasks** than maximin routing (69.24% → 70.24%). Normal coverage fell by 3.86 points.
2. **[Measure whether a team is sufficient.](agentdecision/)** AgentDecision turns **AgentSelect, AgentSearchBench, LiveMCPBench, BFCL, ToolRet and SGD** into matched tests and adds **CrossAction**, our own test of action reversals. Together they cover **10,881 tasks and 21,762 decisions**.
3. **[Train a local yes/no judge.](agentdecision/frontier/)** We train on tasks that swap which team is correct. Our fast encoder takes **3.58 ms** per request at the median. Our three-model classifier, **Trio**, scores **92.16% accuracy and 92.15% positive F1** averaged across five action tests.

## Head-to-head with OpenCode Go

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

**ModernBERT made 79 fewer errors than Gemini Decision 1**, the most accurate Go model here. Its accuracy lead was 5.43 percentage points (paired 95% interval +3.23 to +7.49). Its F1 lead over Jev 1.16, the strongest Go model on F1, was 6.79 points (+4.51 to +9.05). **Jev 1.14 led across sectors**, while Jev 1.16 and Gemini Decision 1 each answered 47 of 48 close-action cases correctly. [Paired intervals](agentdecision/frontier/results/go_intervals.csv)

The pooled score counts each decision equally, so **AgentSelect contributes 83.5% of the total**. These are three disjoint AgentSelect samples plus two action tests. The five-test action average above uses a different mix. [Per-split scores, error counts and remote timings](agentdecision/frontier/results/go_comparison.csv) · [Reproduce the comparison](agentdecision/frontier/#opencode-go-comparison)

## What is in AgentDecision?

Each task has a positive team and an equally sized negative team. The judge sees each team separately. The last two columns show our **v3 ModernBERT** results on the complete benchmark. The Go comparison covers a smaller set.

| Source | Decisions | What a positive label means | Accuracy | F1 |
|---|---:|---|---:|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | Preserves the reference capabilities | 83.53 | 83.88 |
| [Schema-Guided Dialogue (SGD)](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | Matches the requested service intent | 86.32 | 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | Received a positive execution judgment | 47.86 | 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | Covers the called functions | 84.98 | 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | Contains the listed relevant tools | 72.75 | 73.30 |
| [CrossAction (ours)](agentdecision/data/contrasts.json) | 476 | Covers the exact operation in a held-out sector | 94.75 | 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | Includes the annotated MCP tools | 55.30 | 47.79 |

**Execution is the hardest target.** We repeated the AgentSearchBench comparison on 2,168 requests after matching candidates by platform and description length. Trio scored 49.58%. Even the best common threshold selected using test labels reached just 50.42%. A dispatcher still needs to verify actual execution. [Rematching experiment](agentdecision/frontier/results/transfer_match.csv) · [Full benchmark results](agentdecision/results/metrics.csv) · [Dataset construction](agentdecision/#data-sources)

## Which local model should I use?

Choose **ModernBERT** for fast screening. **Duo** combines its scores with a 0.6B reranker. **Trio** also uses a 4B instruction model and performs best among our models on the five synthetic action tests. A linear classifier combines the scores. We evaluated this classifier with five folds grouped by industry.

<details>
<summary>Five action tests in the paper · Trio vs Jev 1.16</summary>

| Action test | Decisions | Original encoder | Duo | Trio | Jev 1.16 |
|---|---:|---:|---:|---:|---:|
| NearAction · similar operations | 480 | 85.00 / 84.81 | 91.25 / 91.50 | **93.75 / 93.90** | 79.17 / 81.41 |
| CrossAction · held-out sectors | 476 | 94.75 / 94.78 | 94.96 / 94.96 | **96.85 / 96.82** | 94.54 / 94.47 |
| Earlier sectors | 192 | 90.10 / 90.16 | 94.27 / 94.24 | 94.79 / 94.74 | 94.79 / 94.57 |
| Dock · independently written scenarios | 240 | 71.25 / 71.84 | 82.92 / 83.53 | 85.83 / 85.95 | **93.75 / 93.45** |
| Earlier close actions | 48 | 72.92 / 76.36 | 81.25 / 83.02 | 89.58 / 89.36 | **97.92 / 97.87** |

**The strongest gain is on NearAction.** Trio leads Jev by 14.58 accuracy points, with a paired 95% interval of +10.00 to +18.54. On Dock, Jev leads by 7.92 points. Across the five equally weighted tests the accuracy difference has an interval of −2.40 to +2.60 points. The means are close. We have no proof of equivalence. These are inspected synthetic diagnostics with no exhaustive human adjudication.

[Complete action and public-source results](agentdecision/frontier/results/scores.csv) · [Paired intervals](agentdecision/frontier/results/paired.csv) · [Macro averages](agentdecision/frontier/results/macro.csv)

</details>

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
  -d '{"task":"Identify the release causing checkout failures and roll it back in production.","skills":["Trace failed checkout requests to a release.","Preview a production rollback without executing it."]}'
```

The response is `false`. Replace the second skill with `Roll back a production service to the previous release.` and the response is `true`. To test the first row, change the task to `Identify the release causing checkout failures and preview the rollback without executing it.`

| Local choice | Median / p95 | Use |
|---|---:|---|
| [Curated encoder](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 ms | Fast screening |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 ms | Two local models |
| [Trio](agentdecision/frontier/#serve-duo-or-trio) | 106.93 / 123.71 ms | Highest action average among our tested systems |

Warmed RTX 3090, 240 sequential Dock calls per model including tokenization and excluding HTTP. Trio shared its GPU with another workload. The Go endpoint medians on the separate 1,456-decision comparison were 384.92 ms for Jev 1.16, 388.53 ms for Jev 1.14, 472.54 ms for GPT-6 Luna Decision, 562.11 ms for Gemini Decision 2 and 613.53 ms for Gemini Decision 1. Remote measurements include network and queue time, so they cannot establish a hardware speedup.

[Reproduce training and evaluation](agentdecision/frontier/) · [Tool routing model](discovery/#quick-start) · [Earlier tag-based training](agentdecision/curriculum/) · [Research workflow and sources](paper/) · [Agent reuse study](agentselect/)
