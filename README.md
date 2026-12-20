# AgentDecision · Which skill can we remove?

[Read the paper (PDF)](paper/main.pdf) · [Run the judge](#run-the-judge) · [Benchmark](agentdecision/#data-sources) · [Model weights](agentdecision/frontier/artifacts/) · [Results](agentdecision/frontier/results/) · [Evidence review](paper/PAPER_CLAIM_AUDIT.md)

A rider asks an agent to **find a dock with two e-bikes and reserve one**. A team can locate the dock and check existing reservations. Can it take the job?

**No.** Checking a reservation cannot create one. Change the task to checking an existing hold, and the same team is enough. A search engine can rank the best candidate first and still leave the dispatcher without an answer when only one team is available.

AgentDecision takes a task and a set of free-text skills and returns **one Boolean**. It runs locally without a catalog or a history of similar tasks.

| Research question | What we built | Main finding |
|---|---|---|
| Which tools can fail without losing evidence? | [A router that tests every single-tool outage](discovery/) | Joint coverage rose from 69.24% to **70.24%** across 2,100 executed retrieval problems. Nominal coverage fell by 3.86 points. |
| How do we test whether a team is sufficient? | [10,881 matched requests across seven tracks](agentdecision/) | Every request has an equally sized positive and negative team. Crossed tasks make a team-only shortcut score exactly 50%. |
| Can a local model recognize a missing operation? | [Three trained judges and a learned combination](agentdecision/frontier/) | Across five action tests, **Trio scored 92.16% accuracy and 92.15% F1**. Jev 1.16 scored 92.03% and 92.35%. |

![The correct deletion depends on whether the user wants to check or create a reservation. A paired comparison shows where Trio gains and loses accuracy against Jev.](paper/decisions.png)

## Where does the local judge win?

Each cell gives **accuracy / positive F1** in percent. Each system sees a single candidate at a time. Duo combines ModernBERT with a 0.6B reranker. Trio adds a 4B instruction model. The final linear classifier learns from development examples, with five-fold evaluation grouped by industry.

| Action test | Decisions | Original encoder | Duo | Trio | Jev 1.16 |
|---|---:|---:|---:|---:|---:|
| NearAction · similar operations | 480 | 85.00 / 84.81 | 91.25 / 91.50 | **93.75 / 93.90** | 79.17 / 81.41 |
| CrossAction · held-out sectors | 476 | 94.75 / 94.78 | 94.96 / 94.96 | **96.85 / 96.82** | 94.54 / 94.47 |
| Earlier sectors | 192 | 90.10 / 90.16 | 94.27 / 94.24 | 94.79 / 94.74 | 94.79 / 94.57 |
| Dock · independently written scenarios | 240 | 71.25 / 71.84 | 82.92 / 83.53 | 85.83 / 85.95 | **93.75 / 93.45** |
| Earlier close actions | 48 | 72.92 / 76.36 | 81.25 / 83.02 | 89.58 / 89.36 | **97.92 / 97.87** |

**The strongest gain is on NearAction.** Trio leads Jev by 14.58 accuracy points, with a paired 95% interval of +10.00 to +18.54. On Dock, Jev leads by 7.92 points. Across the five equally weighted tests the accuracy difference has an interval of −2.40 to +2.60 points. The means are close. We have no proof of equivalence. These are inspected synthetic diagnostics with no exhaustive human adjudication.

[All 11 comparisons](agentdecision/frontier/results/scores.csv) · [Paired intervals](agentdecision/frontier/results/paired.csv) · [Macro averages](agentdecision/frontier/results/macro.csv) · [Training ablations](paper/variants.tex) · [Earlier Go model comparisons](decision/generalist/results/metrics.csv)

## What happens when a team gains a skill?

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

## How this relates to other work

[AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) evaluates recommendation. Our matched tests ask whether each proposed team clears an acceptance threshold. [AgentSearchBench](https://arxiv.org/abs/2604.22436) supplies execution-derived judgments. The difference matters because satisfying a listed capability and successfully executing a task can disagree.

The original benchmark contains **21,762 decisions** from AgentSelect, AgentSearchBench, LiveMCPBench, BFCL, ToolRet, SGD and CrossAction. The newer comparison covers **2,136 decisions**, including CrossAction and filtered subsets of the six public sources. The counts overlap. We report the [full encoder evaluation](agentdecision/results/metrics.csv) separately.

Across the six public subsets, Trio averages 73.98% accuracy and 66.62% F1. Jev averages 72.51% and 70.28%. On the AgentSearchBench subset Trio reaches just **45.31% accuracy and 14.63% F1**. We tested whether platform and description length explain the execution result. Across 2,168 requests, [rematching the agents](agentdecision/frontier/results/transfer_match.csv) changes Trio accuracy from 49.84% to 49.58%. Even the best common threshold chosen using the rematched test labels reaches just 50.42%. This is a diagnostic upper bound. The deployed threshold stays fixed.

Use these models for screening. Verify permissions, execution and consequential actions separately.

## Run the judge

The fast encoder works on CPU or CUDA. Start at the repository root with uv. Skip the download if the v2 base is already extracted.

```bash
bash decision/generalist/download.sh modern
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.frontier.export
SKILL_MODEL=dist/generalist/modern-clean "$py" -m uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  -d '{"task":"Find the nearest dock with two electric bikes and put one of them aside for me for ten minutes.","skills":["Locate the closest station meeting a specified e-bike inventory threshold.","Read the rider\u0027s existing reservation status at a station."]}'
```

The encoder returns `false`. Replace the second skill with `Create a ten-minute reservation for an available cycle at a station.` and it returns `true`.

| Local choice | Median / p95 | Use |
|---|---:|---|
| [Curated encoder](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 ms | Fast screening |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 ms | Two local models |
| [Trio](agentdecision/frontier/#serve-duo-or-trio) | 106.93 / 123.71 ms | Highest action average among our tested systems |

Warmed RTX 3090, 240 sequential Dock calls per model including tokenization and excluding HTTP. Trio shared its GPU with another workload. Jev's observed endpoint median was 1,275.81 ms including network and queue time. These timings describe different serving environments.

[Reproduce training and evaluation](agentdecision/frontier/) · [Tool routing model](discovery/#quick-start) · [Earlier tag-based training](agentdecision/curriculum/) · [Research workflow and sources](paper/) · [Agent reuse study](agentselect/)
