<a name="agentdecision--can-this-team-finish-the-job"></a>

# AgentDecision · Can this team complete the task?

**English** · [简体中文](README.zh-CN.md)

[Paper (PDF)](paper/main.pdf) · [Benchmark](#what-is-in-agentdecision) · [Go comparison](#head-to-head-with-opencode-go) · [Run locally](#run-the-judge) · [Trained adapters](agentdecision/frontier/artifacts/)

**AgentDecision** asks whether **one proposed agent team can perform every operation in a request**—returning `true` or `false` from task text and plain-text skills, even when there is no other team to rank.

**Start with [ModernBERT (curated)](#run-the-judge) for online dispatch.** It has the lowest local Dock latency in the table below (3.58 ms median) and the best accuracy / F1 on the AgentSelect-heavy Go comparison (82.83% / 82.90%). It runs on CPU or CUDA. The latency figure is for GPU inference.

* **For broad coverage**, [ModernBERT v3](agentdecision/#run-the-judge) leads all 18 configurations on the full seven-track benchmark (76.35% / 75.71%).
* **For similar actions on a single 0.8B model**, try [Expanded](#single-model). It gets 46/48 close actions right versus 38/48 for the curated encoder. On Dock it cuts false approvals from 38 to 16, but false rejections rise from 16 to 26.
* **For the highest five-test action average**, the noncausal 27B model scores 94.01% / 94.42%. It required three GPUs here. [Trio](agentdecision/frontier/#serve-duo-or-trio) leads NearAction at 93.75%.

[All 18 configurations by dataset](agentdecision/single/results/full.md) · [Five action tests](agentdecision/single/results/diagnostics.md) · [Methods and uncertainty](paper/main.pdf#page=12)

### Why ranking is not enough

A rail dispatcher needs to keep this week's hazardous cargo off the coastal line. Can a team that finds the shipment and displays its planned route take the assignment?

No. Both teams can find loads by cargo class, but only one can restrict a load from a specific line.

| Request for the same shipment | Find + display route | Find + restrict line |
|---|:---:|:---:|
| Show the planned route | **Yes** | No |
| Block the shipment from the coastal line | No | **Yes** |

*Reference labels from a [synthetic CrossAction test case](agentdecision/data/contrasts.json#L4783-L4789) (shortened; full English text in the [API example](#run-the-judge)). The judge returns a Boolean and cannot operate railway systems.*

### Speed and quality at a glance

| Model | Local · Dock (240)<br>Med / p95 (ms) | Remote timing<br>Med / p95 (ms) | Dock · 240 dec.<br>Acc/F1 · FP/FN · Δ | Go 1,456 pooled<br>Acc. / F1 (%) |
|---|---:|---:|---:|---:|
| [ModernBERT (curated)](agentdecision/frontier/artifacts/modern-clean.safetensors) | 3.58 / 3.69 | — | 77.50 / 79.39%<br>FP 38 · FN 16 · base | **82.83 / 82.90** |
| [Expanded 0.8B](#single-model) | 11.16 / 11.38 | — | 82.50 / 81.74%<br>FP 16 · FN 26 · +5.00 pp | 75.82 / 77.44 |
| [Scaled 0.8B](#single-model) | 11.47 / 11.58 | — | 81.25 / 80.18%<br>FP 16 · FN 29 · +3.75 pp | 77.95 / 78.67 |
| [Duo](agentdecision/frontier/#serve-duo-or-trio) | 13.55 / 14.13 | — | 82.92 / 83.53%<br>FP 25 · FN 16 · +5.42 pp | 80.15 / 78.95 |
| [Trio](agentdecision/frontier/#serve-duo-or-trio)¹ | 106.93 / 123.71 | — | 85.83 / 85.95%<br>FP 18 · FN 16 · +8.33 pp | 78.71 / 77.92 |
| LiquidAI d1-2B | 14.60 / 14.88 | — | 82.08 / 78.82%<br>FP 3 · FN 40 | 72.05 / 66.06 |
| Jev 1.16 (Dock · 240, remote) | — | 1,275.81 / —² | 93.75 / 93.45%³<br>FP 2 · FN 13 | — |
| Jev 1.16 (Go · 1,456) | — | 384.92 / 532.60 | — | 76.72 / 76.11 |
| Jev 1.14 (Go · 1,456) | — | 388.53 / 544.78 | — | 74.86 / 71.67 |
| GPT-6 Luna Decision (Go · 1,456) | — | 472.54 / 621.72 | — | 72.25 / 69.30 |
| Gemini Decision 2 (Go · 1,456) | — | 562.11 / 1,179.79 | — | 76.51 / 73.61 |
| Gemini Decision 1 (Go · 1,456) | — | 613.53 / 1,178.30 | — | 77.40 / 75.90 |

Dock scores use offline batches. The local column uses warmed RTX 3090 CUDA graphs. Remote times include network and queueing. **Compare quality within each workload.** [Seven-track eager timings, including v3 and 27B](agentdecision/single/results/full.md)

<details>
<summary>Timing protocol, error counts and sources</summary>

* **Reading the table.** A dash means unmeasured or unreported for that scope. FP counts false approvals and FN counts false rejections. Δ gives the local model’s Dock accuracy gain over the curated encoder in percentage points (pp).
* **Dock.** Local and remote runs use the same 120 requests (240 decisions). Local timing uses sequential batch-one CUDA graphs on a warmed RTX 3090, including tokenization and transfers but excluding HTTP. ¹Trio shared its GPU. ²Jev 1.16 remote timing includes network and queue time. Its Dock p95 was not reported. ³[Table 2](paper/main.pdf#page=4) reports offline quality. Dock is a synthetic diagnostic inspected during development (`blind` in [scores.csv](agentdecision/frontier/results/scores.csv)). Batch-one serving differed from offline batches on two decisions for Duo and none for the curated encoder or Trio. See [Appendix C](paper/main.pdf#page=11).
* **Go pooled.** This separate workload covers 1,456 decisions per model. Successful attempts include network and queue time and exclude prior failures and retry waits. We interpolate p95 linearly over pooled [per-split logs](decision/generalist/results/), skipping the first 128 calibration calls in each Gemini [original log](decision/results/) for the `shared` split per the [comparison protocol](agentdecision/frontier/evaluation/go_comparison.py#L33-L37). **Ratios across different timing boundaries or workloads cannot establish hardware speedups.**
* [Expanded and Scaled](agentdecision/single/results/timing.csv) changed one and two decisions respectively between batch and graph inference. [d1](agentdecision/single/results/d1-timing.csv) changed one. Its native median / p95 was 38.37 / 49.26 ms. [All Dock scores](agentdecision/single/results/diagnostics.md)

</details>

---

<a name="what-we-built"></a>

<a name="what-is-in-agentdecision"></a>

## What is in AgentDecision?

AgentDecision contains **10,881 matched tasks (21,762 decisions)** across seven tracks. Each request pairs one **reference-positive** team with one equal-size **reference-negative** team; the judge sees one team at a time (task text + plain-text skills only). Labels follow **each source's target semantics**, not guaranteed real-world feasibility—only **AgentSearchBench** uses observed execution judgments.

| Source | Decisions | Reference-positive meaning | Original v3 Acc. / F1 (%) |
|---|---:|---|---:|
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | 7,092 | Preserves reference capabilities | 83.53 / 83.88 |
| [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 6,080 | Matches requested service intent | 86.32 / 86.73 |
| [AgentSearchBench](https://arxiv.org/abs/2604.22436) | 4,822 | Positive observed execution judgment | 47.86 / 33.39 |
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) | 2,470 | Covers called functions | 84.98 / 86.27 |
| [ToolRet](https://huggingface.co/datasets/mteb/ToolRetrieval) | 690 | Contains listed relevant tools | 72.75 / 73.30 |
| [CrossAction (ours)](agentdecision/data/contrasts.json) | 476 | Exact operation in a held-out synthetic sector | 94.75 / 94.78 |
| [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) | 132 | Includes annotated MCP tools | 55.30 / 47.79 |

*Baseline shown: **ModernBERT v3** (threshold `-0.2`; balanced labels; positive = `true`).* [Construction](agentdecision/#data-sources) · [Manifest](agentdecision/results/index.csv) · [Full metrics](agentdecision/results/metrics.csv)

These are the original v3 scores from Table 1. The seven-track headline uses the BF16 rerun. Precision and batching can change a few decisions.

---

## Key experiments

<a name="head-to-head-with-opencode-go"></a>

### OpenCode Go comparison (1,456 decisions)

Frozen local predictions matched against archived responses for all five decision models in the [OpenCode Go catalog](https://opencode.ai/zen/go/v1/models) on the same 728 tasks (**Accuracy / positive F1 %**):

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

* **Do not generalize from the pooled score alone:** `ModernBERT (curated)` leads overall by **+5.43 pp** accuracy over Gemini Decision 1 (`79` fewer errors, 95% CI `[+3.23, +7.49]`) and **+6.79 pp** F1 over Jev 1.16 (`[+4.51, +9.05]`), driven by **AgentSelect (83.5% of the pool)**. On the two action splits combined, it makes **19 more errors** than Gemini Decision 1 (98 fewer on AgentSelect).
* **Go models lead both action splits:** **Jev 1.14** tops `Earlier sectors` (`96.35%`), while **Jev 1.16** and **Gemini Decision 1** tie on `Close actions` (`47/48` each). Intervals use 5,000 paired whole-request bootstrap resamples within each of the five samples (three disjoint AgentSelect subsets—only one retains explicit provider names—plus `Earlier sectors` and `Close actions`, reused in the action tests below). [Per-split results & timings](agentdecision/frontier/results/go_comparison.csv) · [Intervals](agentdecision/frontier/results/go_intervals.csv) · [Reproduce](agentdecision/frontier/#opencode-go-comparison)

### Action diagnostics & public subsets

Trio and Jev 1.16 differ by just **0.13 accuracy points** on the five-test mean. Trio leads by **14.58 points** on NearAction and trails by **7.92** on Dock. Choose the test that best matches the work your agents do.

<details>
<summary>Five action tests, six public subsets and sample overlap</summary>

* **Five action tests (1,436 decisions):** On equal-weight macro averages ([`macro.csv`](agentdecision/frontier/results/macro.csv), 20% per test at full precision), **Trio** (`92.16%` acc. / `92.15%` F1) and **Jev 1.16** (`92.03%` / `92.35%`) are close—difference `+0.13 pp` acc. (`[-2.40, +2.60]`), **not proof of equivalence**. Strengths flip by test: `Trio` leads **NearAction** (`93.75%` vs. `79.17%`, +14.58 pp) and edges **CrossAction** (`96.85%` vs. `94.54%`); `Jev 1.16` leads **Dock** (`93.75%` vs. `85.83%`, Jev leads by 7.92 pp) and **Close actions** (`97.92%` vs. `89.58%`); they tie on **Earlier sectors** (`94.79%` acc. each). *(Macro averages for v3 / curated / Duo: `82.80 / 83.59`, `85.91 / 86.88`, `88.93 / 89.45`.)*
* **Six filtered public subsets (700 decisions):** `Trio` averages across equally weighted tracks `73.98%` acc. / `66.62%` F1 vs. `Jev 1.16` at `72.51%` / `70.28%`. Action tests are synthetic diagnostics inspected during development without exhaustive human adjudication.
* **Sample reuse.** CrossAction reuses all 476 decisions from the full benchmark. Earlier sectors (192) and Close actions (48) also appear in the Go comparison. The 700 public decisions come from the other six benchmark tracks, with 12 AgentSelect request IDs shared with the Go comparison. [Full table (paper Table 2)](paper/main.pdf#page=4) · [Scores](agentdecision/frontier/results/scores.csv) · [Paired intervals](agentdecision/frontier/results/paired.csv)

</details>

### What did the 0.8B model learn?

Training on action contrasts alone gave **59.82%** accuracy on the seven tracks. Replaying them alongside AgentSelect and SGD raised it to **70.99%**. With bidirectional attention it reached **72.19%**. Larger training mixtures improved broad coverage, but the gain did not carry over to every action test.

[Scaled](agentdecision/single/artifacts/scaled.json) won on development data and scored **74.52% / 74.13%** on all 21,762 decisions. [Expanded](agentdecision/single/artifacts/expanded.json) scored **74.02% / 74.21%** there and led our 0.8B models on the five action tests (89.91% / 89.36%). Both trail Trio and Jev 1.16 on that action mean. [Training and paired comparisons](paper/main.pdf#page=5)

---

<a name="how-we-train-the-local-judges"></a>

## How the local judges are trained

**Expanded and Scaled** share the Kev 0.8B base. Training pairs two teams for each request. At inference, one forward pass scores a single team. [Training recipe and adapters](agentdecision/single/BENCHMARK.md)

We build **crossed action blocks**: fix two teams and swap two requests so the reference-positive team flips (like the rail example). Deterministic rules using only the request or only the team get exactly 2 of 4 right—**though lexical shortcuts remain** (word-overlap Jaccard still wins `92.52%` of curated pairs and `65.00%` on Dock).

* **`ModernBERT (curated)`:** Continues **ModernBERT v3** with rank-8 LoRA on curated GLM-5.3-Flash contrasts and paraphrases (`823` originals + `423` rewrites after filtering).
* **Duo and Trio** each fit a separate logistic regression on the raw scores for one team. [Duo](agentdecision/frontier/artifacts/duo.json) combines the curated encoder and `Qwen3-Reranker-0.6B`. [Trio](agentdecision/frontier/artifacts/trio.json) directly combines those two scores with the score from `Qwen3-4B-Instruct-2507`. Both Qwen models use low-rank adaptation for binary decisions.

On 400 NearAction + CrossAction dev pairs (5-fold CV by 10 sectors), **both decisions correct on a request** rose `79.25% → 85.25% → 87.25%` (accuracy `89.50% → 92.25% → 93.38%`). Only the final linear readout is cross-validated; backbones used dev labels for checkpoint selection, and continuation uses one seed (`291`). [Training & formulas](paper/main.pdf#page=3) · [Reproduce](agentdecision/frontier/#retrain-and-validate) · [Folds](agentdecision/frontier/results/folds.csv)

---

## What changes a dispatch decision?

### Optional skills break acceptance even when ranking holds

<a name="the-same-extra-skill-can-change-both-decisions"></a>

On **598 requests** (Dock, NearAction, CrossAction; zero encoder truncations), adding the same optional skill to both candidate teams leaves `Trio`'s pairwise ranking at **≥97.5%**, yet withdraws **59 correct approvals** (gains only 3) and drops accuracy **4.58–5.42 pp**. On **CrossAction**, every pair stays ranked correctly (above the diagonal), yet **31 requests reject both teams** (up from 10).

![CrossAction score pairs before and after inserting one skill. All pairs are ranked correctly, but both teams are rejected for 31 requests after insertion.](paper/ranking.png)

* A global offset (`δ = 0.622`, fit on 800 dev panels) cannot fix asymmetric score shifts (on CrossAction, mean positive logit drops `2.17` while negative rises `0.25`).
* **Optional subset checks** (accept a 3-skill team if any 2-skill subset passes; **off by default**, up to 4 calls) raise `Trio`'s Dock deletion triples from **51/120 → 86/120** (`Jev 1.16`: **105/120**, 0 reversals) and recover CrossAction insertion accuracy (`92.23% → 96.01%`), **at a cost in false approvals**: Dock controls rise `14 → 21/120`, NearAction gains only `+0.42 pp` (`+24` true / `+22` false—hurting when a false approval costs 2× a false rejection), and the standalone 4B judge drops (`82.08% → 75.00%`). [Paper §6](paper/main.pdf#page=5) · [Deletion](agentdecision/frontier/results/deletion.csv) · [Insertion](agentdecision/frontier/results/insertion.csv) · [Controls](agentdecision/frontier/results/closure.csv) · [Changes](agentdecision/frontier/results/skill_changes.csv) · [Docs](agentdecision/frontier/#controlled-changes-to-the-candidate-sets)

### Execution outcomes remain near chance

On **AgentSearchBench**, a shorter-description-first rule wins `66.11%` of all 2,411 pairs (`88.96%` cross-platform vs. `52.58%` within-platform). After rematching candidates by **same platform and length ratio ≤ 1.2**, pairwise **ranking** sits **near chance**: `ModernBERT v3` **`49.75%`** (2,169 req.; independent binary acc. `49.93%`) and `Trio` **`49.12%`** (2,168 req.; binary acc. `49.58%`, rejecting both on **1,533** requests). Even the best test-label common threshold reaches only **`50.42%`**—text matching does not replace execution verification. [Paper §7](paper/main.pdf#page=6) · [Rematching CSV](agentdecision/frontier/results/transfer_match.csv)

---

<a name="extension-to-tool-selection-under-outages"></a>

## Extension: tool selection under outages

*Separate study in [`discovery/`](discovery/) measuring **joint retrieval coverage**, not AgentDecision judge accuracy.*

Voting retrieval modules can displace needed evidence—in **28,971 / 588,000** checks (affecting `1,586 / 2,100` questions), a 3-module subset succeeds where its 4-module superset fails, so monotonicity subset checks do not apply here. On **2,100 independent multi-hop questions** (HotpotQA, 2WikiMultiHopQA, MuSiQue; 700 each), selecting 4 of 8 modules by **shared evidence** raises joint 5-run outage survival over maximin from **`69.24% → 70.24%`** (**+21 net questions**, **16 of 21 on MuSiQue**; 95% CI `[+0.48, +1.57]`), trading off **−3.86 pp** normal coverage (`77.52% → 73.67%`) and lower mean single-removal coverage (where **Mean** leads at `76.01%`). [Paper §8](paper/main.pdf#page=7) · [Quick start](discovery/#quick-start) · [Scores](discovery/results/scores.csv)

---

<a name="run-the-judge"></a>

## Run the judge

<a name="which-local-model-should-i-use"></a>

The API takes a task (`task`) and a list of skills (`skills`). The default below serves the curated encoder. [Duo and Trio](agentdecision/frontier/#serve-duo-or-trio) require additional Qwen weights and BF16-capable CUDA.

From the repository root (skip download if the v2 base is already extracted):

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

The [reference label](agentdecision/data/squares.py#L5-L10) is `true`. Swap the first skill to `Display a load's planned route.` for `false`, or change the task to `Find the hazardous cargo load moving this week and show its route plan.` to reverse both labels. *(Reference labels shown; API call not run here.)*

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

**Limits at a glance:** Reference labels ≠ guaranteed execution · Dev labels informed checkpoint selection & synthetic diagnostics (ensemble continuation seed `291`, mixed replay seed `702`; lexical shortcuts remain) · Subset checks off by default; local and remote timings are not directly comparable.

[Frontier code & reproduction](agentdecision/frontier/) · [Tool routing](discovery/#quick-start) · [Earlier tag-based training](agentdecision/curriculum/) · [Paper & sources](paper/) · [Agent reuse study](agentselect/)
