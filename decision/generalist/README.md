# Can a team do the job from its skill descriptions alone?

**Latest study** · [AgentDecision benchmark, v3 adapter and paper](../../agentdecision/) · [Direct comparison with the v2 checkpoints below](../../agentdecision/results/metrics.csv)

[Download weights](https://github.com/ruoye123456/agent-discovery-transfer/releases/tag/skill-judge-v2.0.0) · [Request-level results](results/) · [Accuracy and latency](results/metrics.csv) · [Paired intervals](results/paired.csv) · [Reproduce](REPRODUCE.md)

A travel agent may be able to **look up** a reservation but unable to **cancel** it. A dispatcher needs a decision even when no other team has advertised exactly that combination of skills. The model reads an English task and a set of skill descriptions together and returns a single JSON boolean. There is no historical index, catalog, agent ID lookup or hosted model call at inference.

**Use ModernBERT for accuracy.** MiniLM offers lower latency at a cost in accuracy. Both models can make mistakes on small changes to permissions, verbs and scope. Treat this as a preflight check. A positive prediction does not authorize an operation or prove a team can execute it.

## What improved?

We reserved 160 new AgentSelect tasks for the final comparison, removed the explicit provider field and presented each candidate team in isolation. Each task has a positive and a same-size negative team. No normalized test team occurred in the AgentSelect training or validation pairs. The model may have seen individual skills or similar wording.

| Model | Accuracy | Yes F1 | Both teams correct | Median | p95 |
|---|---:|---:|---:|---:|---:|
| **ModernBERT** | **80.31%** | **80.73%** | **62.50%** | 5.14 ms | 6.18 ms |
| MiniLM | 76.88% | 78.61% | 55.00% | **2.08 ms** | **2.53 ms** |
| Jev 1.14 | 71.88% | 66.67% | 43.75% | 390.13 ms | 531.94 ms |
| Jev 1.16 | 73.13% | 72.61% | 48.13% | 383.78 ms | 523.31 ms |
| GPT-6 Luna Decision | 69.69% | 65.23% | 39.38% | 467.27 ms | 647.46 ms |
| Gemini Decision 1 | 72.19% | 70.23% | 46.88% | 589.23 ms | 1,111.44 ms |
| Gemini Decision 2 | 73.44% | 69.53% | 47.50% | 585.31 ms | 1,629.44 ms |

ModernBERT correctly judged 257 of 320 candidates. Gemini Decision 2 had the highest Go accuracy at 73.44%. Jev 1.16 had the highest Go F1 at 72.61%. ModernBERT outscored Jev 1.16 by **7.19 percentage points in accuracy** (95% paired interval +2.50 to +11.88) and **8.12 points in F1** (+2.92 to +13.44). The [counts of false positives and negatives](results/metrics.csv) matter if a mistaken approval is expensive. Jev 1.14 accepted only 20 incomplete teams but rejected 70 capable ones. ModernBERT made 35 and 28 of those errors, respectively.

![ModernBERT outscored all five Go models on the confirmation set. All five had higher point estimates on the cross-sector sample.](results/accuracy-gaps.svg)

We resampled 160 whole tasks for the left panel and 96 for the right, keeping both candidates and every model together. Intervals are unadjusted for multiple comparisons. Times measure successful attempts including serialization, transport and parsing. Local models used a warmed RTX 3090 over loopback. The Gemini results are from the original run. Jev and GPT-6 Luna used persistent HTTPS via the configured proxy, with [rate-limit retries and concurrent streams](REPRODUCE.md#repeat-the-go-comparisons). Network conditions differ. All Go models received the [same fixed instruction](../go.py) and used a 0.5 decision threshold.

## Does it transfer to other tasks?

Each cell gives **accuracy / positive F1** in percent. Bold marks the highest observed accuracy per column. Shared (512 decisions), blind (384) and confirmation (320, above) use disjoint task IDs from the same full AgentSelect test (7,094). Shared includes provider names. Blind and confirmation omit the explicit provider field. The last two columns use [generated tasks from 12 sectors](external.json) (192) and [hand-written action contrasts](challenges.tsv) (48).

| Model | Shared | Blind | Full test | Cross-sector | Action contrasts |
|---|---:|---:|---:|---:|---:|
| ModernBERT | **82.62 / 82.45** | **81.77 / 82.14** | **83.66 / 83.96** | 86.46 / 85.71 | 68.75 / 63.41 |
| MiniLM | 76.95 / 78.85 | 76.82 / 78.45 | 78.76 / 80.38 | 75.52 / 76.38 | 62.50 / 62.50 |
| Jev 1.14 | 69.53 / 66.23 | 71.09 / 65.63 | — | **96.35 / 96.30** | 95.83 / 95.83 |
| Jev 1.16 | 73.24 / 73.08 | 72.66 / 71.23 | — | 94.79 / 94.57 | **97.92 / 97.87** |
| GPT-6 Luna Decision | 69.14 / 67.36 | 67.19 / 62.28 | — | 90.10 / 89.02 | 91.67 / 91.30 |
| Gemini Decision 1 | 75.20 / 73.81 | 72.92 / 70.11 | — | 95.83 / 95.70 | **97.92 / 97.87** |
| Gemini Decision 2 | 72.07 / 68.43 | 73.96 / 70.24 | — | 93.75 / 93.41 | 95.83 / 95.65 |

**The ranking changes outside AgentSelect.** Jev 1.14 correctly classified 185 of 192 cross-sector candidates. On the small action contrasts, Jev 1.16 and Gemini Decision 1 each classified 47 of 48 correctly. These diagnostic tasks informed development, so they are exploratory results. The earlier text-only classifier scored 70.31 / 73.88 on the shared sample. Its history-based variant scored 85.16 / 85.10 with access to recurring team profiles. This study excludes those profiles and uses no retrieval.

AgentSelect supplies recorded toolkits, not execution traces proving sufficiency. We treat the recorded set as required. A substitute may work in reality and an annotated skill may be redundant. The generated tasks also have synthetic labels. No results here measure actual task completion, non-English reliability or generalization to all unseen skills.

## Run the HTTP service

From the repository root on Linux, use Python 3.11 through uv. The download helper assembles and verifies the weights before extraction. The service runs offline after setup.

```bash
uv sync --project decision/generalist --locked
bash decision/generalist/download.sh modern
OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false uv run --project decision/generalist --locked \
  uvicorn decision.generalist.service:app --host 127.0.0.1 --port 8894
```

```bash
curl -sS http://127.0.0.1:8894/decide -H 'Content-Type: application/json' \
  -d '{"task":"Find nearby restaurants and send them by email.","skills":["Find local restaurants","Send email"]}'
```

The ModernBERT CPU smoke test returned `true` for that team and `false` when the second skill was replaced by `List email addresses`. The compact model accepted both. To use MiniLM, run `bash decision/generalist/download.sh joint` and set `SKILL_MODEL=dist/generalist/joint-final` when starting the server.

- Supply the union of up to 32 skills. Exact duplicates and input order are ignored. Empty teams return `false` because the task is assumed to need a tool.
- The encoder allocates 224 tokens, including up to 96 for the task and one boundary per skill. Long inputs are truncated. With many skills only a few tokens can survive per skill. The training distribution primarily contains small teams.
- One worker uses FP16 and CUDA graph replay on GPU, with a lock around the shared input buffer. Set `CUDA_GRAPH=0` for eager execution. Without CUDA the model uses FP32 on CPU. Numerical differences can flip predictions near the threshold.
- There is no authentication. Keep the endpoint private. It assumes agents can share their outputs and ignores identity, budgets, permissions outside the text, and intermediate format compatibility.
