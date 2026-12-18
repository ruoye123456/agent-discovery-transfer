# Can a team do the job from its skill descriptions alone?

[Download weights](https://github.com/ruoye123456/agent-discovery-transfer/releases/tag/skill-judge-v2.0.0) · [Request-level results](results/) · [Accuracy and latency](results/metrics.csv) · [Paired intervals](results/paired.csv) · [Reproduce](REPRODUCE.md)

A travel agent may be able to **look up** a reservation but unable to **cancel** it. A dispatcher needs a decision even when no other team has advertised exactly that combination of skills. The model reads an English task and a set of skill descriptions together and returns a single JSON boolean. There is no historical index, catalog, agent ID lookup or hosted model call at inference.

**Use ModernBERT for accuracy.** MiniLM offers lower latency at a cost in accuracy. Both models can make mistakes on small changes to permissions, verbs and scope. Treat this as a preflight check. A positive prediction does not authorize an operation or prove a team can execute it.

## What improved?

We reserved 160 new AgentSelect tasks for the final comparison, removed the explicit provider field and presented each candidate team in isolation. Each task has a positive and a same-size negative team. No normalized test team occurred in the AgentSelect training or validation pairs. The model may have seen individual skills or similar wording.

| Model | Accuracy | Yes F1 | Both teams correct | Median | p95 |
|---|---:|---:|---:|---:|---:|
| **ModernBERT** | **80.31%** | **80.73%** | **62.50%** | 5.14 ms | 6.18 ms |
| MiniLM | 76.88% | 78.61% | 55.00% | **2.08 ms** | **2.53 ms** |
| Gemini Decision 1 | 72.19% | 70.23% | 46.88% | 589.23 ms | 1,111.44 ms |
| Gemini Decision 2 | 73.44% | 69.53% | 47.50% | 585.31 ms | 1,629.44 ms |

ModernBERT got 257 of 320 decisions right. Compared with Gemini Decision 2 it gained **6.88 percentage points in accuracy** (95% paired bootstrap interval +2.19 to +11.56) and **11.20 points in F1** (+5.82 to +17.08). It missed fewer capable teams (28 vs. 63) but accepted more incomplete teams (35 vs. 22). If a false acceptance is costly, check required actions explicitly.

We resampled whole tasks 10,000 times, keeping the two decisions and all models together. Intervals describe this sample and do not correct for multiple comparisons. Times include serialization, a single HTTP request and parsing. We used a warmed RTX 3090 over loopback for the local models and persistent remote HTTPS for OpenCode Go. Network time contributes to the gap. Both Gemini models received the [same fixed instruction](../go.py) and used their default 0.5 decision boundary.

## Does it transfer to other tasks?

Each cell shows **accuracy / positive F1** in percent. The first two rows and the final comparison above are disjoint subsets of the full AgentSelect test by task ID. They must not be added to the full test count.

| Evaluation | Decisions | ModernBERT | MiniLM | Gemini 1 | Gemini 2 |
|---|---:|---:|---:|---:|---:|
| Original shared sample with provider text | 512 | **82.62 / 82.45** | 76.95 / 78.85 | 75.20 / 73.81 | 72.07 / 68.43 |
| Initial sample without provider fields | 384 | **81.77 / 82.14** | 76.82 / 78.45 | 72.92 / 70.11 | 73.96 / 70.24 |
| Full AgentSelect test with provider text | 7,094 | **83.66 / 83.96** | 78.76 / 80.38 | — | — |
| [Cross-sector generated tasks](external.json) | 192 | 86.46 / 85.71 | 75.52 / 76.38 | **95.83 / 95.70** | 93.75 / 93.41 |
| [Closely related operations](challenges.tsv) | 48 | 68.75 / 63.41 | 62.50 / 62.50 | **97.92 / 97.87** | 95.83 / 95.65 |

**The advantage is specific to AgentSelect.** The prior text-only classifier scored 70.31 / 73.88 on the same 512 decisions. Its history-based variant scored 85.16 / 85.10 with access to recurring team profiles. This study excludes those profiles and uses no retrieval. On 12 new sectors and a small set of hand-written action contrasts, Gemini still leads. Errors on these diagnostic sets motivated further training. They are exploratory results, not prospective estimates.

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
