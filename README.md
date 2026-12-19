# AgentDecision · Can this team do the job?

[English paper (PDF)](agentdecision/paper/main.pdf) · [Run the judge](agentdecision/#run-the-judge) · [Trained adapter](agentdecision/model/) · [Benchmark and reproduction](agentdecision/) · [All eight models](agentdecision/results/metrics.csv)

A festival organizer asks an agent to **find Saturday’s schedule and post it to the fan group**. The agent can find the schedule and print it. Should a dispatcher accept the job?

Our model returns **false**. Swap the printer for a group-chat publisher and it returns **true**. Ask for a printed copy and both answers reverse. A retrieval score can order the two teams correctly even when a decision system accepts both. We measure each decision separately.

## Follow-up · Training on subtle action differences

[New adapters and training code](agentdecision/curriculum/) · [Results](agentdecision/curriculum/scores.csv) · [Paired intervals](agentdecision/curriculum/gains.csv) · [Paper, Appendix B](agentdecision/paper/main.pdf)

Jev 1.16 categorized 500 pairs of training operations by scope, state change and opposite effects. Those tags changed how often our local model trained on each pair. The original labels supplied supervision. Inference remains fully local.

| Diagnostic accuracy | Original v3 | Uniform replay | Tagged replay | Adaptive replay |
|---|---:|---:|---:|---:|
| Earlier sectors, 192 decisions | 90.10% | 89.06% | **91.15%** | 90.10% |
| Earlier actions, 48 decisions | 72.92% | 79.17% | 79.17% | 79.17% |
| NearAction, 480 additional decisions | 85.00% | 87.29% | 87.29% | **88.75%** |

**Tagged** won on validation. **Adaptive** gained 3.75 points over v3 on NearAction, but its 1.46-point lead over uniform replay has a 95% interval spanning zero. All continuations lost accuracy on the original CrossAction test. We retain v3 as the general default. The following benchmark results refer to v3.

## What improved, and where does it fail?

We trained a ModernBERT judge that reads a request and one set of skill descriptions. It needs no catalog, past requests or remote model at inference. On **12 held-out synthetic sectors**, the fraction of four-decision blocks solved perfectly rose from **57.14% to 81.51%**. The merged model took **3.39 ms median** per request on a warmed RTX 3090, including tokenization and excluding HTTP.

Our benchmark contains **10,881 requests and 21,762 binary decisions**. Each request has one positive and one same-size negative panel. The meaning of a positive varies by source, so we report separate scores. Values below are percentages.

| Evaluation | Decisions | What a Yes means | V2 accuracy | New accuracy | New Yes F1 |
|---|---:|---|---:|---:|---:|
| CrossAction | 476 | Covers the requested synthetic action | 84.45 | **94.75** | 94.78 |
| SGD | 6,080 | Matches the stated service intent | 75.95 | **86.32** | 86.73 |
| BFCL | 2,470 | Covers reference function names | 83.77 | 84.98 | 86.27 |
| AgentSelect | 7,092 | Preserves the reference capabilities | 83.71 | 83.53 | 83.88 |
| ToolRet | 690 | Contains the listed relevant tools | 72.32 | 72.75 | 73.30 |
| LiveMCPBench | 132 | Contains the annotated tools | 57.58 | 55.30 | 47.79 |
| AgentSearchBench | 4,822 | Received a positive execution judgment | 47.41 | **47.86** | 33.39 |

**The hardest problem is predicting execution.** On AgentSearchBench the model misses 1,781 positive examples and falls below a constant classifier’s 50% accuracy. A team can have unadvertised capabilities. A reference workflow can also have valid alternatives. Use the judge for screening and verify consequential operations separately.

![Differences in accuracy with 95% paired bootstrap intervals. The clearest gains are on held-out actions and dialogue intents.](agentdecision/results/change.png)

The last two rows are earlier diagnostics outside this benchmark. On 48 close-action decisions the model improved from 68.75% to 72.92%, just two extra correct answers. Jev 1.16 achieved 97.92% on those examples. [Archived remote comparisons](decision/generalist/results/metrics.csv) and [paired intervals](agentdecision/results/intervals.csv) show how much uncertainty remains.

## What changed in training?

* **Cross the requests and teams.** Each team is correct for one request and wrong for the other. A task-only or team-only shortcut gets exactly half the block right.
* **Train the attention layers.** We updated 811,777 parameters with rank-eight LoRA and a classifier, then merged the update into the existing model. The first curriculum with ordinary binary cross-entropy already reached 92.44% on CrossAction.
* **Test the proposed loss.** With the same LoRA configuration, adding a Brier term and a task–team interaction term gained 0.63 percentage points over binary cross-entropy on CrossAction. The interval includes zero. Five-fold validation by sector also found no consistent improvement from temperature scaling.

[How the data were selected](agentdecision/#data-sources) · [Training and ablations](agentdecision/#training) · [Score your own model](agentdecision/#evaluate-another-model)

---

# Earlier study · Which Tools Can an Agent Afford to Lose?

[中文阅读](discovery/docs/README.zh-CN.md) · [Paper (PDF)](discovery/paper/main.pdf) · [Download the model and API](https://github.com/ruoye123456/agent-discovery-transfer/releases/download/v1.0.0/evidence-router-1.0.0.tar.gz) · [Reproduce the study](discovery/README.md)

[Text-only skill judge](decision/generalist/) · [ModernBERT and MiniLM weights](https://github.com/ruoye123456/agent-discovery-transfer/releases/tag/skill-judge-v2.0.0) · [Go decision model comparisons](decision/generalist/results/metrics.csv) · [Earlier catalog model](decision/)

**Two retrieval agents return the same four passages. If one tool goes offline, which agent still finds everything needed to answer the question?**

We built a router that chooses four of eight local retrieval tools for each English question. It checks what evidence would survive the loss of any one selected tool. On 2,100 held-out questions, this rule kept all the required evidence in all five runs for **21 more questions** than a rule that optimizes the worst individual run. The trade-off was lower accuracy when every tool worked.

## A failure hidden by the first result

One MuSiQue question requires linking Sambas to Indonesia, Indonesia to a joint commission with East Timor, and East Timor to its president. Both toolkits initially find all three supporting passages. When title matching disappears, one toolkit loses the passage that places Sambas in Indonesia. The other uses a tool that searches for question terms still missing from the retrieved text. It recovers that passage on its fourth step.

![Both toolkits start with passages 19, 7, 12 and 18. Without title matching, only shared evidence routing retains passage 7.](discovery/docs/replay-en.svg)

The numbers are passage IDs in retrieval order. The last column counts successes in the normal run and all four single-tool removals. This is the first MuSiQue win in test order. The [paper’s case study](discovery/paper/cases.tex) also examines a loss.

## How the router decides

1. **Try the alternatives.** Eight modules give 70 four-tool combinations. We run each combination normally, then start over four times, disabling a different tool each time. Reusing identical configurations reduces 350 runs to 126.
2. **Find the common evidence.** A question has one annotated set of required passages. All five runs succeed exactly when their intersection contains that set.
3. **Choose before seeing the answer.** A learned passage scorer estimates how likely the required set is to lie inside each intersection. The router chooses the highest-scoring toolkit and returns its five retrieval paths.

![In the MuSiQue example, passages 7, 12 and 19 survive all five runs. Deep Sets supplies weights for three pairs and one triple. Their products sum to the toolkit score.](discovery/docs/overview-en.svg)

**Reading the figure.** Each filled circle marks a retrieved passage. Only 7, 12 and 19 appear in every row. The model considers support sets of two to four passages, so this intersection allows three pairs and one triple. It multiplies the learned weights within each set and adds the four products. At inference time, the router has no labels telling it which passages are required.

**Maximin** scores the weakest run, even if different runs rely on different passages. **Shared evidence** scores only the sets that survive every run.

## What improved, and what it cost

We tested 700 questions each from HotpotQA, 2WikiMultiHopQA and MuSiQue using internal splits of public development data. Every row below uses the **same supervised passage scorer**. Only the toolkit selection rule changes.

| Selection rule | All tools working | Average after one removal | All five runs succeed |
| --- | ---: | ---: | ---: |
| Optimize the nominal run | **79.90%** | 59.30% | 34.19% |
| Maximize the five-run average | 79.48% | **76.01%** | 68.24% |
| Maximin | 77.52% | 74.77% | 69.24% |
| Shared evidence | 73.67% | 72.55% | **70.24%** |

Against Maximin, shared evidence gained 27 questions and lost 6. The net gain was **1.00 percentage point** (paired 95% bootstrap interval 0.48–1.57). Normal success fell by **3.85 points**. MuSiQue accounted for 16 of the 21 net wins. [Full results](discovery/results/scores.csv) · [Paired comparisons](discovery/results/paired.csv)

**Which setting should I use?** If every single-tool outage must be covered, the released service defaults to `robust_weight=1`. If normal performance also matters, `0.5` achieved 80.33% normal and 68.71% joint success in the [weight sweep](discovery/results/tradeoff.csv). The release uses a different checkpoint trained with supervision and REINFORCE. It tied the supervised reference at 70.24% joint success.

## How this relates to other work

These papers study different tasks. The numerical comparisons above come from our controlled experiment. The table below compares what each approach lets a user decide.

| Related research | Question it addresses | What this project adds |
| --- | --- | --- |
| [AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) | Which agent profile matches a request? | We execute candidate configurations and show exactly which evidence each removal loses or recovers. |
| [ToolRobustBench](https://arxiv.org/abs/2608.23635) | Where do perturbations disrupt tool use? | We use removal outcomes to choose a toolkit before an outage occurs. |
| [Scoring a Set, Not Summing Passage Scores](https://arxiv.org/abs/2607.05712) | Which passages are useful together? | We score the passages shared across multiple executions of the same toolkit. |

**Scope.** This works when a directory can simulate local modules over supplied documents. A shared encoder failure is outside the experiment. We measure retrieval of annotated evidence, not final answer accuracy. If different evidence sets can each support a correct answer, the intersection rule can be too strict.

## Run locally

From the repository root, with [uv](https://docs.astral.sh/uv/). The bundled CPU model requires no GPU or API key.

```bash
uv sync --locked
uv run --locked python -m discovery.tests.smoke
uv run --locked uvicorn discovery.inference.api:app --host 127.0.0.1 --port 8000
```

Open [the API docs](http://127.0.0.1:8000/docs) or try the [sample question](discovery/example.json) in another shell.

```bash
curl -fsS http://127.0.0.1:8000/v1/route -H 'Content-Type: application/json' --data-binary @discovery/example.json
```

[Model card](discovery/MODEL_CARD.md) · [Inference code](discovery/inference/) · [Training](discovery/training/) · [Evaluation](discovery/evaluation/) · [Earlier study on agent reuse bias](agentselect/)
