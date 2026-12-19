# Can these agents finish the task?

**New** · [Use the text-only ModernBERT or MiniLM judge](generalist/) for unfamiliar teams and free-form English skills. This page describes the earlier catalog-based model.

Given an English task and the union of a team's skills, the service returns one JSON boolean. A team that can search flights and book hotels may still lack the ability to **book a flight**. This model estimates whether at least one required operation is missing before an orchestrator spends money running the team.

[Model files](model/) · [Per-request results](results/) · [Exact Go prompt](go.py) · [Repository](../README.md)

## How well does it work?

The catalog model classified **436 of 512 decisions** correctly. It got both alternatives right on **183 of 256 tasks**, compared with 132 for Gemini Decision 1 and 119 for Gemini Decision 2. Each request contained only one candidate team.

| Model | Accuracy | Yes F1 | Both correct | Median | p95 |
|---|---:|---:|---:|---:|---:|
| **Local catalog model** | **85.16%** | **85.10%** | **71.48%** | **10.76 ms** | **15.31 ms** |
| Gemini Decision 1 | 75.20% | 73.81% | 51.56% | 592.26 ms | 1,061.05 ms |
| Gemini Decision 2 | 72.07% | 68.43% | 46.48% | 553.09 ms | 1,102.83 ms |

The local model has supervised in-domain experience. Go receives the same task and skill strings plus a fixed zero-shot predicate. We sampled 256 test tasks in deterministic hash order after screening for potentially sensitive patterns. Each has one positive and one negative. We also sent 64 disjoint validation pairs. Go uses a 0.5 threshold above. Accuracy-tuned thresholds on those validation pairs give 74.80% and 73.05% test accuracy respectively. The local threshold uses the full validation split. The [metrics file](results/metrics.csv) includes both settings and 95% intervals from 5,000 paired task bootstraps. The accuracy advantage over default Gemini Decision 1 is 9.96 percentage points (95% interval 6.05 to 13.67).

Latency includes serialization and response parsing, one outstanding request per model over persistent connections. Local measurements include HTTP on loopback and CPU inference, while Go includes remote HTTPS and network time. The validation calls precede test timing. We verified every local test response against offline predictions. [The original direct probes](results/probes.csv) returned HTTP 403 RegionError for Jev and GPT-6 Luna Decision. The [later proxy-based comparison](generalist/README.md) includes both Jev versions and GPT-6 Luna Decision on the text-only benchmark.

### Where it fails

- **Similar skills.** On 116 pairs with a deliberate same-provider swap, local accuracy was 78.02%. It was 91.07% on the remaining 140 pairs.
- **Unfamiliar teams.** On 87 pairs whose recorded profile was absent from reference memory, local accuracy fell to 68.97%. Gemini Decision 1 reached 75.29% and Gemini Decision 2 reached 71.26%. Profiles may still occur in classifier training.
- **Free text.** Disabling the catalog and using only frozen text embeddings and lexical features gave 70.31% accuracy and 73.88% F1 on the same 512 decisions. This is a batched ablation. Dynamic quantization can change individual scores when encoding one request at a time.
- **Full local test.** Across all 7,094 decisions the catalog model achieved 85.99% accuracy and 85.92% F1. The text-only branch achieved 71.67% and 74.42%. Go was evaluated only on the shared subset.


## Run on CPU

From the repository root, install the locked dependencies and start one worker. The model loads from this checkout. No API key, GPU or raw dataset is required for inference.

```bash
uv sync --locked
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --locked uvicorn decision.service:app --host 127.0.0.1 --port 8876
```

```bash
curl -sS http://127.0.0.1:8876/decide -H 'Content-Type: application/json' \
  -d '{"task":"Find nearby restaurants and send them by email.","skills":["Search restaurants by city","Send email"]}'
```

Pass one flat list of up to 32 skill descriptions across all agents. Order and duplicates are ignored. Empty teams return `false` under the assumption that tasks require external tools. An invalid request returns HTTP 422. Keep this unauthenticated service on a trusted interface.

**Catalog path.** Use AgentSelect identifiers such as `<<Crypto Update Live&&GET latest news on Cryptocurrency>>` or the exact skill descriptions found under `names` in [catalog.npz](model/catalog.npz). The model retrieves 128 similar reference tasks, estimates individual skill contributions by local ridge regression over 48 neighbors, and measures which task terms strongly predict absent skills. It pools these signals across the team.

**Free-text path.** When any skill is unrecognized, a separate classifier uses a [frozen MiniLM encoder](../discovery/runtime/NOTICE) to align task clauses to skill descriptions. It measures both the weakest clause coverage and the strongest matches. This path has no catalog lookup. Short or ambiguous descriptions, long requests truncated by the 80-token encoder and languages other than English may reduce reliability.

Both branches train three small neural classifiers with hidden widths 128 and 48. For each positive and negative logit pair, training minimizes binary cross-entropy plus half the logistic ranking loss on their difference. Each seed retains the epoch with lowest validation cross-entropy. The mean logit is thresholded for validation accuracy. Inference never receives the paired alternative.

## What the labels mean

[AgentSelect Part II](../agentselect/README.md) records a toolkit associated with a task. We assume the recorded tools are required, that agents can pass outputs freely, and that permissions and inputs are valid. A positive includes all recorded tools. Its negative replaces one with a different tool, often another endpoint from the same provider. Both sides sometimes receive the same extra distractor. Each pair has identical size.

These labels measure **coverage of a recorded toolkit**. An alternative implementation may work, or the recorded set may contain a redundant tool. There is no live execution, dependency check or guarantee of successful completion. Use this as a screening signal and verify high-impact decisions independently.

We keep the initial request before `Begin!`, remove dialogue continuations, and deduplicate by normalized English letters. A salted hash splits tasks before pairing. The reference index contains 51,487 tasks, the classifier trains on 12,687 pairs, validation uses 3,614 pairs and the test split contains 3,547 pairs. Skills, profiles and related paraphrases can recur across splits. Only reference tasks supply the historical index. The public skill catalog is available throughout.

## Reproduce

Run these commands from the repository root. The [download script](../agentselect/scripts/fetch.sh) verifies the public dataset. The training environment reuses the repository's uv project with PyTorch. The serving environment uses NumPy.

```bash
bash agentselect/scripts/fetch.sh
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --locked python -m decision.data
uv run --locked python -m decision.features
uv run --locked python -m decision.text
uv run --locked --project discovery/training python -m decision.train
uv run --locked --project discovery/training python -m decision.train --text
uv run --locked python -m unittest decision.test_decision
# With the HTTP service running in a separate terminal
uv run --locked python -m decision.evaluate --local
uv run --locked python -m decision.evaluate
```

The report reuses the saved Go responses. To probe current availability, set `OPENCODE_API_KEY` privately and run `uv run --locked python -m decision.go`. The optional `--bench` flag sends task and skill text to Go, consumes quota and resumes from existing JSONL files. For a fresh experiment, archive those files first. Never combine runs made with different data or prompts.
