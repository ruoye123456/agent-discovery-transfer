# Local skill sufficiency models

[Unified paper](../../paper/main.pdf) · [Training variants](results/development.csv) · [Evaluation](results/scores.csv) · [Sector folds](results/folds.csv) · [Deletion study](results/closure.csv)

A request and one panel go in. The service returns a JSON boolean. Offline scores are stored for research only. No endpoint needs a teacher, task history or retrieval index.

## Serve Duo or Trio

Run from the repository root with uv, curl and a BF16-capable CUDA GPU. The [CPU-compatible encoder](../../#run-the-judge) is also a standalone option. Skip downloading bases you already have. The pinned [Qwen reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) and [4B instruction model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) have separate terms. Only the learned updates and readouts are included here.

```bash
uv sync --locked --project decision/generalist
py=decision/generalist/.venv/bin/python
sha256sum -c agentdecision/frontier/artifacts/SHA256SUMS
bash decision/generalist/download.sh modern
"$py" -m agentdecision.frontier.export
"$py" -m agentdecision.frontier.fetch small
"$py" -m agentdecision.frontier.fetch large  # omit for Duo
FRONTIER_MODEL=trio "$py" -m uvicorn agentdecision.frontier.service:app --host 127.0.0.1 --port 8894
```

Set `FRONTIER_MODEL=duo` for the two smaller models. [Example request](../../#run-the-judge). Set `CUDA_GRAPH=0` to disable graph capture. `CPU_EMBED=1` keeps the frozen 4B embedding table on the host. `CLOSURE=1` also checks all two-skill subsets of a rejected three-skill team. It can turn false rejections into correct decisions or propagate false approvals. We support only this specific size transition. No subset expansion is performed on larger panels.

Use one worker per GPU. Validate inputs and add authentication and rate limits before exposing the API. The service accepts up to 32 skills, 1–1,200 characters each, and a 1–2,400 character task. Empty teams return false. Encoder sequences may truncate at 224 tokens. Qwen inputs over 512 tokens and reserved chat delimiters raise HTTP 422. We evaluated English, balanced labels and mostly short inputs. Check calibration, numerical drift and task-specific error costs before production use.

## Recreate the tables without a GPU

The [predictions](predictions/) contain per-panel logits in negative, positive order, individual Jev decisions and the separate control run. Raw text from external benchmarks stays outside the repository. The comparison includes 1,436 action decisions and 700 sampled public decisions. The additional 120 full teams and 120 negative controls are scored separately.

```bash
uv sync --locked
uv run --locked python -m unittest agentdecision.frontier.test_release
uv run --locked python -m agentdecision.frontier.combine
for step in report deletion closure figures; do
  uv run --locked python -m agentdecision.frontier.evaluation.$step
done
```

[Development](results/development.csv) reports threshold selection on 400 pairs for individual models. [Fusion](combine.py) holds out two of the ten development sectors at a time, fitting only the final logistic regression. Each underlying model already used the development partition. The final weights use all development pairs. No test logits or Jev labels are features of this fit. [Macro intervals](results/macro.csv) express differences from Jev as fractions. Shared sectors are resampled together for NearAction and CrossAction. The two earlier Jev files live in [the generalist archive](../../decision/generalist/results/).

## Retrain and validate

First follow the [benchmark preparation instructions](../#data-sources), including the prepare step. The committed [samples](samples/) freeze the synthetic outputs. [Synthesis scripts](synthesis/) document the prompts and filtering. Regenerating text is optional, incurs API charges and changes the training set. The retained examples have heuristic checks and sampled inspection. Similar wording, common skills and undetected ambiguity can recur.

```bash
uv run --locked python -m agentdecision.frontier.synthesis.clean
uv run --locked python -m agentdecision.frontier.evaluation.check
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
py=decision/generalist/.venv/bin/python
for m in modern-clean small-clean large-clean; do
  CPU_EMBED=1 "$py" -m agentdecision.frontier.run "$m"
  CPU_EMBED=1 "$py" -m agentdecision.frontier.run "$m" --control
done
```

The commands overwrite prediction files. Work in a separate checkout for new experiments. Use `--score` to skip training. The runner prefers newly trained weights in `cache/front` over the bundled weights. To publish a new ensemble, copy the corresponding updates into `artifacts`, rerun the table commands, rebuild the merged encoder, refresh checksums and repeat the deployment tests. Run `"$py" -m agentdecision.frontier.evaluation.bench trio` to measure a local service in process.

The raw BCE and weaker-margin experiments use 943 new blocks. The curated branch uses 823 originals and 423 paraphrases. The 4B run samples 550 intact blocks from the resulting mixture including replay. See [training](run.py), [architecture](model.py), [input integrity](evaluation/check.py) and [the earlier Jev-tagged replay experiment](../curriculum/). Jev supplied operation categories in that separate experiment. The released fusion uses reference task labels.

The filenames `blind`, `near`, `cross`, `external` and `challenges` denote Dock, NearAction, CrossAction, earlier sectors and earlier close actions. Dock was inspected during development. Its internal filename does not imply a prospective blind evaluation.

## Controlled changes to the candidate sets

The experiments below use frozen models. Their input panels overlap the original tests and do not count toward the size of AgentDecision. Each step can be rerun from the repository root.

**Within-sector insertion.** [Input construction](evaluation/insertion.py) takes one skill from another block in the same sector. It appends this skill to both candidates for both tasks, preserving the contract labels. [Outcomes](results/insertion.csv) include an additive offset estimated only from the score change on 800 development panels. [Transitions](results/skill_changes.csv) distinguish gained and lost approvals. The separate [routing audit](results/routing_changes.csv) reads executed retrieval masks for every toolkit and deletion. Its changes are expressed in the direction of adding the removed module back.

**Execution rematching.** [Candidate selection](evaluation/rematch.py) reuses the underlying execution judgments. It picks another eligible pair when the original agents differ in platform or by more than 20% in description length relative to the shorter text. [The v3 analysis](results/rematch.csv) includes both single-factor comparisons. [The Trio analysis](results/transfer_match.csv) uses the intersection of tasks that fit both decoder contexts. It includes a separate subset where no encoder truncation occurs. The column `threshold_ceiling` is the maximum empirical accuracy over all common cutoffs, computed only to bound the effect of changing a threshold. No deployment threshold is chosen using those labels.

Regenerate the diagnostic tables and plots offline from the included predictions and routing traces with the root uv environment.

```bash
for step in diagnostics transitions; do
  uv run --locked python -m agentdecision.frontier.evaluation.$step
done
for step in rematch transfer; do
  uv run --locked python -m agentdecision.frontier.evaluation.$step report
done
```

For fresh local inference, first build AgentDecision, download all three bases and export the curated encoder as above. The additional commands below replace the corresponding saved predictions. The archived Jev calls contain input hashes, scores and latencies. They do not require a new paid API call.

```bash
py=decision/generalist/.venv/bin/python
"$py" -m agentdecision.training.export
uv run --locked python -m agentdecision.frontier.evaluation.rematch prepare
"$py" -m agentdecision.frontier.evaluation.rematch infer
"$py" -m agentdecision.frontier.evaluation.lengths
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false CPU_EMBED=1
for m in modern-clean small-clean large-clean; do
  "$py" -m agentdecision.frontier.evaluation.insertion "$m"
  "$py" -m agentdecision.frontier.evaluation.insertion "$m" --dev
  "$py" -m agentdecision.frontier.evaluation.transfer "$m"
done
uv run --locked python -m agentdecision.frontier.evaluation.insertion trio
```

## OpenCode Go comparison

[Scores](results/go_comparison.csv) · [95% paired intervals](results/go_intervals.csv) · [Model IDs and predicate](../../decision/go.py)

The five decision models listed in the [Go model catalog](https://opencode.ai/zen/go/v1/models) during this comparison have archived responses for the same 728 tasks. The three AgentSelect samples contain 256, 192 and 160 disjoint task IDs. The first includes provider names. The other two omit the explicit provider field. The two action sets contain 96 cross-sector and 24 close-action requests. Each task has two candidates. The five-test action average in the paper overlaps this comparison only on the two action sets. The historical AgentSelect split named `blind` is distinct from Dock.

The script uses archived remote decisions, excluding the initial 128 calibration calls for the two Gemini models on the shared split. It aligns all systems by task ID and label, then pools individual decisions. F1 uses the positive class. The intervals resample paired tasks within each split 5,000 times and are unadjusted for multiple comparisons. Remote timings include network overhead. The published local timing measurements use a separate Dock workload.

To regenerate the tables from stored predictions without an API key or GPU, run the following from the repository root.

```bash
uv run --locked python -m agentdecision.frontier.evaluation.go_comparison report
```

To repeat local AgentSelect scoring, first build the [benchmark inputs](../#data-sources), export the curated encoder and fetch the two decoder bases as described above. These commands replace the stored AgentSelect scores. The other two sets reuse the original local logits.

```bash
for m in modern-clean small-clean large-clean; do
  CPU_EMBED=1 decision/generalist/.venv/bin/python -m agentdecision.frontier.evaluation.go_comparison "$m"
done
uv run --locked python -m agentdecision.frontier.evaluation.go_comparison report
```
