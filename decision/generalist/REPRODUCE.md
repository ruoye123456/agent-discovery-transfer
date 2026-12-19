# Training and evaluation

The [main results](results/metrics.csv) and [paired confidence intervals](results/paired.csv) can be recomputed from the tracked JSONL files. No model downloads or Go requests are needed.

```bash
uv run --locked python -m decision.generalist.report
uv run --locked python -m decision.generalist.plot
uv run --locked python -m unittest decision.generalist.test_comparison
```

## Input construction

Run from the repository root. The original downloader checks the AgentSelect archive. Frozen [synthetic operations](atoms.json) and [cross-sector examples](external.json) ship with the repository.

```bash
bash agentselect/scripts/fetch.sh
uv run --locked python -m decision.data
uv run --locked python -m decision.generalist.data
uv run --locked python -m decision.generalist.audit
bash decision/generalist/fetch.sh
uv sync --project decision/generalist --locked
py=decision/generalist/.venv/bin/python
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
for name in mini modern; do
    "$py" -m decision.generalist.inputs "$name"
done
"$py" -m decision.generalist.augment
```

The [first split](../data.py) groups the task before constructing same-size positive and negative teams, optionally adding the same irrelevant skill to both. The [second split](data.py) excludes entire recorded and candidate panels in both normalized text forms. The filtering code uses test panel identities to exclude overlaps. No test scores enter the training loss. The resulting 45,014 training tasks and 1,100 validation tasks are disjoint from 3,547 test tasks. Both the old reference and training pools are eligible for gradient training. No retrieval memory is built.

The full form uses provider, operation and truncated endpoint documentation. The short form drops the explicit provider field and expands camel case. Names embedded in operation text or documentation can remain. The short-form comparisons require at least two annotated skills, distinguishable panels, and nontrivial skill names. A pattern filter excludes likely sensitive strings before remote calls. Individual skills and paraphrases may recur.

## Fine-tuning

We used two RTX 3090 cards for independent runs. These commands also work sequentially on a single CUDA device with enough memory. The base checkpoints are [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) and [MS MARCO MiniLM L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), both Apache 2.0. The [hash manifest](source.sha256) identifies the actual pretrained inputs. The encoder and classifier are updated jointly.

```bash
"$py" -m decision.generalist.train mini
"$py" -m decision.generalist.train joint
"$py" -m decision.generalist.train modern
for name in joint modern; do
    "$py" -m decision.generalist.actions "$name"
    "$py" -m decision.generalist.compose "$name"
    "$py" -m decision.generalist.export "$name-final" "dist/generalist/$name-final"
    bash decision/generalist/package.sh "$name"
done
"$py" -m unittest decision.generalist.test_model
```

For a positive logit $p$ and matched negative logit $n$, the loss is

$$
L=\mathrm{softplus}(-p)+\mathrm{softplus}(n)+0.5\,\mathrm{softplus}(n-p).
$$

The last term favors the complete set within a task. A ranking loss alone is unchanged if both logits shift by the same amount. The first two terms anchor individual decisions for deployment. We used direct supervised gradients because both labels are observed. There is no reinforcement learning or execution reward in this experiment.

1. Train on alternating full and shortened text. ModernBERT ran for one epoch and MiniLM for two. MiniLM continued for three epochs with resampled substitutions and an auxiliary binary relevance loss on skill boundaries, weighted by 0.75. That auxiliary head is discarded at export.
2. Mix 12,000 AgentSelect pairs with 6,000 templated contrasts of verbs, objects and permissions. Add 200 template pairs for validation.
3. Compose 6,000 training pairs from 27 sectors of synthesized operations and mix them with 9,000 AgentSelect pairs. The final validation set combines the 1,100 AgentSelect pairs with 400 combinations drawn from five reserved sectors. [GLM-5.3-Flash](skills.py) generated the operations. The external benchmark uses the same generator with a separate prompt and sector list. Labels are synthetic and may be imperfect.
4. Choose each stage's checkpoint and threshold by validation accuracy. The final ModernBERT checkpoint uses step 450 and threshold −0.10. The compact model uses step 313 and −0.65. Both exports use FP16 weights. Training and online execution need not be bitwise reproducible across hardware.

## Evaluation records

```bash
# Replaces the local predictions and latency columns. Keep a copy for comparison.
for name in joint modern; do
    bash decision/generalist/bench.sh "$name-final" "dist/generalist/$name-final"
done
"$py" -m decision.generalist.report
```

The benchmark warms each HTTP service with 32 validation requests. It records one response per candidate. The API accepts neither a paired alternative nor a target label. On CUDA a static buffer and captured graph eliminate repeated model dispatch. The output is compared with the exported threshold.

- `shared` uses the previous run's Gemini records after skipping its 128 validation requests. The audit verifies equality of the task and skill strings. `blind` uses 192 previously unscored tasks. Error analysis on these data and the diagnostic sets motivated subsequent development.
- `confirm` reserves the next 160 eligible tasks in hash order. It is the primary provider-field-removed comparison. It was excluded from checkpoint selection. `test` is the full local test with provider text and includes these task IDs.
- `challenges` contains 24 written contrasts. `external` contains 96 GLM-generated tasks across 12 sectors. Neither set was used as gradient training data. Both informed development. Neither is a human-adjudicated completion benchmark.
- The `joint`, `joint-actions` and `modern-actions` files are intermediate diagnostics. Only `joint-final` and `modern-final` denote released models.

### Repeat the Go comparisons

The [probe results](results/proxy-probes.csv) are for the two skills in [the email probe](../go.py). The earlier HTTP 403 records in the parent directory describe a different network path. On the new path all three models correctly distinguished sending email from looking up weather.

The following commands consume Go quota and transmit task and skill text to OpenCode. Export `OPENCODE_API_KEY` privately. The client reads `HTTPS_PROXY` and `NO_PROXY` from the environment. It supports an HTTP CONNECT proxy without proxy authentication and verifies TLS for the destination. The API key is sent inside that TLS connection. No proxy address or credential is required to analyze the saved results.

```bash
# Connectivity probe for the five decision models
"$py" -m decision.go
# Resume the three additional models on the five frozen comparison subsets
"$py" -m decision.generalist.compare confirm shared blind external challenges \
  --models jev-1.14 jev-1.16 gpt-6-luna-decision
```

The second command checks the saved task and label order and skips completed requests. Archive the corresponding result files first for a fresh run. Keep all input texts and the prompt unchanged when resuming. To regenerate Gemini results, omit `--models` and `shared`. Gemini's shared sample comes from the [earlier benchmark](../README.md). The unsuffixed Go files in this directory contain the `blind` split. Rerunning [external.py](external.py) or [skills.py](skills.py) invokes a generative API and can change the benchmark or training set.

Each model and split uses a separate persistent connection with one outstanding request. We ran up to 12 streams across the new models and splits. Use `--workers 12` to request that concurrency. The default is three to reduce rate limiting. HTTP 429 responses trigger backoff. Of 4,368 new judgments, 29 required a retry (14 for Jev 1.14 and 15 for Jev 1.16). Only a valid probability is recorded, and the latency field measures the successful attempt without prior failed requests or backoff. The Gemini and local rows use the previously saved measurements. Network routes and concurrency differ, so times are descriptive, not a controlled comparison of accelerator speed.
