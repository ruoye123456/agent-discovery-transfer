# Which Tools Can an Agent Afford to Lose?

[English paper](paper/main.pdf) · [Standalone service](https://github.com/ruoye123456/agent-discovery-transfer/releases/download/v1.0.0/evidence-router-1.0.0.tar.gz) · [Trained head and CPU encoder](runtime/) · [Test outcomes](results/scores.csv) · [Model card](MODEL_CARD.md)

[Research overview](../README.md) · [中文研究介绍](docs/README.zh-CN.md) · [Quick start](#quick-start) · [Reproduction](#reproduction)

## Why check five retrieval paths?

A toolkit can find every required passage while all its tools work, yet lose a crucial link when one tool goes offline. We choose four of eight retrieval modules for a supplied English question and passage pool. We run the toolkit once normally and four more times with a different module removed. The router scores the evidence retained in **all five paths**.

![Filled circles mark retrieved passages. The three passages shared by all five runs yield three possible pairs and one triple for the default routing score.](docs/overview-en.svg)

With the same supervised scorer, ranking by shared evidence improved joint success from **69.24% to 70.24%** over maximizing the weakest individual run. Normal success fell from 77.52% to 73.67%. The released hybrid model lets callers adjust that trade-off with `robust_weight`. See the [weight sweep](results/tradeoff.csv) and [comparison with related work](../README.md#how-this-relates-to-other-work).

## Source layout

| Folder | Purpose |
| --- | --- |
| [inference](inference/) | Retrieval engine, encoder, scoring, router and FastAPI |
| [experiments](experiments/) | Dataset preparation and intervention execution |
| [training](training/) | GPU training code and Python 3.11 environment |
| [evaluation](evaluation/) | Checkpoint selection, metrics, plots and replays |
| [tests](tests/) | Smoke tests, service parity and PDF verification |
| [scripts](scripts/) | Data fetching, training and packaging commands |
| [deploy](deploy/) | Standalone package dependencies and Dockerfile |

## Quick start

Run these commands from the repository root with uv. No training, API key or dataset download is needed for serving.

```bash
uv sync --locked
uv run --locked python -m discovery.tests.smoke
uv run --locked uvicorn discovery.inference.api:app --host 127.0.0.1 --port 8000 --limit-concurrency 16
```

In a second shell run

```bash
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/v1/route -H 'Content-Type: application/json' --data-binary @discovery/example.json
```

The example is fictional. For a fresh build, read [the standalone package instructions](deploy/README.md) for response semantics, limits and gateway controls. For the original v1.0.0 release follow the README shipped in its archive. The Dockerfile expects the extracted archive as its build context. The uv service has been tested directly. A Docker build has not been validated.

## Reproduction

All commands use paths relative to the repository root. To regenerate the main test tables with saved execution masks and selected actions only, run the following.

```bash
uv run --locked python -m discovery.evaluation.report
uv run --locked python -m discovery.tests.verify
```

To reproduce from raw data, run the following in a clean clone. Training overwrites model files and evaluation updates the runtime head. Use a CUDA-enabled machine or leave the training code to fall back to CPU. The training environment is separate from serving and uses uv with Python 3.11 and PyTorch 2.15.0. The training lock uses the Tsinghua PyPI mirror. Set CUDA_VISIBLE_DEVICES to an available GPU before training. QA_WORKERS sets the number of CPU processes in data preparation.

```bash
bash discovery/scripts/prepare.sh
bash discovery/scripts/train.sh
for job in evaluation.evaluate evaluation.report evaluation.tradeoff evaluation.replay tests.audit tests.smoke; do
  uv run --locked python -m "discovery.$job"
done
tectonic discovery/paper/main.tex
uv run --locked python -m discovery.tests.verify
bash discovery/scripts/package.sh
```

Data are fetched from pinned revisions of [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [2WikiMultiHopQA](https://huggingface.co/datasets/voidful/2WikiMultihopQA) and [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue). Refer to upstream terms before reuse. The [encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is bundled with its [notice](runtime/NOTICE). Raw examples remain outside Git. Each corpus contributes 1,100 fit, 300 validation and 700 test requests, all drawn from public development partitions. These are custom splits. See [split IDs](results/split.csv), [data hashes](research/data.sha256), [plan](research/plan.md) and [findings](research/findings.md).

## Result formats

- Each corpus NPZ stores support bitmasks in gold, returned document masks in states and ordered passages in path. Tool bit positions follow TOOLS in engine.py. State column m corresponds to tool mask m, with zero reserved for the empty set. Path column m-1 corresponds to nonempty mask m. Document bits use hash-sorted positions from run.py. Each row of an actions file identifies a test question and each array indexes the 70 lexicographic combinations in SETS.
- [Paired intervals](results/paired.csv) stratify by dataset. [Deletion counts](results/deletions.csv) distinguish lost from rescued successes. [Trade-off sweep](results/tradeoff.csv) varies the objective weight on the released head. Release uses a hybrid checkpoint selected on validation data. The mean and minimum controls use the same supervised head as Shared.
- [Training traces](model/validation.csv) record validation metrics every two epochs. The without-* directories contain transfer runs trained and selected with the named corpus excluded. The reward is computed from actual retrieval and annotation membership. No text generator judges correctness.
