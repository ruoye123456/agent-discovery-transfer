# When Agent History Misleads
### Estimating Reuse Bias in Toolkit Discovery

[English paper (PDF)](paper/main.pdf) · [Results](results/rerank.csv) · [Paired comparisons](results/contrasts.csv) · [ARIS record](research/findings.md)

[Back to the main study](../README.md) · [Reproduction](#reproduction)

## Why history can hurt discovery

A directory has often recommended an agent that combines weather lookup and calendar updates. A user now asks for a forecast by text message. Both tools may be familiar, yet the weather-and-messaging combination has no past requests. How much weight should the directory give to its history?

[AgentSelect](https://proceedings.mlr.press/v306/shi26ac.html) connects requests to capability profiles. We use its toolkit-only catalog to study what happens when the share of requests for unfamiliar profiles changes. We estimate that change from how often the best text match has a history, then adjust the ranking without seeing the new batch’s labels.

## What changed at rank one?

We held out whole profiles from training and calibration. Hit@1 measures how often the first recommendation matches the recorded toolkit.

| Test partition | Requests | Before correction | After correction | Gain |
| --- | ---: | ---: | ---: | ---: |
| Profile holdout I | 15,500 | 33.87% | 47.43% | +13.55 points |
| Profile holdout II | 14,724 | 36.25% | 49.08% | +12.82 points |

Gains use unrounded counts. On ordinary mixed splits the same correction changed Hit@1 by less than 0.12 points. The benefit was concentrated in the setting where unfamiliar profiles dominated.

These results measure agreement with recorded labels. The [follow-up study](../discovery/) runs local retrieval agents and checks what happens when a tool fails.

## Reproduction

Run commands from the repository root. See [retrieval](retrieval/), [data generation](data/), [analysis](analysis/), [tests](tests/) and [scripts](scripts/).

Linux, uv, curl, unzip and a CPU suffice for the numerical study. We used Python 3.13. Sparse NumPy/SciPy operations and scikit-learn run without PyTorch, GPU drivers or model checkpoints. All API-generated artifacts needed for reproduction are committed. No API key is needed for the commands below.

```bash
git clone https://github.com/ruoye123456/agent-discovery-transfer.git
cd agent-discovery-transfer
bash agentselect/scripts/reproduce.sh
tectonic agentselect/paper/main.tex
```

The script syncs the uv lockfile, downloads and verifies the public data, generates features, fits models, evaluates all partitions and runs checks. Tectonic 0.15 builds the document with the [CVPR 2026 kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f). On systems without Times New Roman the XeTeX source requests TeX Gyre Termes. The traditional pdfLaTeX and BibTeX workflow is also supported by the source.

For a quick check without either raw dataset, regenerate the tables, plots and contrast intervals from stored ranks.

```bash
uv sync --locked
for job in analyze sensitivity report stress proxy; do uv run --locked python -m "agentselect.analysis.$job"; done
```

## Data and outputs

- [AgentSelect](https://github.com/Ancientshi/AgentSelect) provides the [cleaned release](https://drive.google.com/file/d/1YyuE6GLp_p73PGE5emAmPrnpSrRVlpxi/view) and the [MuleRun files](https://github.com/Ancientshi/AgentSelect/tree/dca236cc58277f325fe7b4626a24cd142919e34e/other/MuleRun_Section9.1). The download script checks archive and file digests. Changed source data require a new audit. Raw benchmark data are excluded.
- experiment.py implements the full-catalog controls. Results and validation grids live in results and results/replication. Overlap and Discount mean Plain and Weighted. Ranks above ten are censored to 11 in ranks.npz.
- local.py implements candidate selection and batched sparse local ridge attribution. blocked.py reserves target profiles and purges overlapping text. mule.py constructs agent-disjoint folds on the external catalog.
- learn.py trains matched rerankers. adapt.py estimates priors, corrects scores and runs controlled shifts. source, replicationsource, blocked, confirmblocked and mule NPZ files store evaluated IDs, target indices and method ranks. Value 65 denotes a missed pool. Priors are batch estimates fixed during profile bootstrap resampling. The [stress tests](results/mixtures.csv) report variation across overlapping samples.
- Optional regeneration of [rewrites](results/rewrites.json) and external dense ranks uses rewrite.py and dense.py with OPENCODE_API_KEY set privately. Both use OpenCode Go. To create a new sample use a separate checkout and move the saved rewrites and cached embedding batches aside first. Regeneration consumes service quota and may change results. The original model calls used GLM-5.3-Flash and text-embedding-3-small. Generated requests have no human equivalence labels.
- The study used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) with Codex. See the [initial plan](research/EXPERIMENT_PLAN.md), [follow-up decisions](research/EXTENSION.md) and [evidence audit](research/evidence.json).
