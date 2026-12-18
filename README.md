# Agent discovery under tool failures

**[New paper PDF](discovery/paper/main.pdf)** · **[Download the CPU model and API](https://github.com/ruoye123456/agent-discovery-transfer/releases/download/v1.0.0/evidence-router-1.0.0.tar.gz)** · [Code and reproduction](discovery/README.md) · [Test results](discovery/results/scores.csv)

The new study trains and evaluates a router for eight executable retrieval modules. It compares supervised learning, REINFORCE and hybrid training on 6,300 questions. The release contains the trained head, local ONNX encoder, tokenizer and a self-contained HTTP service. It works on a supplied passage pool. The earlier AgentSelect research is retained below.

---

# When Agent History Misleads
### Estimating Reuse Bias in Toolkit Discovery

[English paper (PDF)](paper/main.pdf) · [Results](results/rerank.csv) · [Paired comparisons](results/contrasts.csv) · [ARIS record](research/findings.md)

A directory learns to reuse familiar agents. What happens when fewer users want those agents? This project uses the history membership of text retrieval winners to estimate a change in demand from an unlabeled batch. It separates this effect from the contribution of individual tools with a matched local regression experiment.

On the first profile-disjoint AgentSelect holdout, prior correction raises Hit@1 from 33.87% to 47.43%. The adjusted pooled model reaches 47.36%. In the second holdout, the same correction raises Hit@1 from 36.25% to 49.08%. The main gain comes from correcting the reuse preference. These are custom retrieval experiments on recorded toolkit labels. No execution success or conference acceptance is implied.

## Reproduction

Linux, uv, curl, unzip and a CPU suffice for the numerical study. We used Python 3.13. Sparse NumPy/SciPy operations and scikit-learn run without PyTorch, GPU drivers or model checkpoints. All API-generated artifacts needed for reproduction are committed. No API key is needed for the commands below.

```bash
git clone https://github.com/ruoye123456/agent-discovery-transfer.git
cd agent-discovery-transfer
bash reproduce.sh
tectonic paper/main.tex
```

The script syncs the uv lockfile, downloads and verifies the public data, generates features, fits models, evaluates all partitions and runs checks. Tectonic 0.15 builds the document with the [CVPR 2026 kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f). On systems without Times New Roman the XeTeX source requests TeX Gyre Termes. The traditional pdfLaTeX and BibTeX workflow is also supported by the source.

For a quick check without either raw dataset, regenerate the tables, plots and contrast intervals from stored ranks.

```bash
uv sync --locked
for job in analyze sensitivity report stress proxy; do uv run --locked python "$job.py"; done
```

## Data and outputs

- [AgentSelect](https://github.com/Ancientshi/AgentSelect) provides the [cleaned release](https://drive.google.com/file/d/1YyuE6GLp_p73PGE5emAmPrnpSrRVlpxi/view) and the [MuleRun files](https://github.com/Ancientshi/AgentSelect/tree/dca236cc58277f325fe7b4626a24cd142919e34e/other/MuleRun_Section9.1). The download script checks archive and file digests. Changed source data require a new audit. Raw benchmark data are excluded.
- experiment.py implements the full-catalog controls. Results and validation grids live in results and results/replication. Overlap and Discount mean Plain and Weighted. Ranks above ten are censored to 11 in ranks.npz.
- local.py implements candidate selection and batched sparse local ridge attribution. blocked.py reserves target profiles and purges overlapping text. mule.py constructs agent-disjoint folds on the external catalog.
- learn.py trains matched rerankers. adapt.py estimates priors, corrects scores and runs controlled shifts. source, replicationsource, blocked, confirmblocked and mule NPZ files store evaluated IDs, target indices and method ranks. Value 65 denotes a missed pool. Priors are batch estimates fixed during profile bootstrap resampling. The [stress tests](results/mixtures.csv) report variation across overlapping samples.
- Optional regeneration of [rewrites](results/rewrites.json) and external dense ranks uses rewrite.py and dense.py with OPENCODE_API_KEY set privately. Both use OpenCode Go. To create a new sample use a separate checkout and move the saved rewrites and cached embedding batches aside first. Regeneration consumes service quota and may change results. The original model calls used GLM-5.3-Flash and text-embedding-3-small. Generated requests have no human equivalence labels.
- The study used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) with Codex. See the [initial plan](research/EXPERIMENT_PLAN.md), [follow-up decisions](research/EXTENSION.md) and [evidence audit](research/evidence.json).
