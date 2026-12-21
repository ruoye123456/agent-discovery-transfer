# Action diagnostics • accuracy / positive F1 (%)

Each test gets 20% of the mean. CrossAction also belongs to the [seven-track benchmark](full.md). Earlier sectors and Close actions also occur in the Go pool. Dock was inspected during development.

| Model | Mean | Dock (240) | NearAction (480) | CrossAction (476) | Earlier sectors (192) | Close actions (48) |
|---|---:|---:|---:|---:|---:|---:|
| Noncausal 27B (3 GPUs) | 94.01 / 94.42 | 96.25 / 96.23 | 82.50 / 84.56 | 96.01 / 96.05 | 97.40 / 97.41 | 97.92 / 97.87 |
| Trio | 92.16 / 92.15 | 85.83 / 85.95 | 93.75 / 93.90 | 96.85 / 96.82 | 94.79 / 94.74 | 89.58 / 89.36 |
| Jev 1.16 (remote) | 92.03 / 92.35 | 93.75 / 93.45 | 79.17 / 81.41 | 94.54 / 94.47 | 94.79 / 94.57 | 97.92 / 97.87 |
| Expanded bidirectional | 89.91 / 89.36 | 82.50 / 81.74 | 90.00 / 90.00 | 93.70 / 93.53 | 87.50 / 85.88 | 95.83 / 95.65 |
| Replay bidirectional | 89.51 / 89.03 | 82.50 / 82.05 | 91.04 / 91.13 | 93.28 / 93.13 | 86.98 / 85.21 | 93.75 / 93.62 |
| Scaled bidirectional | 89.05 / 88.26 | 81.25 / 80.18 | 89.79 / 89.55 | 92.44 / 92.11 | 85.94 / 83.83 | 95.83 / 95.65 |
| Duo | 88.93 / 89.45 | 82.92 / 83.53 | 91.25 / 91.50 | 94.96 / 94.96 | 94.27 / 94.24 | 81.25 / 83.02 |
| Replay causal | 88.32 / 87.78 | 81.25 / 80.85 | 90.00 / 90.16 | 93.28 / 93.07 | 85.42 / 83.53 | 91.67 / 91.30 |
| Kev + action labels | 88.16 / 87.94 | 81.67 / 81.82 | 89.58 / 90.04 | 93.49 / 93.42 | 86.46 / 85.06 | 89.58 / 89.36 |
| ModernBERT curated | 85.91 / 86.88 | 77.50 / 79.39 | 88.96 / 89.55 | 93.28 / 93.36 | 90.62 / 90.62 | 79.17 / 81.48 |
| LiquidAI d1-2B | 85.67 / 83.95 | 82.08 / 78.82 | 84.38 / 85.03 | 87.39 / 85.71 | 95.31 / 95.19 | 79.17 / 75.00 |
| Reranker curated | 84.34 / 84.23 | 73.75 / 72.73 | 86.04 / 86.35 | 90.55 / 90.53 | 88.02 / 88.21 | 83.33 / 83.33 |
| 4B curated | 84.23 / 85.13 | 78.33 / 79.20 | 85.00 / 86.10 | 86.97 / 87.19 | 81.25 / 83.78 | 89.58 / 89.36 |
| ModernBERT v3 (BF16) | 82.80 / 83.59 | 71.25 / 71.84 | 85.00 / 84.81 | 94.75 / 94.78 | 90.10 / 90.16 | 72.92 / 76.36 |
| Qwen3 4B Instruct | 81.39 / 82.32 | 75.00 / 76.19 | 83.96 / 84.87 | 84.45 / 83.77 | 76.04 / 79.82 | 87.50 / 86.96 |
| Chinese Decision 0.8B | 72.27 / 70.18 | 72.50 / 69.72 | 70.21 / 68.71 | 76.47 / 72.14 | 71.35 / 73.68 | 70.83 / 66.67 |
| Qwen3-Reranker 0.6B | 71.67 / 73.26 | 64.17 / 67.67 | 73.54 / 74.55 | 77.94 / 77.80 | 76.04 / 78.30 | 66.67 / 68.00 |
| Kev 0.8B | 52.90 / 67.58 | 52.08 / 66.86 | 51.67 / 67.14 | 52.94 / 67.91 | 53.65 / 68.33 | 54.17 / 67.65 |
| MLX Decision 0.8B (port) | 51.23 / 12.04 | 51.25 / 7.87 | 50.42 / 1.65 | 51.89 / 11.58 | 52.60 / 24.79 | 50.00 / 14.29 |

[Frontier scores](../../frontier/results/scores.csv) · [Single-backbone scores](action.csv) · [d1](d1-scores.csv) · [OptiQ port](optiq-action.csv) · [27B](noncausal-27b-action.csv)

Historical frontier scores use the published evaluation settings. The seven-track table reruns inference, so batching and precision may change individual decisions.
