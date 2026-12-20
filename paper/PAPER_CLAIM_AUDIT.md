# Numerical evidence review

**One rounding issue was corrected.** The nominal cost of the shared-evidence rule is 81 lost successes out of 2,100, or 3.86 percentage points. Subtracting rounded table values gives 3.85. We now use the count-derived value throughout the unified study.

| Evidence | Verification |
|---|---|
| [Routing](../discovery/results/scores.csv) and [paired wins](../discovery/results/paired.csv) | Matched 15 cells to the original aggregates. The 27 wins and six losses yield 21 net successes. |
| [Benchmark](../agentdecision/results/metrics.csv) | Matched 28 cells and checked the 21,762 decisions against source counts. |
| [Matched comparisons](../agentdecision/frontier/predictions/) | Recomputed 110 metric values and checked 11 denominators. |
| [Deletion controls](../agentdecision/frontier/results/closure.csv) | Checked 28 cells including the change in false approvals. |
| [Ablation](variants.tex) | Checked 84 values including development quality. |
| [Serving](../agentdecision/frontier/results/) | Compared seven latency summaries and five counts of changed decisions to saved calls. |

Two fresh Codex contexts reviewed the evidence. The first checked 276 table cells. The second checked the revised manuscript and identified the nominal-cost rounding issue. We reran the metric and figure scripts from the stored predictions after reorganizing the release. Result CSVs and generated TeX rows matched their earlier checksums.

This is an adaptation of ARIS paper-claim-audit. The reviewer contexts were independent, but cross-family independence was not established. The checks cover numerical consistency. They do not independently certify label quality, historical hardware load, all original split decisions, or the retrieval trajectories. Bootstrap intervals were checked against the supplied outputs. No original training run was repeated by the reviewers.
