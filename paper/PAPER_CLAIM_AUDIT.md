# Numerical evidence review

## Current manuscript

Two new independent Codex contexts checked the additional experiments against saved predictions and routing traces. The final numerical review found no remaining mismatch.

| Evidence | Checks |
|---|---|
| [Routing transitions](../agentdecision/frontier/results/routing_changes.csv) | Recovered 28,971 reversals among 588,000 comparisons directly from passage masks. |
| [Insertions](../agentdecision/frontier/results/insertion.csv) and [donors](../agentdecision/frontier/results/donors.csv) | Verified all three sector intervals, the 20 fallback assignments and the development offset. On CrossAction, 24 pairs became incorrect and two became correct. The text now reports the net loss of 22. |
| [Rematching](../agentdecision/frontier/results/rematch.csv) and [Trio](../agentdecision/frontier/results/transfer_match.csv) | Recomputed paired differences, intervals, and the threshold ceiling. The reviewer independently swept cutoffs and recovered 49.5849% accuracy and a 50.4151% ceiling. |

The numerical reviewers used the saved candidate predictions. They did not independently reconstruct selection from the upstream agent records. The [reproduction instructions](../agentdecision/frontier/#controlled-changes-to-the-candidate-sets) include the selection and inference steps. The original table counts below describe the earlier manuscript.

## Original manuscript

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
