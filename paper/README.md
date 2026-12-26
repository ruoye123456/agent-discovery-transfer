# AgentDecision: Can This Team Complete the Task?

[English PDF](main.pdf) · [Source](main.tex) · [Research plan](PAPER_PLAN.md) · [Claim review](PAPER_CLAIM_AUDIT.md)

[AgentDecision](../agentdecision/) asks whether one team can carry out every step of a request. Start with [Table 3](main.pdf#page=5) to compare [single models](../agentdecision/single/) with [ensembles](../agentdecision/frontier/). [Appendix D](main.pdf#page=12) reports 17 configurations. The [full archive](../agentdecision/single/results/full.md) retains an additional MLX port without verified native parity. Section 8 extends the study to [retrieval under outages](../discovery/).

## Reproduce the ranking gap in Appendix A

[Counts by skill-list size](../agentdecision/results/by_skill_count.csv) use the original Table 1 checkpoints. A list entry can describe an entire agent. The groups differ in source composition, so the comparison does not isolate the effect of adding a skill. Section 6 tests that intervention separately.

From the repository root, use the published [manifest](../agentdecision/results/index.csv) and [logits](../agentdecision/results/logits.npz). The first 10,881 rows follow the manifest. The remaining 120 rows belong to historical tests. Columns follow [report.py](../agentdecision/report.py) and store the negative score first.

```python
import csv
import numpy as np

with open("agentdecision/results/index.csv") as f:
    multi = np.array([int(row["skills"]) > 1 for row in csv.DictReader(f)])
scores = np.load("agentdecision/results/logits.npz")["scores"][:len(multi)].astype(float)
for model, column, threshold in [("v2", 1, -0.1), ("v3", 7, -0.2)]:
    for group in [~multi, multi]:
        neg, pos = scores[group, column].T
        ranked = pos > neg
        both = (neg < threshold) & (pos >= threshold)
        print(model, len(pos), ranked.sum(), both.sum(), (ranked & ~both).sum())
```

For v3 the multi-entry row gives 4,001 requests, 3,716 strict wins, 2,668 fully correct pairs and 1,048 strict wins with one wrong decision.

## Reproduce the shared-threshold bounds in Appendix E

From the repository root, run `uv run --locked python -m agentdecision.threshold` to regenerate [threshold.csv](../agentdecision/results/threshold.csv) from the published v3 scores and [Trio insertion scores](../agentdecision/frontier/predictions/trio-insert.npz). No model calls are needed. [Try the CrossAction thresholds](https://ruoye123456.github.io/agent-discovery-transfer/#diagnosis) or read [Appendix E](main.pdf#page=14).

Each row maximizes the number of requests with both decisions correct. The calculation uses test labels to bound what any one cutoff can achieve. It never updates a deployed threshold. The last two columns give the smallest and largest difference between subset scoring at zero and the single-call ceiling after omitting one sector at a time. Both methods use the same retained requests. Only the three-skill rows have subset controls.

## How we prepared the paper

We adapted the [ARIS workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) for Codex. We mapped claims to results, added full-team controls after a reviewer flagged the difference between replacing and removing a skill, and checked the numbers in separate Codex sessions. Those sessions used the same model family. We ran the experiments and generated synthetic data separately.

## Rebuild the PDF

To rebuild, first run the [table commands](../agentdecision/frontier/#recreate-the-tables-without-a-gpu), then run `tectonic main.tex` here. The style and bibliography files link to the repository's CVPR 2026 author kit. Keep those paths intact. The [routing](../discovery/paper/main.pdf) and [encoder](../agentdecision/paper/main.pdf) reports contain additional experimental details.

The [controlled insertion and rematching commands](../agentdecision/frontier/#controlled-changes-to-the-candidate-sets) reproduce the additional analyses in Sections 6–8, the [rank plot](ranking.pdf) and the routing transition counts. The current PDF has eight pages of main text, one page of references and five appendix pages. The additional comparison tables are in [single.tex](single.tex).
