# AgentDecision: Can This Team Complete the Task?

[English PDF](main.pdf) · [Source](main.tex) · [Research plan](PAPER_PLAN.md) · [Claim review](PAPER_CLAIM_AUDIT.md)

[AgentDecision](../agentdecision/) asks whether one team can carry out every step of a request. Start with [Table 3](main.pdf#page=5) to compare [single models](../agentdecision/single/) with [ensembles](../agentdecision/frontier/). [Appendix D](main.pdf#page=12) covers training and [all 18 configurations](../agentdecision/single/results/full.md). Section 8 extends the study to [retrieval under outages](../discovery/).

## How we prepared the paper

We adapted the [ARIS workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) for Codex. We mapped claims to results, added full-team controls after a reviewer flagged the difference between replacing and removing a skill, and checked the numbers in separate Codex sessions. Those sessions used the same model family. We ran the experiments and generated synthetic data separately.

## Rebuild the PDF

To rebuild, first run the [table commands](../agentdecision/frontier/#recreate-the-tables-without-a-gpu), then run `tectonic main.tex` here. The style and bibliography files link to the repository's CVPR 2026 author kit. Keep those paths intact. The [routing](../discovery/paper/main.pdf) and [encoder](../agentdecision/paper/main.pdf) reports contain additional experimental details.

The [controlled insertion and rematching commands](../agentdecision/frontier/#controlled-changes-to-the-candidate-sets) reproduce the additional analyses in Sections 6–8, the [rank plot](ranking.pdf) and the routing transition counts. The current PDF has eight pages of main text, one page of references and five appendix pages. The additional comparison tables are in [single.tex](single.tex).
