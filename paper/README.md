# AgentDecision: Can This Team Complete the Task?

[English PDF](main.pdf) · [Source](main.tex) · [Research plan](PAPER_PLAN.md) · [Claim review](PAPER_CLAIM_AUDIT.md)

The paper starts with [AgentDecision](../agentdecision/), compares [single judges](../agentdecision/single/) and [ensembles](../agentdecision/frontier/), then studies optional skills, observed execution and [retrieval under outages](../discovery/). Table 3 compares pooled results with action diagnostics. Appendix D reports [all 18 configurations](../agentdecision/single/results/full.md).

We adapted the [ARIS workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) to Codex. The paper-plan step mapped claims to artifacts. A fresh reviewer identified the gap between substitutions and true deletions. The paper-write step integrated the three studies and added full-team controls. A fresh draft review prompted clearer tie rules and deletion semantics. For paper-claim-audit we used independent Codex contexts and the saved numerical evidence. The reviewer family was not independently varied. This is an adapted workflow, with experiments and synthetic data generation run separately.

To rebuild, first run the [table commands](../agentdecision/frontier/#recreate-the-tables-without-a-gpu), then run `tectonic main.tex` here. The style and bibliography files link to the repository's CVPR 2026 author kit. Keep those paths intact. The [routing](../discovery/paper/main.pdf) and [encoder](../agentdecision/paper/main.pdf) reports contain additional experimental details.

The [controlled insertion and rematching commands](../agentdecision/frontier/#controlled-changes-to-the-candidate-sets) reproduce the additional analyses in Sections 6–8, the [rank plot](ranking.pdf) and the routing transition counts. The current PDF has eight pages of main text, one page of references and five appendix pages. The additional comparison tables are in [single.tex](single.tex).
