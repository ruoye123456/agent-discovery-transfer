# Which Skill Can We Remove?

[English PDF](main.pdf) · [Source](main.tex) · [Research plan](PAPER_PLAN.md) · [Claim review](PAPER_CLAIM_AUDIT.md)

The paper connects [executed tool deletions](../discovery/), [matched sufficiency judgments](../agentdecision/) and [local model training](../agentdecision/frontier/) through a common question. Can a dispatcher identify the change that makes a team insufficient?

We adapted the [ARIS workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) to Codex. The paper-plan step mapped claims to artifacts. A fresh reviewer identified the gap between substitutions and true deletions. The paper-write step integrated the three studies and added full-team controls. A fresh draft review prompted clearer tie rules and deletion semantics. For paper-claim-audit we used independent Codex contexts and the saved numerical evidence. The reviewer family was not independently varied. This is an adapted workflow, with experiments and synthetic data generation run separately.

To rebuild, first run the [table commands](../agentdecision/frontier/#recreate-the-tables-without-a-gpu), then run `tectonic main.tex` here. The style and bibliography files link to the repository's CVPR 2026 author kit. Keep those paths intact. The [routing](../discovery/paper/main.pdf) and [encoder](../agentdecision/paper/main.pdf) reports contain additional experimental details.

The [controlled insertion and rematching commands](../agentdecision/frontier/#controlled-changes-to-the-candidate-sets) reproduce the additional analyses in Sections 7–8, the [rank plot](ranking.pdf) and the routing transition counts. The current PDF has eight pages of main text plus references and an appendix.
