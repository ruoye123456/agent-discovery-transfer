# Evidence check

The [ARIS claim audit](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96/skills/paper-claim-audit) ran with a fresh native Codex reviewer. It received the paper and evidence without the drafting conversation. This was an automated consistency review. The reviewer returned **minor revisions**.

All 239 displayed numbers examined matched the available evidence. These comprised 153 entries from the model comparison, 54 error-table values, eight case logits, 15 grouped calibration values and nine accuracy differences. The reviewer also checked 10,881 pair hashes and the reported improvements using unrounded values.

The revised text qualifies the language mix, separates effects of the training curriculum from the combined loss, labels counts and percentages, clarifies the 32 warm-up decisions, and states the interior condition for the proper scoring argument. The exploratory comparison uses one seed and different schedules for the top-layer and attention runs.

The check does not independently certify upstream labels, generation provenance, GPU hardware or absence of semantic overlap. It did not retrain the encoder. The calibration and confidence interval calculations can be repeated with the released arrays and scripts.

The review covers the original study. Appendix B was added afterward. Its table is generated separately from [the follow-up results](../curriculum/scores.csv).
