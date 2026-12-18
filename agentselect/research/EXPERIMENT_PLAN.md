# ARIS experiment plan
Hypothesis. For first-turn queries, projecting history through shared tools improves top-10 recovery of unseen profiles over direct history plus profile retrieval.
Anti-claim. Gains come only from matching the same agent again. Remove the diagonal of the transfer matrix. Compare unweighted overlap and inverse-degree weighting. Report seen costs and overall rankings even if negative.
Use the cleaned AgentSelect Part II release. Group normalized first turns by hash for 80/10/10 history, validation and test. Rank the full catalog. Compare TF-IDF, BM25, nearest history, score fusion and cross-profile variants. Select fusion coefficients for validation Hit@10. Report Hit@1, Hit@10, MRR@10, paired uncertainty and tool coverage. No execution claims.
