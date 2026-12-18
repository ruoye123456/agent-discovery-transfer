# ARIS follow-up plan

Problem. Select a four-module retrieval policy per request that still retrieves all annotated supporting documents after any one active module disappears. Fixed action budget of four distinct documents. Compare robustness with clean and mean-outage coverage separately.

Protocol. Deterministic SHA-256 order, normalized question deduplication across three dev corpora, 2100 examples per corpus. First 1100 fit, next 300 validation, last 700 test. No answer strings, dataset IDs, original document order or question decompositions in features. Score a shared support distribution, then evaluate clean output, average outcome, minimum outcome, product and shared intersection. Compare an empirical best fixed coalition, full tool access, supervised routing, and contextual bandit policy gradients. Select by validation joint robustness with clean success breaking ties. Report counterexamples, failures and limitations.

Evidence. Exhaustively run each deterministic retrieval policy and its single deletions on frozen features. Independently replay selected traces. Pair bootstrap at question level within corpora. Distinguish offline shadow evaluation cost from online execution and explicitly bound claims to evidence retrieval on supplied contexts. No generative answer claims. The experimental partitions are internal, not official leaderboard results.
