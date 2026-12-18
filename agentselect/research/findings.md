# Research record

Used [ARIS at cc50a8d](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) with Codex. This was a selective, manually orchestrated run of experiment-plan, result-to-claim, paper-write and paper-compile guidance. Codex designed the study, wrote the code and manuscript, ran experiments and checked outputs. No independent reviewer model or external ARIS jury was run. The evidence helper checks number presence only.

## Data decision

The [AgentSelect repository](https://github.com/Ancientshi/AgentSelect/tree/dca236cc58277f325fe7b4626a24cd142919e34e) points to a cleaned Google Drive release. Part II has a single recorded positive per ranking. Use the initial request to avoid feeding a previous agent's answer to the retriever. Keep all profiles available and separate seen from unseen according to training labels. We excluded no ranked record.

## Audit procedure

Reconstruct both partitions independently in checks.py. Test graph symmetry, diagonal removal, deterministic ties, seen flags, coverage and the zero-coverage bound. Inspect all validation counts, including failures at high transfer weights. Results tables are generated from ranks. Reproduce the deterministic ARIS check with the following command from the project root, with ARIS_REPO set to the checkout above.

```bash
python3 "$ARIS_REPO/tools/evidence_check.py" agentselect --batch agentselect/research/claims.json > agentselect/research/evidence.json
```

## Result-to-claim decisions

- Supported within this protocol. The zero-diagonal graph improves shortlist retrieval over direct voting on both mixed splits. The full-catalog text-only comparison prevents a stronger claim about unseen targets.
- Supported on the two profile holdouts. Batch correction improves top-one retrieval over Ridge by 13.55 and 12.82 percentage points. Conditional intervals are in results/contrasts.csv.
- Partial. The incremental advantage of tool regression over the adjusted pooled model varies markedly. The paper keeps the simple control and reports null results. This is an application of label-shift estimation to catalog history, without a first-in-literature claim.
- Exploratory. MuleRun results informed the fallback. The external labels are synthetic, the API paraphrases are unverified, and the all-unseen construction favors a correct decision to prioritize unseen candidates. Repeated partitions share records. No execution or team compatibility conclusions follow.

The subsequent design log is in EXTENSION.md. Use python -m agentselect.tests.verify_pdf after compiling to compare numeric table rows extracted with pdftotext against recomputed metrics from stored ranks. This creates the ARIS claim list and recomputed evidence. The final audit covers 495 table cells, including repeated controls. Tectonic reported a repeated bibliography change while reaching its pass cap. The rendered file has resolved reference numbers and no missing citations or overfull boxes.
