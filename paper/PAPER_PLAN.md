# Which skill can we remove?

Empirical study, CVPR 2026 format. A dispatcher must distinguish an irrelevant skill from one that changes feasibility. Start with measured failures, formalize counterfactual capability decisions and test whether a local judge makes consistent predictions on both.

|Section and approximate pages|Question and evidence|Scope|
|---|---|---|
|Abstract and introduction 1|A rider can check or reserve a bike. What happens if one capability disappears? Introduce three contributions and give the main trade-off.|Separate retrieval execution, text contracts and judged runs.|
|Related work 0.6|ToolRobustBench, set scoring, AgentSelect, AgentSearchBench, Winoground, Jev and single-pass open classifiers.|Credit existing mechanisms.|
|Deletion 1|Derive shared support intersection. Compare clean and joint coverage against maximin from discovery/results/{scores,paired}.csv.|Replay on fixed passages only.|
|Benchmark 1.2|Same-size swaps and balanced crossed blocks. Give full counts, source targets and v3 results from agentdecision/results/metrics.csv.|No pooling proxies with execution.|
|Training 1.1|Replay, generated cases, weak filters, bottleneck margin, low-rank two-token readout. Development selection from frontier/development.csv.|Ablations within each architecture.|
|Experiments 2|Compare against Jev on identical panels, source-wise intervals, deletion consistency and latency from agentdecision/frontier. Figure contrasts safe and required deletion.|Distinguish inspected diagnostics and filtered subsets.|
|Discussion and conclusion 0.6|Selection effects, ambiguous actions, costs, scale and deployment boundaries.|No claim of general equivalence.|

Appendix gives reproduction notes and additional results. PDF and README share primary tables. Audit numbers against saved predictions after writing. ARIS paper-plan and paper-write workflow, revision cc50a8d9471dc39dbda1c6487ffcb65deeda3e96.

## Review decisions

The independent outline review flagged the mismatch between replacing a skill and deleting one. We added the complete team and measured both deletions, then added an incomplete three-skill control to expose false positives. The final draft separates the nominal retrieval cost, the individual panel metrics, the deletion triples and deployment latency. Appendix A contains the model ablations. External benchmark sizes remain disjoint from claims about the sampled Jev comparison.

## Revised analysis

The paper now distinguishes votes that change an executed trajectory from extra skills that can be ignored. The corresponding evidence comes from all 588,000 retrieval comparisons, a symmetric same-sector insertion study, and a rematched execution study. Both new tests reuse requests and do not enlarge the original benchmark. The rank plot and the threshold ceiling separate ordering errors from cutoff errors. The final layout uses eight body pages, one reference page and one appendix page.
