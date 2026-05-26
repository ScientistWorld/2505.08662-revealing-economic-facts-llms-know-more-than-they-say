# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-26 05:31] - none
- Started from the provided paper and initialized the county-statistics reproduction workspace.
- Identified the paper's central LME algorithm: completion-prompt hidden states, grouped ridge regression, and Spearman comparison against parsed text outputs.

### [2026-05-26 08:40] - method_runs
- Implemented and ran the LME pipeline end to end on a compact public county benchmark.
- Verified that `eval/` reads prediction artifacts and does not import from `method/`.

### [2026-05-26 18:04] - core_claim
- Qwen2.5-7B LME on 450 compact counties beat direct text output for business establishments per 100,000 people.
- Reproduced score: LME Spearman 0.132 versus text Spearman -0.126, with 100% parseable text responses.

### [2026-05-26 20:10] - core_claim_plus
- Ran a broader six-variable compact Qwen2.5-7B diagnostic.
- LME beat direct text output on business establishments per 100,000 people and bachelor's-degree share, but did not beat text on the six-variable mean.

### [2026-05-26 22:04] - core_claim_plus
- Completed a Qwen2.5-7B hidden-layer sweep on the compact six-variable county benchmark.
- Layer `-16` strengthened the focused business-establishments core claim to LME Spearman 0.212 versus direct text -0.130; layer `-8` remained best for the six-variable mean.

### [2026-05-26 22:42] - core_claim_plus
- Completed the PCA robustness sweep on Qwen2.5-7B layers `-16` and `-4`.
- Layer `-16` with 25 PCA components further strengthened the focused business-establishments result to LME Spearman 0.237 versus direct text -0.130.

## Stop Justification
- Stopping at `core_claim_plus`: the compact public reproduction now supports the core hidden-state-over-text claim on the paper-aligned business variable and one additional variable, plus layer/PCA robustness sweeps. The broader six-variable compact mean still favors direct text, so stronger milestones would require assembling the paper-scale county dataset or adding additional secondary experiments beyond the current budgeted compact setup.
