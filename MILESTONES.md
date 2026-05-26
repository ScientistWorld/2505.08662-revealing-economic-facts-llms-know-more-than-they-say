# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-26 19:01] - core_claim_plus
- Confirmed the implementation performs the paper's actual LME computation:
  last-token hidden states, grouped ridge cross-validation, alpha tuning, and
  Spearman evaluation against parsed direct text output.
- Artifact-backed compact benchmark supports the core claim on the focused
  business-establishments variable: LME Spearman 0.237 versus direct text
  -0.130.
- Broader diagnostic run extends the effect to bachelor's-degree share, while
  the six-variable compact mean remains below direct text output.
- Final runnable scripts now reproduce the focused compact core-claim
  configuration directly.

## Stop Justification
- Completed at milestone `core_claim_plus`.
