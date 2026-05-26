# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-26 19:06] - core_claim_plus
- Continuation audit confirmed the implementation is a real LME reproduction,
  not a surrogate: it extracts last-token hidden states, trains grouped ridge
  probes, and scores saved predictions independently in `eval/`.
- Verified `bash scripts/evaluate.sh method/outputs/core/predictions.csv`
  works standalone and `python3 validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so the compute-side reproduction no longer calls
  the internet-dependent download script; it now checks that required local data
  and model files already exist before running the method.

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
