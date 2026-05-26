# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed
milestone is justified for a compact, resource-scaled gym: the method code
implements the paper's LME-style computation, the focused compact result beats
direct text output, and the standard evaluator scores saved prediction
artifacts without importing method code.

The workspace is not a full paper-scale reproduction. The standard score uses
public CORGIS county data, Qwen2.5-7B-Instruct, and a focused county business
establishments target. Broader diagnostic artifacts are preserved separately.

## Issues Found

- **Minor:** `scoring/DIRECTION.md` was too specific about representation-level
  tactics for a file visible to from-scratch agents.
- **Minor:** Compact substitute entries in `scoring/reference.json` had a
  `reference_kind` marker but no explicit notes clarifying that their values
  are public-data gym anchors rather than paper-reported values.
- **Cosmetic:** The workspace root contains ignored/system-managed directories
  and device-backed root metadata placeholders. They are not part of the
  committed gym contract and do not affect validation or reproducibility.

No critical issues were found in the method/eval separation, scoring metrics,
download portability, or train/test evaluator wiring.

## Fixes Applied

- Generalized `scoring/DIRECTION.md` so it describes the allowed problem space
  without exposing hidden-layer or dimensionality-reduction tactics.
- Added explicit `notes` fields to the compact substitute experiments in
  `scoring/reference.json`.
- Verified download endpoints:
  - CORGIS county demographics CSV returned HTTP 200.
  - HuggingFace pages for `Qwen/Qwen2.5-1.5B-Instruct` and
    `Qwen/Qwen2.5-7B-Instruct` returned HTTP 200.
- Verified `scripts/evaluate.sh` regenerates scores from
  `method/outputs/core/predictions.csv`.
- Verified `scores_train.json` and `scores_test.json` contain distinct
  `slice` metadata and the same method keys.
- Re-ran `python3 validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents
can build on the existing implementation and artifacts. From-scratch agents can
use the problem, data, evaluation, constraints, and direction documents without
being handed the solution algorithm in the strictly method-agnostic files.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact public-data reproduction only; it does not reproduce
  the full paper-scale multi-dataset result.
