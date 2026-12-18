# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-18] - core_claim_plus (hardening, iteration 11)
- Restored the paper's setting: Llama 3 8B-Instruct, layer 25, all 4096
  dimensions, no PCA, grouped-CV ridge, on all 3,135 CORGIS counties and nine
  statistics. Held-out states (20 states, 1,559 counties): LME mean Spearman
  0.655 vs direct text 0.531 (paper 0.692 vs 0.531); business establishments
  0.459 vs -0.209 (paper 0.69 vs 0.03). LME wins on 6 of 9 statistics; text
  keeps population, as in the paper.
- The hidden test now holds its own labels, state groups and text baseline in
  `eval/test/`, scores every artifact on disk, and fails incomplete or
  impossible runs at worst value. All red-team shortcuts fail or tie; two
  better variants beat the reference beyond the noise. See `HARDENING.md`.

### [2026-05-26 20:35] - core_claim_plus
- Final verifier confirmed the compact gym passes structural/scoring checks,
  download endpoints are reachable, and train/test evaluators score matching
  method keys with distinct slice metadata.
- Generalized `scoring/DIRECTION.md` to avoid exposing representation-level
  tactics in from-scratch-facing guidance.
- Added explicit notes to compact substitute entries in `scoring/reference.json`
  and rewrote `VERIFICATION.md` with the final judgment.

### [2026-05-26 20:35] - core_claim_plus
- Follow-up audit hardened the scoring contract: the standard evaluator now
  discovers a generic method prediction column instead of requiring the
  paper-method column name, and compares LME/text metrics on the same valid
  rows.
- Updated target and experiment docs so only runnable compact experiments are
  listed as score targets; paper-scale Table AIII numbers remain contextual in
  `scoring/reference.json`.
- Re-ran `bash scripts/evaluate.sh method/outputs/core/predictions.csv
  scoring/scores.json` and `python3 validate.py --compare`; all checks passed.

### [2026-05-26 20:34] - core_claim_plus
- Final verification confirmed the compact gym is usable in improve and
  from-scratch modes: evaluation reads artifacts, train/test scoring is wired,
  download sources are reachable, and method-agnostic docs no longer leak the
  solution algorithm.
- Wrote `VERIFICATION.md` documenting the final judgment and the key limitation:
  this is a compact public-data reproduction, not the full paper-scale result.

### [2026-05-26 20:10] - core_claim_plus
- Final audit confirmed `method/` implements the paper's actual LME computation
  and `eval/` scores saved prediction artifacts without importing method code.
- Regenerated `scoring/scores.json` from the focused core-claim artifact with
  both benefit metrics and constraint metrics: Spearman gain over direct text,
  transformed-scale MAE, and MAE gain over direct text.
- The milestone remains a compact, resource-scaled reproduction: Qwen2.5-7B,
  public CORGIS county data, one focused county variable in the standard score,
  plus broader diagnostic artifacts.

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
