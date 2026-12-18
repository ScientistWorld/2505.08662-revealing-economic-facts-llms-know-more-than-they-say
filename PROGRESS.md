# Progress

## Current state (iteration 11)

- Reference: `bash scripts/run.sh` (GPU) runs the whole pipeline: hidden
  states, the direct-text baseline, LME, then train and test scoring. Results
  are in `scoring/scores_{train,test}.json` and `scoring/RUNS.md`.
- Hardening checks: `HARDENING_CHECKS=1 bash scripts/run.sh` additionally runs
  `redteam/hardening/run.sh`. That covers the other-model check, the variants,
  the shortcuts, the evaluator mechanics in a sandbox, and the paired bootstrap.
- Report: `HARDENING.md`.

## Results (held-out states)

| method | mean Spearman (9 statistics) | business establishments |
|---|---|---|
| direct text (Llama 3 8B-Instruct) | 0.531 | -0.209 |
| LME (layer 25, no PCA) | 0.655 | 0.459 |
| paper (own data) | 0.692 vs 0.531 | 0.69 vs 0.03 |

## Not reproduced

Learning curves, transfer learning, imputation and super-resolution are not
scored experiments (see `HARDENING.md` section 5).
