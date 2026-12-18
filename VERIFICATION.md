# Verification Report (iteration 11)

- `python3 validate.py`: all checks pass (reference.json, the three score
  files, import separation, train/test independence, script rewiring, no
  hardcoded method default, method keys match, train/test differ, primary
  metric discriminates on train).
- The method is the paper's LME: last-token hidden state of the completion
  prompt, Llama 3 8B-Instruct layer 25, all dimensions, standardized ridge with
  alpha from 50 log-spaced values chosen by grouped 5-fold CV. The dual-form
  GPU solver matches sklearn's `StandardScaler` + `RidgeCV(cv=GroupKFold)` to
  4.6e-14 (`method/outputs/lme/run_metadata.json`, `sklearn_check`).
- The reference run reproduces the paper's direction on held-out states:
  mean Spearman 0.655 vs 0.531 for text; business establishments 0.459 vs
  -0.209.
- Hidden-test robustness and shortcut checks: `HARDENING.md`.
