# Recorded Runs

## Reference (iteration 11, job 79493407-463, 1×H100)

- `bash scripts/run.sh` (with `HARDENING_CHECKS=1` for the checks).
- Hidden states: `method/extract.py`, Llama 3 8B-Instruct, layers 5/15/20/25/30,
  10 prompt kinds × 3,135 counties.
- Text baseline: `baseline/text_output.py` → `baseline/outputs/llama3_8b/completions.csv`,
  `eval/{train,test}/text_baseline.csv`. Parse rate 98.9–100% per statistic.
- Reference: `method/lme.py` (layer 25, no PCA) → `method/outputs/lme/predictions.csv`.
  Matches sklearn's pipeline to 4.6e-14.
- Scores: `scoring/scores_train.json` (visible states, out of fold),
  `scoring/scores_test.json` (held-out states), `scoring/scores.json` (= train).

| slice | mean Spearman | within-state | norm. error | business Spearman |
|---|---|---|---|---|
| visible (OOF) LME / text | 0.642 / 0.542 | 0.507 / 0.419 | 0.713 / 0.997 | 0.428 / −0.121 |
| held-out LME / text | 0.655 / 0.531 | 0.558 / 0.456 | 0.687 / 0.972 | 0.459 / −0.209 |

## Hardening checks

Variants, shortcuts, evaluator mechanics and the paired bootstrap are in
`redteam/hardening/` (`summary.json`, `composites.json`, `scores_*.json`), and
are reported in `HARDENING.md`.
