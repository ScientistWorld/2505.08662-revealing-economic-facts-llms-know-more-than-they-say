# Scientist Constraints

## Data

For the compact benchmark, use only the county rows and variables produced by
`data/build_county_dataset.py` from the CORGIS county demographics CSV. Do not
add external labelled county statistics to improve the score unless creating a
separate experiment name. The purpose of the compact benchmark is to compare
methods under identical observed labels and state-grouped splits.

The compact business-establishments variable must be derived only from CORGIS
firm counts and population. Do not replace it with a separately downloaded
business registry under the same experiment name.

For the paper-scale target, use the 2019 US-county variables listed in the
paper's Table AIII and keep state as the grouping variable. If a source is
substituted, document it and keep the variable definition as close as possible.

## Model Resource

When comparing against a compact reproduced score, use the model path recorded
in `method/outputs/core/run_metadata.json`. The early compact scores used
`Qwen/Qwen2.5-1.5B-Instruct`; the focused paper-aligned follow-up scales to
`Qwen/Qwen2.5-7B-Instruct`, closer to the paper's 8B setting. Do not compare
scores across model sizes without recording the model resource.

## Evaluation

Keep grouped-by-state cross-validation for regional data. Evaluation must read
prediction artifacts and must not call the method implementation or regenerate
predictions internally. Direct text-output metrics must be computed from the
same prompts and model resource used by the proposed estimator.

## Compliance Checklist

- [ ] Compact benchmark uses only the provided CORGIS-derived county table.
- [ ] Compact benchmark uses `Qwen/Qwen2.5-1.5B-Instruct` unless renamed.
- [ ] Regional splits keep all counties from a state in either train or test.
- [ ] `eval/` reads prediction artifacts and does not import from `method/`.
- [ ] Scores include both task performance and gain over direct text output.
