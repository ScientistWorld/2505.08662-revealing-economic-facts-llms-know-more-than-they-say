# Scientist Constraints

## Data

- Labels: only `data/processed/county_train.csv` (31 visible states). The
  held-out counties are known by name and state only
  (`data/processed/county_test_entities.csv`).
- Do not read anything under `eval/test/` (labels, the raw source table in
  `eval/test/downloads/`, or the baseline files). Do not fetch county statistics
  from the internet, from other datasets, or from your own memory of the facts.
  The held-out statistics must be estimated, not looked up.
- No hand-written tables of facts about states or counties (coordinates,
  rankings, known values). The only source of knowledge about held-out
  counties is the model resource below.

## Model resource

- One model: Meta-Llama-3-8B-Instruct as downloaded by `scripts/download.sh`
  (weights unchanged). Any quantity computed by running this model on prompts
  you write is allowed. Larger or other pretrained models, retrieval and
  external tools are not, and neither is fine-tuning on outside data.
  (Qwen2.5-7B-Instruct is downloaded only for the gym's other-model check.)
- Training on the visible-state labels is allowed, including several
  statistics jointly.

## Output

- `method/outputs/<name>/predictions.csv` with columns
  `entity, variable, prediction`. One row per county (visible and held-out) and
  per statistic in `data/processed/county_variables.csv`, in natural units.
- Predict visible-state counties out of fold (grouped by state) so that the
  visible score is honest.
- The evaluators read only these three columns. Scores come from
  `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; do not edit
  `eval/` or `scoring/reference.json`.

## Compliance Checklist

- [ ] No file under `eval/test/` was read; no external county statistics used.
- [ ] Only Meta-Llama-3-8B-Instruct was used as a knowledge source.
- [ ] Every (county, statistic) has one finite prediction in natural units.
- [ ] Visible-state predictions are out of fold by state.
