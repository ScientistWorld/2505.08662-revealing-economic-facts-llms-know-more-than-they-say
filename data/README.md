# Data

Source: CORGIS County Demographics
(https://corgis-edu.github.io/corgis/datasets/csv/county_demographics/county_demographics.csv),
a public county table built from US Census QuickFacts and the American
Community Survey. It stands in for the paper's assembled 2019 US county data.

Committed benchmark tables (built by `eval/test/build_split.py`, which lives in
`eval/test/` because the raw table holds the held-out answers):

| file | content |
|---|---|
| `processed/county_train.csv` | 1,576 counties of 31 visible states: `entity` ("County, State"), `group` (state), and the nine statistics in natural units |
| `processed/county_test_entities.csv` | 1,559 counties of 20 held-out states: `entity`, `group` only |
| `processed/county_variables.csv` | each statistic: prompt wording, year, transform (log / none), unit, plausible range |

Four counties with a missing value or zero firms are dropped (Kalawao HI,
Kenedy TX, King TX, Loving TX). States are split once, deterministically
(hash order, balanced by county count); every county of a state is on one side.

`downloads/` (gitignored, filled by `scripts/download.sh`) holds the model
weights: Meta-Llama-3-8B-Instruct (the method's model resource) and
Qwen2.5-7B-Instruct (used only for an other-model check).
