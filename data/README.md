# Data

This reproduction uses CORGIS County Demographics as a public county-level
substitute for the paper's assembled 2019 US county dataset. It contains
Census-derived county statistics spanning 2015-2019/2020 and preserves the same
problem type: infer county economic and demographic statistics from language
model prompts about county entities.

Run `bash scripts/download.sh` to fetch `data/downloads/county_demographics.csv`,
then `python3 data/build_county_dataset.py` to create the tracked-format processed
CSV used by the method and evaluation scripts.
