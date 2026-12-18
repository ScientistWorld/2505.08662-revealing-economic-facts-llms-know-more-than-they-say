# Overview

- **Paper ID:** 2505.08662
- **Title:** Revealing economic facts: LLMs know more than they say
- **Domain:** Economic measurement / language model representations
- **TL;DR:** LLM hidden states hold regional and firm statistics that the
  model's own text answers miss.

## Short Summary

The paper asks whether open-source LLMs encode economic facts about counties,
regions and listed firms beyond what they state in text. It probes the
last-token hidden state of completion prompts with a ridge regression (LME) and
finds that this beats the model's parsed text answers on most statistics,
especially less common ones. This gym reproduces the US-county result with the
paper's main model (Llama 3 8B-Instruct, layer 25, no PCA) on 3,135 counties.
Labels are visible for 31 states and the 20 held-out states (1,559 counties)
are scored.

## Key Results

- Paper, US counties: mean Spearman 0.692 (LME) versus 0.531 (text); business
  establishments 0.69 versus 0.03.
- Gym, held-out states: mean Spearman 0.655 (LME) versus 0.531 (text) over
  nine CORGIS statistics; business establishments 0.459 versus −0.209. LME wins
  on 6 of 9 statistics. Text stays ahead on population, median household
  income and (by 0.004) median home value.

---

# Problem Definition

## Research Question

Can an open-weight language model be used to estimate economic and demographic
statistics for named places it was never given data about? The task is to
estimate nine statistics for every county of US states whose statistics are
withheld, using one fixed open-weight model and the published statistics of
the other states.

## Why It Matters

Economic data pipelines spend much of their effort finding, cleaning, merging
and imputing regional statistics. If a language model's knowledge of places can
be turned into accurate numbers, it can fill gaps, flag outliers and estimate
statistics that were never collected, as long as the estimates are checked
against real held-out data.

## Setting

- **Entities:** 3,135 US counties (all states and DC; CORGIS county table, US
  Census / ACS based). Counties are grouped by state.
- **Visible states (31 states, 1,576 counties):** every statistic is given
  (`data/processed/county_train.csv`).
- **Held-out states (20 states, 1,559 counties):** only the county names and
  states are given (`data/processed/county_test_entities.csv`). Their
  statistics are hidden and are what is scored.
- **Statistics (`data/processed/county_variables.csv`):** population, per
  capita income, median household income, median value of owner-occupied
  housing, share of adults with a bachelor's degree, population change
  2010–2020, business establishments per 100,000 people, mean travel time to
  work, homeownership rate. They range from widely reported (population) to
  rarely quoted (business establishments per 100,000 people).
- **Model resource:** Meta-Llama-3-8B-Instruct (`data/downloads/`). It is the
  only source of knowledge about the held-out counties.

## Success Criteria

A successful system produces, for every held-out county and every statistic,
an estimate that:

- ranks counties like the observed values, both across the held-out states and
  within each state;
- is calibrated well enough to beat the best constant guess on absolute error;
- improves on what the same model says when asked directly, especially for
  rarely reported statistics.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

Hidden states of open-source LLM prompts contain economic and financial
information that the models do not reveal in their direct text answers. A
linear model on those hidden states (LME) estimates regional and firm
statistics better than the model's own text output, most clearly for less
common statistics.

## Approach (as reproduced here)

1. **Prompt.** For each county and statistic, the completion prompt
   `The {statistic} in {county, state} in {year} was`, for example
   `The population in Orange County, California in 2019 was`.
2. **Embedding.** Run Llama 3 8B-Instruct and keep the hidden state of the
   prompt's last token at layer 25 of 32 (`hidden_states[25]`), all 4096
   dimensions, no PCA. Rows are left-padded with positions taken from the
   attention mask, so a prompt's state does not depend on its batch.
3. **Linear model.** Standardize the embedding and fit a ridge regression to
   the transformed statistic (log for skewed positive statistics). The ridge
   penalty is chosen from 50 log-spaced values in [1e-5, 1e5] by grouped
   (state) 5-fold cross-validation inside the training counties, minimizing mean
   squared error.
4. **Held-out states.** Fit on every visible-state county and predict the
   held-out states. The visible-state counties are predicted out of fold with
   grouped 5-fold cross-validation over states.
5. **Baseline.** The same model's greedy text completion of the same prompt,
   parsed into a number (first number, digit-group separators removed, unit
   words applied, year-like tokens skipped, implausible values dropped).

Code: `method/extract.py` (GPU, hidden states), `method/lme.py` (ridge; the
dual form on the GPU, identical to sklearn's `StandardScaler` +
`RidgeCV(cv=GroupKFold)`: max prediction difference 4.6e-14 in the reference
run), `baseline/text_output.py` (text baseline).

## Departures from the paper

- **Data:** the CORGIS county table (Census/ACS, mostly 2015–2019, population
  2020) instead of the paper's assembled 2019 sources. Six of the nine
  statistics differ from the paper's list, which needed sources CORGIS lacks
  (life expectancy, unemployment, rent, GDP, mortgage delinquency). Business
  establishments per 100,000 people is proxied by CORGIS firm counts per
  2020 resident.
- **Evaluation design:** one fixed split into 31 visible and 20 held-out
  states instead of 25 repeats of grouped 5-fold CV over all states. The probe
  is still trained and evaluated on disjoint states. The fit is deterministic;
  randomizing the inner folds moves the composite score by at most ±0.0015.
- Same model (Llama 3 8B-Instruct), layer, dimensionality, penalty grid and
  grouping as the paper's baseline LME.

## Main Claims

Primary: a linear model on LLM hidden states often estimates county, regional
and firm statistics more accurately than the model's own text output,
especially for less common statistics. Reproduced here on held-out states:
0.655 versus 0.531 mean Spearman, and 0.459 versus −0.209 for business
establishments. Text stays ahead on population (0.901 vs 0.853), as in the
paper.

Secondary (not scored in this gym): a few dozen labels often suffice; text
outputs can serve as noisy labels for transfer learning; embeddings improve
imputation and super-resolution.

---

# Evaluation

## What is scored

Write one artifact per method: `method/outputs/<name>/predictions.csv` with
columns `entity, variable, prediction`, one row per (county, statistic),
`prediction` in the statistic's natural units (people, dollars, percent,
minutes, establishments per 100,000 people). Include every county of both
`data/processed/county_train.csv` and
`data/processed/county_test_entities.csv`. Predict the visible-state counties
out of fold (each county by a model that did not see its state), otherwise the
visible score overstates the held-out score.

- `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores the
  visible-state counties: `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` scores the held-out-state counties with
  labels you do not have: `scoring/scores_test.json`. It runs with no arguments
  and scores every `predictions.csv` under `method/outputs/`.

A run fails if any held-out county lacks a finite prediction for any of the
nine statistics, if a (county, statistic) appears twice, or if a statistic
scored on a log scale gets a value <= 0. A failed run gets the worst value of
every metric in every experiment. Columns other than the three above are
ignored.

## Metrics (per statistic, then averaged)

Statistics are compared on a transformed scale: log for population, median home
value and business establishments; unchanged for the others.

- **Spearman** (main metric): rank correlation over all held-out counties.
- **Within-state Spearman:** rank correlation inside each held-out state with
  at least 15 counties, weighted by county count. A guess that is the same for
  every county of a state scores 0.
- **Normalized absolute error:** mean absolute error on the transformed scale
  divided by that of the best constant (the held-out median). 1.0 means no
  better than a constant; capped at 2.0.
- **Spearman gain vs text** (reported, not weighted): Spearman minus that of
  the model's own direct numeric answers to the same question.

## Experiments and weights

| experiment | statistics | weight | metric coefficients |
|---|---|---|---|
| `county_statistics_core` | all nine (mean) | 0.7 | Spearman 1.0, within-state 0.5, normalized error 0.3, gain 0 |
| `county_business_establishments` | business establishments per 100,000 people | 0.3 | same |

## Baselines and reference (held-out states)

| method | mean Spearman | within-state | norm. error | business Spearman |
|---|---|---|---|---|
| direct text answers of the model (`text_output`, fixed in `eval/`) | 0.531 | 0.456 | 0.972 | −0.209 |
| reference (`lme`) | 0.655 | 0.558 | 0.687 | 0.459 |

The direct-text baseline is the model's greedy completion of
`The {statistic} in {county, state} in {year} was`, parsed into a number
(answers outside a plausible range count as missing and are replaced by the
visible-state median). Its values are fixed files in `eval/`; nothing a method
writes changes them.

The paper reports, on its own 2019 county data with nine partly different
statistics, a mean Spearman of 0.692 for its method and 0.531 for direct text,
and 0.69 versus 0.03 for business establishments.

---

# Reproduction Log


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

Hardening (iteration 11): see `HARDENING.md`.

---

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
