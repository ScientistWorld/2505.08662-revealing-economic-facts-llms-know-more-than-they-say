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
