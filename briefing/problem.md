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
