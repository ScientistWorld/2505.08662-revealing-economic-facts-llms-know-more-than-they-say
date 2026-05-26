# Recorded Runs

## Focused Core Claim

- Score file: `scoring/scores.json`
- Copy: `scoring/scores_core_claim.json`
- Experiments: `compact_county_statistics_core`,
  `compact_county_business_establishments`
- Best source job: `179da725-e61`
- Scope: 450 counties, business establishments per 100,000 people
- Result: layer `-16` with 25 PCA components, LME Spearman 0.237 versus direct
  text Spearman -0.130

## Broader Diagnostic

- Score file: `scoring/scores_multivar_7b.json`
- Experiments: `compact_county_statistics_core`,
  `compact_county_business_establishments`
- Job: `c328a3af-81e`
- Scope: 450 counties, six compact public-data variables
- Result: LME beat direct text on business establishments and
  bachelor's-degree share, but not on the six-variable mean.

## Layer Sweep

- Summary file: `scoring/layer_sweep_7b_summary.json`
- Job: `a42d3444-62a`
- Scope: Qwen2.5-7B layers `-16`, `-12`, `-8`, and `-4` on the six-variable
  compact benchmark
- Result: layer `-8` remained best by six-variable mean Spearman (0.500), while
  layer `-16` improved the focused business-establishments score to 0.212.

## PCA Sweep

- Summary file: `scoring/pca_sweep_7b_summary.json`
- Job: `179da725-e61`
- Scope: Qwen2.5-7B layers `-16` and `-4`, with 25, 50, and 100 PCA components
  on the six-variable compact benchmark
- Result: PCA did not improve the six-variable mean, but layer `-16` with 25
  PCA components improved the focused business-establishments score to 0.237.
