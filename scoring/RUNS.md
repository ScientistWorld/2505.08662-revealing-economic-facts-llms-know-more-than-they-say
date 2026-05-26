# Recorded Runs

## Focused Core Claim

- Score file: `scoring/scores.json`
- Copy: `scoring/scores_core_claim.json`
- Experiments: `compact_county_statistics_core`,
  `compact_county_business_establishments`
- Job: `4fe038ca-478`
- Scope: 450 counties, business establishments per 100,000 people
- Result: LME Spearman 0.132 versus direct text Spearman -0.126

## Broader Diagnostic

- Score file: `scoring/scores_multivar_7b.json`
- Experiments: `compact_county_statistics_core`,
  `compact_county_business_establishments`
- Job: `c328a3af-81e`
- Scope: 450 counties, six compact public-data variables
- Result: LME beat direct text on business establishments and
  bachelor's-degree share, but not on the six-variable mean.
