# Evaluation

## Metrics

The primary metric is Spearman rank correlation between transformed ground-truth
values and transformed predictions for each variable. Higher is better. The
headline score is the mean Spearman correlation across variables. A comparison
metric, `spearman_gain_vs_text`, measures the improvement over parsed direct text
answers. `text_response_rate` records how often direct answers could be parsed
as numeric values.

## Baselines and Targets

The main baseline is direct numeric text output from the same prompted language
model. The target level comes from the paper's US county Table AIII: mean
Spearman 0.531 for direct text output and 0.692 for the best reported system
across nine county variables.

## Evaluation Protocol

For regional data, splits must be grouped by state so no state appears in both
train and test folds. Evaluation reads prediction artifacts and does not rerun
the method. Prediction artifacts must include the transformed ground truth,
method predictions, parsed direct-text predictions, and direct-text parse
coverage so the evaluator can score both the benefit metric and the comparison
constraint without importing `method/`.

The paper's US-county Table AIII applies variable-specific transformations:
population, median monthly two-bedroom rent, GDP per capita, and business
establishments per 100,000 people are log transformed; life expectancy,
unemployment rate, personal income per capita, mortgage delinquency share, and
population change are not transformed. The compact county benchmark uses the
same principle with the transform map in `data/processed/county_variables.csv`.
