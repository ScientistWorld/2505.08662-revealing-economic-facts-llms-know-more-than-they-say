# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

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
Spearman 0.531 for direct text output and 0.692 for the proposed LME system
across nine county variables.

## Evaluation Protocol

For regional data, splits must be grouped by state so no state appears in both
train and test folds. Evaluation reads prediction artifacts and does not rerun
the method. Numeric variables use the same transformations used during training:
log for skewed positive level variables and no transform for percentage variables
in the compact county benchmark.
