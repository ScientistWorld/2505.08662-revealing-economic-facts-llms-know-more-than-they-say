# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper shows that hidden states of open-source LLM prompts contain economic
and financial information that is not fully revealed in the models' direct text
answers.

## Approach

For each entity-variable-year query, the method uses a completion prompt such as
`The unemployment rate in Orange County, California in 2019 was`. It extracts the
hidden state of the prompt's final token from an intermediate LLM layer and fits
a regularized linear regression model to predict the transformed statistic. The
paper's main county setup uses Llama 3 8B-Instruct, the 25th layer, all 4096
hidden dimensions, and no PCA for the baseline LME result. Ridge regularization
is tuned over 50 log-spaced alpha values from `1e-5` to `1e5` with grouped
cross-validation inside the training fold. The headline regional evaluation uses
25 repeats of grouped 5-fold cross-validation, with states as groups for US
counties, and evaluates rank correlation against held-out groups. It also
compares against parsed direct text completions from the same LLM and prompt.

This compact reproduction preserves the computation, but scales the resources:
it uses Qwen2.5-7B-Instruct, public CORGIS-derived county variables, one grouped
5-fold run, and a selected intermediate layer/PCA configuration for the focused
business-establishments benchmark.

## Main Claims

Primary claim: a linear model on LLM hidden states often estimates county,
regional, and firm-level statistics more accurately than the model's own numeric
text output, especially for less common variables.

Secondary claims: small labeled samples can be sufficient; noisy text-output
labels can support transfer to target variables without ground-truth labels; and
the embeddings improve imputation and super-resolution data tasks.
