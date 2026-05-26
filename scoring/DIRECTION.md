# Research Direction

## Research Problem

The paper studies whether open-weight language models contain useful latent
economic knowledge about named regions and firms that can be used for numeric
data estimation. The benchmark asks for estimates that generalize across
held-out geographic groups and outperform direct numeric text completions.

## Core Contribution

The contribution is to use internal language-model representations as features
for economic-statistic estimation, while preserving a direct comparison to what
the same model says in text. Improvements should stay focused on extracting,
selecting, calibrating, or transferring information from model representations
for numeric entity-level prediction.

## Approach Scope

In-scope work includes alternative prompt formulations, hidden-layer selection,
regularization, dimensionality reduction, calibration, cross-variable transfer,
and robust numeric parsing, as long as the system still uses language-model
representations of the entity-variable prompt as the central information source.

## Out of Bounds

- Replacing the task with a conventional tabular model trained on extra county
  features that are not available to all methods in the benchmark.
- Using external databases or search at prediction time to look up the target
  statistics.
- Treating larger pretrained models or additional labelled datasets as the
  improvement while reporting under the same compact benchmark method name.
- Evaluating by rerunning the method inside `eval/` rather than scoring saved
  prediction artifacts.
