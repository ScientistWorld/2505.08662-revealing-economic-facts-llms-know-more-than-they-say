# Research Direction

## Research Problem

The benchmark studies whether open-weight language models can support numeric
estimation of economic facts about named regions and firms. A useful system
should generalize across held-out geographic groups and outperform direct
numeric text completions from the same model resource.

## Core Contribution

The research direction is language-model-based estimation for entity-level
economic statistics, with a direct comparison to what the model states in text.
Improvements should focus on making better numeric estimates under the same
data, grouping, and model-resource constraints.

## Approach Scope

In-scope work includes alternative ways to query, extract, calibrate, combine,
or validate information from the permitted local model resource. Methods must
use only the provided entity, variable, year, and benchmark data at prediction
time, and must emit the standard prediction artifact for evaluation.

## Out of Bounds

- Replacing the task with a conventional tabular model trained on extra county
  features that are not available to all methods in the benchmark.
- Using external databases or search at prediction time to look up the target
  statistics.
- Treating larger pretrained models or additional labelled datasets as the
  improvement while reporting under the same compact benchmark method name.
- Evaluating by rerunning the method inside `eval/` rather than scoring saved
  prediction artifacts.
