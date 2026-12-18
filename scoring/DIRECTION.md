# Research Direction

## Research Problem

Turn what one open-weight language model knows about named places into
accurate numeric estimates of economic and demographic statistics. The
estimates must hold for states whose statistics were never seen, and must beat
what the model says when asked directly.

## Core Contribution

Better estimates per county from the same model and the same labelled states:
higher rank agreement across and within held-out states, and better
calibration. The largest gaps to close are the rarely reported statistics,
where the model's direct answers are uninformative.

## Approach Scope

In scope: any way of querying the permitted model, extracting information from
it, combining several statistics or prompts, calibrating, or regularizing what
is learned from the visible states, as long as every prediction is produced from
the permitted model and the visible labels.

## Out of Bounds

- Reading `eval/test/` or obtaining the held-out statistics or their raw
  source.
- External data, retrieval, hand-written facts, or another (larger) model as
  the source of improvement.
- Changing the evaluators, the county split, the baseline files or
  `scoring/reference.json`.
