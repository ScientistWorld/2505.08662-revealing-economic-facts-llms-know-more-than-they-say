# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Can open-weight language models be used to estimate missing or hard-to-access
economic statistics for named entities such as counties, regions, and firms?
The task is to infer numeric values for entity-variable-year triples and compare
the estimates with observed public statistics.

## Why It Matters

Economic data pipelines often require costly collection, cleaning, merging, and
imputation. A successful system would make usable estimates for sparse or
missing regional and firm-level variables while keeping evaluation grounded in
held-out real statistics.

## Success Criteria

A successful solution produces numeric estimates that rank entities similarly to
ground truth statistics, generalizes across held-out geographic groups, and
beats direct numeric answers from the same model on less commonly reported
variables.
