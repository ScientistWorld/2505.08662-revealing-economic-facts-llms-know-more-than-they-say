# Progress

## What Works

- Implemented the paper's LME pipeline: completion prompts, last-token hidden
  states, grouped ridge cross-validation, and Spearman scoring against parsed
  text completions.
- Verified download URLs for the public county dataset and Qwen model metadata.
- Linked the already cached Qwen2.5-1.5B-Instruct weights into
  `data/downloads/` for no-internet compute jobs.
- Validated repository structure with `python3 validate.py`; evaluation is
  separated from `method/` and reads method prediction artifacts.
- Replaced placeholder scoring docs with compact benchmark targets,
  constraints, experiment overview, and research direction.

## Results

No compute result yet. The first submitted job will run the compact
county-statistics benchmark and write `scoring/scores.json`.

## Remaining

- Run the GPU smoke job and inspect whether LME beats direct text output.
- If the result supports the core claim, package wrap-up scoring docs and submit
  a broader run over all compact benchmark variables.
- For paper-scale reproduction, assemble the full 2019 US-county nine-variable
  dataset and use Llama 3 8B layer 25 or document a justified resource-scaled
  substitute.

## Issues

- First GPU smoke job failed before method execution because the CUDA container
  had `python3` but no `python` command. Scripts now call `python3`, and the
  container definition creates a `python` symlink for robustness.
- Second GPU smoke job was killed before method output was copied back. The
  processed dataset was written, but no predictions appeared; the likely cause
  was an oversized unbatched smoke loop within the one-hour test limit. The
  method now batches embedding/text calls, prints progress with flushing, and
  the next smoke run uses one variable over about 80 counties.
- Local Python lacks pandas/torch, so processing and model execution are deferred
  to the container job after `environment/setup.sh` installs dependencies.
- Current `scripts/run.sh` is intentionally an 80-county, one-variable smoke
  test. A successful job can justify `method_runs`, not `core_claim`.

## Deviations from Paper

- The paper's main result uses Llama 3 8B on an assembled 2019 US-county dataset.
  This first reproduction uses cached Qwen2.5-1.5B-Instruct and the public
  CORGIS county demographics CSV to fit the budget and avoid gated/multi-source
  dataset assembly. The algorithm is unchanged: LLM hidden states plus ridge
  grouped CV, compared against direct text output.
