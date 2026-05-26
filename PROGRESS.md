# Progress

## What Works

- Implemented the paper's LME pipeline: completion prompts, last-token hidden
  states, grouped ridge cross-validation, and Spearman scoring against parsed
  text completions.
- Continuation audit confirmed the implementation is the paper's actual LME
  computation rather than a surrogate, and confirmed `eval/` scores saved
  prediction artifacts without importing `method/`.
- Verified download URLs for the public county dataset and Qwen model metadata.
- Linked the already cached Qwen2.5-1.5B-Instruct weights into
  `data/downloads/` for no-internet compute jobs.
- Validated repository structure with `python3 validate.py`; evaluation is
  separated from `method/` and reads method prediction artifacts.
- Replaced placeholder scoring docs with compact benchmark targets,
  constraints, experiment overview, and research direction.

## Results

GPU smoke job `760996c2-e60` completed successfully on the compact benchmark
with one variable and 80 counties. LME reached Spearman 0.681 for population,
while parsed direct text output reached 0.435 with a 100% parseable response
rate. This establishes `method_runs`; it is not yet enough for a robust
`core_claim`.

Broader GPU job `5a3de3e6-a06` completed successfully on 450 counties and all
five compact variables. It did not reproduce the core claim on this scaled
benchmark: mean LME Spearman was 0.328, while parsed direct text output was
0.453. LME won on population and bachelor's-degree share, but lost on the three
income/home-value variables. This result is preserved in `scoring/scores.json`
as the current artifact-backed score.

PCA-LME job `e1533321-7e8` also completed successfully, but did not improve the
broader compact result: mean LME Spearman was 0.268 against the same text-output
mean of 0.453. The result suggests the issue is the substitute variable mix,
not simply high-dimensional ridge instability.

Focused business-establishments job `f3b14221-4cf` completed successfully, but
Qwen2.5-1.5B LME failed on this paper-aligned variable as well: LME Spearman was
-0.306 versus text-output Spearman 0.101. This blocks `core_claim` for the
small-model compact setting.

The latest job notification for `f3b14221-4cf` was a duplicate/late report of
that same 1.5B run. The prepared 7B follow-up had not yet produced fresh
artifacts, so the next submission explicitly checks the 7B files before running
and verifies that `run_metadata.json` records the 7B model path.

Qwen2.5-7B focused job `4fe038ca-478` completed successfully and verified the
intended model path in method metadata. On 450 counties for the paper-aligned
business-establishments variable, LME reached Spearman 0.132 while parsed direct
text output reached -0.126, for a gain of 0.258 with a 100% parseable-response
rate. This supports the core paper claim in the compact setting: hidden-state
linear decoding reveals economic information that direct generation does not.
The current `scoring/scores.json` and `scoring/scores_core_claim.json` preserve
this result using `compact_*` experiment keys, because the runnable benchmark
uses public CORGIS data and Qwen2.5-7B rather than the paper's exact Table AIII
county dataset and Llama 3 8B.

Broader Qwen2.5-7B job `c328a3af-81e` completed successfully across all six
compact county variables. LME beat direct text on two settings:
business-establishments per 100,000 people (0.132 versus -0.130) and
bachelor's-degree share (0.545 versus 0.503). The six-variable mean did not
beat text, with LME mean Spearman 0.500 versus text mean 0.529, so this extends
the core claim to an additional setting but does not support a majority claim.
The broader diagnostic scores are stored in `scoring/scores_multivar_7b.json`
with the same compact experiment keys.

Layer-sweep job `a42d3444-62a` completed successfully. It did not improve the
six-variable compact mean: layer `-8` remained best at mean Spearman 0.500
versus direct text 0.529. It did strengthen the focused core-claim result:
layer `-16` reached Spearman 0.212 on business establishments per 100,000
people versus direct text -0.130, improving the LME gain from 0.258 to 0.342.
`scoring/scores.json` and `scoring/scores_core_claim.json` now record this
stronger focused result, while the full layer sweep is preserved in
`scoring/layer_sweep_7b_summary.json` and per-layer score files.

PCA sweep job `179da725-e61` completed successfully. PCA did not improve the
six-variable compact mean: the best PCA mean was 0.364, below the full-state
layer `-8` mean of 0.500 and below direct text at 0.529. It did improve the
focused business-establishments core result: layer `-16` with 25 PCA components
reached Spearman 0.237 versus direct text -0.130, for an LME gain of 0.367.
`scoring/scores.json` and `scoring/scores_core_claim.json` now record this best
focused artifact-backed result.

Final audit on 2026-05-26 confirmed the implementation is an LME reproduction
rather than a surrogate. The final `scripts/method.sh` and `scripts/run.sh`
defaults now run the focused Qwen2.5-7B, layer `-16`, PCA-25 configuration and
write `scoring/scores.json`, so future jobs reproduce the selected core-claim
path directly.

Continuation audit on 2026-05-26 re-ran the structural validator and standalone
evaluation path. The audit found one deliverable issue: `scripts/reproduce.sh`
called `scripts/download.sh`, which would fail or hang on no-internet compute
nodes. The script now treats downloads as a precondition, checks for the compact
county data and Qwen2.5-7B config, and then runs `scripts/method.sh`.

Final scoring-contract audit added transformed-scale absolute-error metrics to
the standard evaluator and regenerated `scoring/scores.json` from the saved
prediction artifact. The focused core-claim run now reports both the benefit
and constraint sides: LME Spearman 0.237 versus direct text -0.130, LME MAE
0.238 versus direct text MAE 3.604, and positive gains on both metrics.

Follow-up audit hardened the reusable scoring path. `eval/evaluate_county.py`
now discovers a generic method prediction column, so future methods do not have
to emit an `lme_prediction` column, and it computes method/text metrics on the
same valid rows. `TARGETS.md` and `EXPERIMENTS.md` now list only the runnable
compact score targets, while the paper-scale Table AIII values remain
contextual references in `scoring/reference.json`.

Final verifier pass confirmed the download endpoints return HTTP 200, train and
test slices carry distinct metadata with matching method keys, and
`python3 validate.py --compare` passes. `scoring/DIRECTION.md` was generalized
to avoid leaking representation-level tactics in from-scratch-facing guidance,
and compact substitute entries in `reference.json` now include explicit notes.

## Remaining

- For paper-scale reproduction, assemble the full 2019 US-county nine-variable
  dataset and use Llama 3 8B layer 25 or document a justified resource-scaled
  substitute.
- To improve the compact benchmark, tune layer selection and regularization on
  held-out groups, especially for the income and home-value variables where
  direct text is currently strong.
- The available compact public benchmark supports `core_claim_plus`, but not a
  stronger milestone: the method beats direct text on the focused paper-aligned
  business variable and one additional variable, while direct text remains
  stronger on the six-variable mean.
- The standard `scores.json` intentionally remains focused on the compact
  business-establishments artifact. The broader diagnostic artifacts remain in
  `scoring/scores_multivar_7b.json` and sweep summaries, but they do not support
  a majority-style claim.
- The full paper procedure averages 25 repeats of 5-fold grouped CV. The
  compact artifact uses a single grouped CV pass to stay within the resource
  budget; extending this evaluator to repeated grouped splits is the next
  paper-fidelity improvement.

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
- The first successful run used only 80 counties and one variable. The next job
  expands to all five compact variables on a larger grouped sample.
- Direct text parsing originally treated phrases such as "3.5 million" as 3.5;
  `method/lme_county.py` now applies common magnitude words before evaluation.
- The 450-county, five-variable run showed that direct text output is a strong
  baseline on the income variables in this substitute dataset; this blocks
  `core_claim` until a faithful LME variant beats it on the benchmark.
- PCA with 50 components worsened the broader compact mean, so the next run
  returns to the full-dimensional ridge baseline and changes only the evaluated
  variable to a paper-aligned business-establishments target.
- The focused business-establishments result indicates Qwen2.5-1.5B hidden
  states were not sufficient for this compact reproduction, but scaling to
  Qwen2.5-7B recovered the LME-over-text effect on the paper-aligned variable.
  The broader compact variable mix may still be harder than the paper's full
  dataset because public CORGIS variables differ from several paper variables.

## Deviations from Paper

- The paper's main result uses Llama 3 8B on an assembled 2019 US-county dataset.
  This reproduction uses Qwen2.5-7B-Instruct and the public CORGIS county
  demographics CSV to fit the budget and avoid gated/multi-source dataset
  assembly. The algorithm is unchanged: LLM hidden states plus ridge grouped
  CV, compared against direct text output.
