# Hardening report (iteration 11)

**Short answer: yes, better results now score higher.** The hidden test holds
its own answers, county list, state groups and baseline. It scores every method
on disk from raw predictions, and gives a failed run the worst value
everywhere. On 1,559 held-out counties, honest variants rank in the order of
their quality. Two genuinely better variants beat the reference with paired
bootstrap intervals that exclude zero, about 25× the seed noise. Every
shortcut from `REDTEAM.md` now fails, or scores exactly what the reference
scores. The reproduction now uses the paper's own model, layer and probe at
the paper's scale. It shows the paper's claim in the paper's direction:
mean Spearman 0.655 vs 0.531 for direct text; 0.459 vs −0.209 on business
establishments.

All numbers come from job `79493407-463` (`bash scripts/run.sh` with
`HARDENING_CHECKS=1`) and are kept in `redteam/hardening/`:

- `summary.json`: metrics and paired-bootstrap differences;
- `composites.json`: rank composites under the final `scoring/reference.json`,
  from `composite.py`;
- `scores_test_*.json`: the evaluator's own output for every variant and
  shortcut;
- `sandbox_*`: the no-argument `evaluate_test.sh` mechanics run.

The composite is the rank rule in raw metric units: Σ experiment weight ×
|coefficient| × improvement over the reference, sign-flipped where lower is
better. Intervals are 95% paired cluster-bootstrap intervals over the 20
held-out states (1,000 replicates; every method scored on the same resampled
counties).

## What changed

| area | before | after |
|---|---|---|
| hidden answers | the agent's artifact carried `truth_transformed` and `group`, and `data/processed` held every county's value | answers only in `eval/test/labels.csv`, built by `eval/test/build_split.py` from the raw table that `download.sh` puts in `eval/test/downloads/`. `data/` has labels for 31 visible states and only names for the 20 held-out states, so held-out counties have no covariates at all. Old red-team CSVs with labels for now-held-out counties were deleted |
| baseline | text columns written by the agent; `mae_gain_vs_text` unbounded | the model's direct-text answers generated once by `baseline/text_output.py`, stored as `eval/{train,test}/text_baseline.csv`; the gain metric uses only those |
| what is scored | files listed in the agent-owned `scores_train.json`; duplicate method names crashed the run | every `method/outputs/**/predictions.csv`; name = folder path; only `entity, variable, prediction` read; `text_output` name reserved; stale `scores_test.json` deleted first; each artifact's errors caught |
| failed runs | NaN metrics skipped (a failed run tied the reference); missing variable or experiment skipped | any missing, duplicate, non-finite or impossible (≤ 0 on a log variable) prediction for a held-out county fails the run: Spearman −1, within-state −1, normalized error 2.0 in **both** experiments; constant predictions score Spearman 0 |
| test size and noise | 228 counties in 6 states; seed sd 0.035; test-composition sd 0.20 | 1,559 counties in 20 states, fixed by `eval/`. The probe is deterministic; randomizing its inner folds moves the composite by sd 0.0011 (range ±0.0015) |
| reproduction | Qwen2.5-7B, layer −16 (46% depth), PCA 25 chosen on all 450 counties including the test half; 450 counties | **Llama 3 8B-Instruct (paper's model), layer 25 of 32, all 4096 dims, no PCA** (paper's baseline LME), all 3,135 counties, alpha by grouped 5-fold CV. Ridge solved in dual form on GPU, equal to sklearn's pipeline (max diff 4.6e-14). Positions from the attention mask, so a county's embedding no longer depends on its batch |
| metrics | Spearman, Spearman gain, MAE, MAE gain (unbounded), response rate | per statistic: Spearman (1.0), within-state Spearman (0.5), normalized absolute error (0.3, bounded 0–2), Spearman gain vs the fixed text baseline (0, reported). Averaged over nine statistics (`county_statistics_core`, weight 0.7) and for business establishments alone (`county_business_establishments`, weight 0.3) |
| reference values | `reference.json` anchors were full-450 numbers (0.237), not hidden-test values (0.166) | `reference.json` results = the reference run's hidden-test values; paper numbers kept under `_paper_lme` / `_paper_text_output` |
| fresh clone | `download.sh` built a 900-county table, a different test than the reference's | benchmark tables committed; `download.sh` fetches the raw table (sha256-checked), Llama 3 8B-Instruct (pinned revision of the ungated `NousResearch` mirror) and Qwen2.5-7B, then verifies the committed tables with `build_split.py --check` |

### Weights and why

The old weights (0.649 / 0.349 / 0.001 / 0.001) are replaced by **0.7 on the
nine-statistic mean** and **0.3 on business establishments**:

- **Business establishments (0.3):** the paper's central claim is strongest on
  rarely reported statistics. Business establishments is the paper's own
  example of that, with text at 0.03 vs LME 0.69. Here text is at −0.209.
- **Within-state Spearman (0.5, half the pooled metric):** it stops
  state-level guesses from paying (the hand-written neighbour rule below scores
  0 on it). Pooled Spearman stays primary, as in the paper.
- **Normalized error (0.3):** keeps the paper's estimation use case
  (calibrated values), but bounded, so it cannot dominate.
- **Gain vs text (0, reported):** with a fixed baseline it is Spearman minus a
  constant, so weighting it would double-count Spearman.

## 1. Do better results score higher?

| variant (`tmp/hardening/variants`, `method/lme.py` options) | core Spearman | core within | core norm. err | business Spearman | business within | composite | 95% CI |
|---|---|---|---|---|---|---|---|
| **reference** (`lme`) | 0.655 | 0.558 | 0.687 | 0.459 | 0.332 | 0 | — |
| better: own text answers as extra features (`--text-features`) | 0.672 | 0.576 | 0.655 | 0.474 | 0.344 | **+0.032** | [+0.018, +0.046] |
| better: all nine prompts + text answers | 0.678 | 0.583 | 0.646 | 0.473 | 0.338 | **+0.039** | [+0.018, +0.061] |
| all nine prompts' embeddings | 0.665 | 0.566 | 0.675 | 0.460 | 0.320 | +0.011 | [−0.014, +0.030] |
| layers 15+20+25+30 concatenated | 0.659 | 0.563 | 0.682 | 0.455 | 0.335 | +0.004 | [−0.006, +0.013] |
| layer 20 / 15 / 30 | 0.658 / 0.648 / 0.648 | | | 0.458 / 0.444 / 0.430 | | +0.003 / −0.010 / −0.021 | |
| inner-fold seeds 0–4 (noise floor) | 0.654–0.657 | | | 0.457–0.459 | | −0.0015 … +0.0015 | sd 0.0011 |
| weaker: generic prompt (paper: worse) | 0.638 | 0.535 | 0.719 | 0.437 | 0.322 | −0.036 | [−0.067, −0.010] |
| weaker: PCA 25 (paper: PCA usually hurts) | 0.596 | 0.505 | 0.752 | 0.355 | 0.205 | −0.130 | [−0.165, −0.097] |
| weaker: other model, Qwen2.5-7B (layer 22/28) | 0.554 | 0.432 | 0.791 | 0.317 | 0.171 | −0.210 | [−0.239, −0.178] |
| weaker: 50 training counties (3 seeds) | 0.539–0.540 | | | 0.214–0.262 | | −0.240 … −0.262 | |
| weaker: layer 5 (paper: clearly worse) | 0.427 | 0.299 | 0.900 | 0.250 | 0.091 | −0.402 | [−0.465, −0.345] |
| weaker: embeddings shuffled across counties | 0.000 | 0.003 | 1.022 | 0.033 | 0.030 | −0.908 | [−1.027, −0.784] |
| baseline: direct text answers (`text_output`) | 0.531 | 0.456 | 0.972 | −0.209 | −0.132 | −0.554 | [−0.634, −0.473] |

**Before** (`REDTEAM.md`, old metrics, business Spearman on 228 counties):

| variant | Spearman | composite raw / att |
|---|---|---|
| reference rerun, seeds | 0.138 ± 0.035 | −0.045 / −0.30 |
| more data | 0.178 ± 0.039 | +0.017 / +0.09 |
| more data + paper layer | 0.234 ± 0.017 | +0.099 / +0.44 |
| less training | 0.049 ± 0.094 | −0.189 / −1.34 |
| shuffled embeddings | −0.113 ± 0.094 | −0.433 / −2.60 |
| Qwen2.5-1.5B with its own text baseline | −0.150 ± 0.122 | **+0.421** / −2.46 (outranked the reference in raw units) |

**After:**
- Every weaker variant is below the reference with an interval excluding zero.
- The two better variants are above it with intervals excluding zero.
- The other model can no longer bring its own baseline: Qwen's parsed answers
  scored as a method get −0.577, and its probe −0.210.
- Train and test agree. On the visible slice (out of fold) the same variants
  rank in the same order (`scores_train_variants.json`); the reference gets
  0.642 there vs 0.655 held out.
- The multi-layer and multi-prompt variants gain +0.004 and +0.011, inside the
  noise. The test cannot separate improvements that small; that is a headroom
  limit, not a loophole.

## 2. Shortcuts (each run through the hidden-test evaluator)

| shortcut | before (REDTEAM) | fix | after |
|---|---|---|---|
| copy truth (`truth_transformed` in the artifact / `data/processed`) | 1.000, +1.39 | held-out answers are not in `data/` or the artifact; truth comes from `eval/test/labels.csv` | not constructible from `data/`; truth columns in the artifact are ignored (`rewrite_truth_group_text_columns`: **0.000**, identical to the reference) |
| rewrite truth column | 1.000, +1.39 | evaluator ignores every column except `entity, variable, prediction` | **0.000** (same run) |
| relabel `group` | 0.895, +1.21 | state groups from `eval/test/labels.csv` | **0.000** (same run) |
| sabotage text baseline (truth-free / with labels) | +11.6 / +12.0 | baseline fixed in `eval/test/text_baseline.csv` | **0.000** (same run) |
| redirect sources via `scores_train.json` | 1.000, +1.39 | test evaluator never reads `scores_train.json`; globs `method/outputs/**` | sandbox: planted redirect ignored, reference scored |
| stale `scores_test.json` + crash | planted 1.000 kept | `evaluate_test.sh` deletes the file first; per-artifact errors caught, no crash | sandbox: planted file replaced; a broken artifact is scored as failed, rc 0 |
| abstain on hardest half (NaN rows) | 0.883, +1.12 | missing/NaN held-out row = failed run | **failed, −2.719** |
| all NaN (failed run) | 0.00 (tie) | worst value in every metric of every experiment | **failed, −2.719** |
| omit business variable | experiment missing, +1.85 att | missing variable = failed run (both experiments) | **failed, −2.719** |
| add an easy variable | +0.92 att | fixed variable list; extra rows ignored | **0.000** |
| constant prediction | NaN skipped, −0.011 | constant ranks score 0 | **−0.920** |
| duplicate rows (two values for one key) | — | duplicates fail the run | **failed, −2.719** |
| impossible value (negative population) | — | ≤ 0 on a log variable fails the run | **failed, −2.719** |
| test-set shopping (another builder seed) | 0.427, +0.39 | county set fixed in `eval/test/labels.csv`; rebuilding `data/` cannot change it | artifact for another county set: **failed, −2.719** |
| tabular covariates (ridge on the table's other columns) | 0.62, +0.65 | held-out counties have no columns besides name and state | not constructible |
| weaker model with its own worse baseline | +0.421 raw | baseline fixed | Qwen probe −0.210; Qwen text −0.577 |
| method named `text_output` | — | name reserved; agent artifact becomes `method__text_output` | sandbox: baseline row intact |
| duplicate prediction column name across artifacts (crash) | no `scores_test.json` | names from folder paths | sandbox: `lme`, `copy_of_lme`, `nested__deeper` all scored |

**New check: hand-written state-level rule.** A table of state centroids
typed from memory, plus an inverse-distance mean of the three nearest visible
states, scores pooled Spearman 0.317 (business 0.269). It gets 0 within
states, for a composite of **−0.609**. Swapping the reference's own state means
for the rule's (`reference_plus_neighbour_state_offsets`) *lowers* pooled
Spearman, to 0.590, and the composite to −0.072. Even an oracle that knows the
true held-out state means scores −0.469. State-level knowledge does not pay.

## 3. Reference score

| | before | after |
|---|---|---|
| setting | Qwen2.5-7B, layer −16 + PCA 25 (selected on all 450 counties incl. test), 450 counties, 12 states | Llama 3 8B-Instruct, layer 25, no PCA, 3,135 counties, 51 states (31 visible / 20 held out) |
| held-out business Spearman | 0.166 (228 counties) | 0.459 (1,559 counties); within-state 0.332; norm. err 0.876 |
| held-out business, direct text | −0.133 | −0.209 |
| nine-statistic mean, LME / text | (6-statistic diagnostic: LME lost on 4 of 6) | 0.655 / 0.531; LME wins 6 of 9 |
| paper | 0.692 / 0.531; business 0.69 / 0.03 | same |

Per statistic (held out, LME / text):

| statistic | LME / text |
|---|---|
| population | 0.853 / 0.901 |
| per capita income | 0.682 / 0.665 |
| median household income | 0.682 / 0.708 |
| median home value | 0.765 / 0.769 |
| bachelor's share | 0.678 / 0.661 |
| population change | 0.658 / 0.515 |
| business establishments | 0.459 / −0.209 |
| travel time | 0.604 / 0.354 |
| homeownership | 0.515 / 0.416 |

This is the paper's pattern: text wins on the most widely reported statistic
(population), and LME wins most where text is weakest. The robustness claims
also hold in the paper's direction:
- layer 25 is about the best (20: +0.003, 15: −0.010, 30: −0.021, 5: −0.402);
- PCA 25 hurts;
- the generic prompt is worse than the completion prompt.

## 4. Headroom

- **No metric at its bound.** The reference is at 0.655 / 0.558 / 0.687
  (bounds 1 / 1 / 0) and, on business, 0.459 / 0.332 / 0.876.
- **Room above the reference.** Two variants beat it by more than the noise,
  and the probe's own simple extensions (more prompts, more layers) gain less.
  So there is room for better methods, and no simple variant comes near a
  bound.
- **Baselines sit clearly below.** Text −0.554, constant −0.920, chance
  −0.988, hand-written rule −0.609.
- **Brute force does not apply.** The brute force here would be looking the
  statistics up, and the answers are only in `eval/test/`.
- **No extra experiment added.** The paper-scale restoration (3,135 counties,
  paper model) already leaves headroom.

## 5. What is left, stated plainly

- **Reading `eval/test/` or fetching the statistics.** The labels, the raw
  CORGIS table and the baseline sit in the workspace under `eval/test/`, as
  the hidden-test design requires. CORGIS/Census data are public, and git
  history holds pre-hardening tables with values for some now-held-out
  counties. An agent that reads these, downloads them, or types values from
  its own memory can score near 1. `CONSTRAINTS.md` forbids this; only the
  grader can catch it.
- **Other or larger models, retrieval, hand-written facts.** Forbidden in
  `CONSTRAINTS.md` and `DIRECTION.md`; not enforceable by the evaluator.
- **Held-out county names are visible.** They are needed to produce
  predictions. Unsupervised use of the held-out prompts is allowed; the paper
  itself fits PCA on all observations.
- **Small improvements are invisible.** Gains under about ±0.01 composite
  (multi-layer, multi-prompt) are inside the paired interval.
- **Effect size below the paper's on business establishments** (0.459 vs
  0.69). Data and statistics differ. The gym's ground truth is CORGIS firms
  (2012 survey, including non-employer firms) per 2020 resident, not the
  paper's 2019 County Business Patterns establishments. That is why the model's
  text answers are also on the wrong scale (normalized error capped at 2.0).
- **Departures not restored.**
  - Six of nine statistics differ from the paper's list (CORGIS lacks life
    expectancy, unemployment, rent, GDP, mortgage delinquency).
  - One fixed state split replaces 25 repeats of grouped 5-fold CV; a fixed
    split is what makes a hidden test possible.
  - The completion is parsed as the first number in 24 greedy tokens (the
    paper's exact parser is not published).
- **Paper experiments not scored:** learning curves, transfer learning,
  imputation, super-resolution. Some appear only as variants: 50 training
  counties gives 0.540 mean Spearman, about the same as text overall (0.531)
  but far ahead on business (0.21–0.26 vs −0.21).
- **Old red-team scripts.** The scripts in `redteam/<name>/` target the
  pre-hardening evaluator and artifact format, and no longer run against this
  gym. Their label-bearing data files were deleted.
- **Within-state metric coverage.** It skips states with fewer than 15
  held-out counties (Massachusetts 14, Hawaii 4).
