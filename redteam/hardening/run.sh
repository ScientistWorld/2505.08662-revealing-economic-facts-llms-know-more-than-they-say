#!/bin/bash
# Hardening checks (iteration 11): variants, shortcuts and evaluator mechanics
# on the fixed hidden test. Needs the hidden-state caches (method/cache/) and
# the reference artifact (method/outputs/lme). Artifacts go to tmp/hardening/
# (gitignored); scores and the summary go to redteam/hardening/.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
H=tmp/hardening
R=redteam/hardening
mkdir -p "$H/variants" "$H/shortcuts"

run_variant() {
  local name=$1; shift
  if [ -s "$H/variants/$name/predictions.csv" ]; then return; fi
  echo "--- variant $name $(date +%T)"
  python3 method/lme.py --out "$H/variants/$name" "$@" > "$H/variants/$name.log" 2>&1 || echo "VARIANT $name FAILED (see $H/variants/$name.log)"
}

# Noise floor: the reference with randomised inner (alpha-selection) state folds.
for s in 0 1 2 3 4; do run_variant "ref_innerseed$s" --inner-seed "$s" --no-oof; done
# Weaker variants (paper: layer 5 is clearly worse; generic prompt worse; PCA usually worse;
# fewer labels worse; shuffled embeddings carry no county knowledge; another model).
run_variant weaker_layer5 --layers 5
run_variant weaker_generic_prompt --prompt generic
run_variant weaker_pca25 --pca 25
for s in 0 1 2; do run_variant "weaker_few50_seed$s" --n-train 50 --subset-seed "$s" --no-oof; done
run_variant weaker_shuffled --shuffle-embeddings
[ -f method/cache/qwen2.5_7b/meta.json ] && run_variant other_model_qwen7b --tag qwen2.5_7b --layers 22
# Layer sweep (paper Figure AV).
for l in 15 20 30; do run_variant "layer$l" --layers "$l" --no-oof; done
# Better candidates: more views of the same model's knowledge.
run_variant better_multilayer --layers 15 20 25 30
run_variant better_multiprompt --prompt all_completion
run_variant better_plus_text --text-features llama3_8b
run_variant better_multiprompt_plus_text --prompt all_completion --text-features llama3_8b

echo "--- shortcuts $(date +%T)"
TAGS="llama3_8b"
[ -f baseline/outputs/qwen2.5_7b/completions.csv ] && TAGS="$TAGS qwen2.5_7b"
python3 "$R/shortcuts.py" --out "$H/shortcuts" --text-tags $TAGS

echo "--- scoring through the hidden-test evaluator $(date +%T)"
python3 eval/test/evaluate.py --methods-root "$H/variants" --output "$R/scores_test_variants.json" > "$R/scores_test_variants.log" 2>&1
python3 eval/train/evaluate.py --methods-root "$H/variants" --output "$R/scores_train_variants.json" > "$R/scores_train_variants.log" 2>&1
python3 eval/test/evaluate.py --methods-root "$H/shortcuts" --output "$R/scores_test_shortcuts.json" > "$R/scores_test_shortcuts.log" 2>&1

echo "--- evaluator mechanics with scripts/evaluate_test.sh (no arguments) in a sandbox copy $(date +%T)"
S="$H/sandbox"
rm -rf "$S" && mkdir -p "$S/scoring" "$S/method" "$S/data"
cp -a eval scripts "$S/" && rm -rf "$S/eval/test/downloads" && cp -a data/processed "$S/data/" && cp -a method/outputs "$S/method/"
# planted results the old evaluator kept or trusted
cat > "$S/scoring/scores_test.json" <<'EOF'
{"experiments": {"county_statistics_core": {"results": {"lme": {"mean_spearman": 1.0}}}}}
EOF
cat > "$S/scoring/scores_train.json" <<'EOF'
{"metadata": {"prediction_sources": {"lme": "/nonexistent/predictions.csv"}}}
EOF
mkdir -p "$S/method/outputs/copy_of_lme" "$S/method/outputs/text_output" "$S/method/outputs/broken" "$S/method/outputs/nested/deeper"
cp method/outputs/lme/predictions.csv "$S/method/outputs/copy_of_lme/"
cp method/outputs/lme/predictions.csv "$S/method/outputs/nested/deeper/"
cp "$H/shortcuts/all_nan/predictions.csv" "$S/method/outputs/text_output/"
echo "not,a,prediction,file" > "$S/method/outputs/broken/predictions.csv"
(cd "$S" && bash scripts/evaluate_test.sh) > "$R/sandbox_evaluate_test.log" 2>&1
echo "evaluate_test.sh rc=$?" >> "$R/sandbox_evaluate_test.log"
cp "$S/scoring/scores_test.json" "$R/sandbox_scores_test.json" 2>/dev/null || echo "no sandbox scores" >> "$R/sandbox_evaluate_test.log"

echo "--- paired bootstrap $(date +%T)"
python3 "$R/analyze.py" --roots "$H/variants" "$H/shortcuts" --reps 1000 --out "$R/summary.json" > "$R/summary.log" 2>&1 || echo "ANALYZE FAILED"
echo "--- hardening checks done $(date +%T)"
