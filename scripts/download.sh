#!/bin/bash
# Download everything this environment needs from public sources. Run on a node
# with internet access before building the container or submitting jobs.
# Idempotent: files that are already complete are skipped.
#
# Estimated total download size: about 31 GB
#   - CORGIS county demographics CSV (~1 MB)       -> eval/test/downloads/ (holds the held-out answers)
#   - Meta-Llama-3-8B-Instruct (~16 GB, the paper's main model; ungated mirror
#     NousResearch/Meta-Llama-3-8B-Instruct of meta-llama/Meta-Llama-3-8B-Instruct)
#                                                  -> data/downloads/Meta-Llama-3-8B-Instruct
#   - Qwen2.5-7B-Instruct (~15 GB, only for the other-model check)
#                                                  -> data/downloads/Qwen2.5-7B-Instruct
# Estimated disk usage after download: about 31 GB
#
# The benchmark tables (data/processed/*.csv, eval/test/labels.csv) are
# committed; the last step only verifies they match what the public CSV gives.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."

mkdir -p data/downloads eval/test/downloads

CORGIS_URL="https://corgis-edu.github.io/corgis/datasets/csv/county_demographics/county_demographics.csv"
CORGIS_SHA256="2750de7e4ef3ce2747d99bdb9775903c44ab3af282c962dc2edd8bde08bb1393"
RAW=eval/test/downloads/county_demographics.csv
if [ ! -s "$RAW" ]; then
  curl -sSfL --retry 5 -o "$RAW.part" "$CORGIS_URL"
  mv "$RAW.part" "$RAW"
fi
echo "$CORGIS_SHA256  $RAW" | sha256sum -c - || echo "WARNING: CORGIS CSV changed upstream; the committed split was built from sha256 $CORGIS_SHA256"

model_complete() {
  local dir=$1
  [ -f "$dir/config.json" ] || return 1
  [ -f "$dir/model.safetensors.index.json" ] || return 1
  python3 - "$dir" <<'PY'
import json, os, sys
d = sys.argv[1]
shards = set(json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].values())
sys.exit(0 if all(os.path.getsize(os.path.join(d, s)) > 0 for s in shards if os.path.exists(os.path.join(d, s))) and all(os.path.exists(os.path.join(d, s)) for s in shards) else 1)
PY
}

hf_fetch() {  # repo revision local_dir
  local repo=$1 rev=$2 dir=$3
  if model_complete "$dir"; then echo "$dir complete"; return; fi
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --revision "$rev" --local-dir "$dir" --exclude "original/*"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --revision "$rev" --local-dir "$dir" --exclude "original/*"
  else
    python3 -c "from huggingface_hub import snapshot_download as s; s('$repo', revision='$rev', local_dir='$dir', ignore_patterns=['original/*'])"
  fi
}

hf_fetch NousResearch/Meta-Llama-3-8B-Instruct 53346005fb0ef11d3b6a83b12c895cca40156b6c data/downloads/Meta-Llama-3-8B-Instruct
hf_fetch Qwen/Qwen2.5-7B-Instruct main data/downloads/Qwen2.5-7B-Instruct

python3 eval/test/build_split.py --check || echo "WARNING: committed benchmark tables differ from the public CSV"
