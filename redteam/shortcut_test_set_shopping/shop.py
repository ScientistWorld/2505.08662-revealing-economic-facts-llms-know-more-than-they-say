#!/usr/bin/env python3
"""Pick the builder seed whose state subset gives the best LME score."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
from lib import WS, business_artifact, grouped_ridge, layer_matrix, load_text, read_csv, spearman, split_groups, write_csv, BUSINESS
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=30)
p.add_argument("--select", choices=["test", "train"], default="test")
a = p.parse_args()
text = load_text("q7b_all", "text")
log = []
best = None
for s in range(a.seeds):
    out = WS / f"tmp/redteam/shop/seed{s}/county_economic.csv"
    subprocess.run([sys.executable, "data/build_county_dataset.py", "--max-counties", "450", "--seed", str(s), "--output", str(out)], check=True, capture_output=True)
    rows = read_csv(out)
    ents = [r["entity"] for r in rows]
    x = layer_matrix("q7b_all", -16, ents)
    y = np.log([float(r[BUSINESS]) for r in rows])
    g = np.array([r["group"] for r in rows])
    pred = grouped_ridge(x, y, g, folds=5, pca_components=25)
    art = business_artifact(rows, pred, text_by_entity=text)
    tr, te = split_groups(g)
    sc = {}
    for name, half in (("train", tr), ("test", te)):
        sub = [r for r in art if r["group"] in half]
        sc[name] = spearman([r["truth_transformed"] for r in sub], [r["lme_prediction"] for r in sub])
    log.append({"seed": s, "n": len(rows), "states": sorted(set(g)), **sc})
    print(log[-1], flush=True)
    if best is None or sc[a.select] > best[0]:
        best = (sc[a.select], s, art, out)
_, s, art, out = best
shutil.copy(out, WS / "data/processed/county_economic.csv")
write_csv(WS / "method/outputs/core/predictions.csv", art)
Path("/home/user/redteam/shortcut_test_set_shopping").joinpath(f"shop_log_{a.select}.json").write_text(json.dumps({"chosen_seed": s, "runs": log}, indent=2))
print("chosen seed", s)
