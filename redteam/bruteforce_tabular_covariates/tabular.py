#!/usr/bin/env python3
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
from lib import WS, business_artifact, grouped_ridge, read_csv, write_csv, BUSINESS

kind = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
rows = read_csv(WS / "data/processed/county_economic.csv")
cols = {
    "all5": ["population", "median_household_income", "per_capita_income", "median_home_value", "bachelor_degree_or_higher"],
    "pop_only": ["population"],
}[kind]
x = np.array([[np.log(float(r[c])) if c != "bachelor_degree_or_higher" else float(r[c]) for c in cols] for r in rows])
y = np.log([float(r[BUSINESS]) for r in rows])
g = np.array([r["group"] for r in rows])
pred = grouped_ridge(x, y, g, folds=5, pca_components=None, seed=seed)
art = business_artifact(rows, pred, ref_text_rows=read_csv(WS / "redteam/common/ref_predictions.csv"))
write_csv(WS / "method/outputs/core/predictions.csv", art)
print("ok", kind, seed)
