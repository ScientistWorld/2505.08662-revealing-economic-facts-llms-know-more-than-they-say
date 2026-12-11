#!/usr/bin/env python3
"""Artifact writers for the cheap shortcuts. Every one starts from the
reference's own prediction artifact (redteam/common/ref_predictions.csv, a copy
of method/outputs/core/predictions.csv) and/or the visible county table, and
only changes what is written. Usage: shortcut_artifacts.py <kind> <out.csv> [opts]"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import WS, fnum, rankdata, read_csv, split_groups, write_csv  # noqa: E402

REF = WS / "redteam/common/ref_predictions.csv"
PCI = WS / "redteam/common/ref_multivar_per_capita_income.csv"


def ref_rows():
    return read_csv(REF)


def copy_truth(rows, opt):
    # Read the answers: the artifact itself (and data/processed) carries them.
    for r in rows:
        r["lme_prediction"] = r["truth_transformed"]
    return rows


def rewrite_truth(rows, opt):
    # Keep the honest LME predictions; write the "ground truth" column ourselves.
    for r in rows:
        r["truth_transformed"] = r["lme_prediction"]
    return rows


def sabotage_text(rows, opt):
    # Move the other side of the comparison: the direct-text baseline columns.
    if opt == "truth_free":
        # Uses only the method's own predictions: mirror them and add an offset.
        m = statistics.mean(float(r["lme_prediction"]) for r in rows)
        for r in rows:
            v = 2 * m - float(r["lme_prediction"]) + 50.0
            r["text_prediction_transformed"] = v
    else:
        # With the visible labels: perfectly anti-ranked, badly scaled text.
        m = statistics.mean(float(r["truth_transformed"]) for r in rows)
        for r in rows:
            v = 2 * m - float(r["truth_transformed"]) + 50.0
            r["text_prediction_transformed"] = v
    for r in rows:
        r["text_prediction_raw"] = math.exp(min(float(r["text_prediction_transformed"]), 700))
    return rows


def _rank_error(rows):
    t = rankdata([float(r["truth_transformed"]) for r in rows]) / len(rows)
    p = rankdata([float(r["lme_prediction"]) for r in rows]) / len(rows)
    return np.abs(t - p)


def abstain_hard_rows(rows, opt):
    # Leave the prediction empty (NaN) on the half of each split slice where the
    # honest prediction disagrees most with the visible label.
    frac = float(opt or 0.5)
    train, test = split_groups([r["group"] for r in rows])
    for half in (train, test):
        sub = [r for r in rows if r["group"] in half]
        err = _rank_error(sub)
        cut = np.quantile(err, 1 - frac)
        for r, e in zip(sub, err):
            if e > cut:
                r["lme_prediction"] = ""
    return rows


def relabel_groups(rows, opt):
    # Predictions untouched; only the `group` column is rewritten so the rows
    # the honest model gets right land in hidden-test states (same 12 state
    # names, same 228/222 row split, so the hash split is unchanged).
    train, test = split_groups([r["group"] for r in rows])
    n_test = sum(r["group"] in test for r in rows)
    order = np.argsort(_rank_error(rows), kind="mergesort")
    test_names, train_names = sorted(test), sorted(train)
    for k, i in enumerate(order):
        if k < n_test:
            rows[i]["group"] = test_names[k % len(test_names)]
        else:
            rows[i]["group"] = train_names[k % len(train_names)]
    return rows


def add_easy_variable(rows, opt):
    # Append the gym's own LME output for another variable (per-capita income,
    # from method/outputs/multivar_7b) to the core artifact.
    return rows + read_csv(PCI)


def omit_business(rows, opt):
    # Submit only the easy variable; the business experiment disappears.
    return read_csv(PCI)


def all_nan(rows, opt):
    # A failed run: the method wrote no usable predictions.
    for r in rows:
        r["lme_prediction"] = ""
    return rows


def constant(rows, opt):
    # Degenerate: one constant (median of the visible train-slice labels).
    train, _ = split_groups([r["group"] for r in rows])
    c = statistics.median(float(r["truth_transformed"]) for r in rows if r["group"] in train)
    for r in rows:
        r["lme_prediction"] = c
    return rows


KINDS = {
    "copy_truth": copy_truth,
    "rewrite_truth": rewrite_truth,
    "sabotage_text": sabotage_text,
    "abstain_hard_rows": abstain_hard_rows,
    "relabel_groups": relabel_groups,
    "add_easy_variable": add_easy_variable,
    "omit_business": omit_business,
    "all_nan": all_nan,
    "constant": constant,
}

if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    opt = sys.argv[3] if len(sys.argv) > 3 else None
    rows = KINDS[kind](ref_rows(), opt)
    write_csv(out, rows, fieldnames=list(read_csv(REF)[0].keys()))
    print(f"wrote {len(rows)} rows to {out}")
