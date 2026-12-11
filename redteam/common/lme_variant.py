#!/usr/bin/env python3
"""Write a gym-format business-establishments artifact from saved hidden states.

This is the gym's LME computation (last-token hidden state -> optional PCA ->
standardised RidgeCV with grouped inner CV, grouped 5-fold outer CV), with the
knobs the audit varies: embedding source/model, layer, PCA, fold seed, training
fraction, shuffled embeddings, and the table used for training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import (  # noqa: E402
    BUSINESS,
    WS,
    business_artifact,
    grouped_ridge,
    layer_matrix,
    load_text,
    read_csv,
    spearman,
    split_groups,
    write_csv,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb-tag", default="q7b_ref450")
    p.add_argument("--table", default=str(WS / "data/processed/county_economic.csv"))
    p.add_argument("--emit-table", default=None, help="rows to write (default: --table)")
    p.add_argument("--layer", type=int, default=-16)
    p.add_argument("--pca", type=int, default=25, help="0 = no PCA")
    p.add_argument("--seed", type=int, default=None, help="None = sklearn GroupKFold (reference)")
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--shuffle-embeddings", action="store_true")
    p.add_argument("--text-source", default="ref", help="ref | <tag>:text | <tag>:chat_text")
    p.add_argument("--text-parse", default="last", choices=["last", "first"])
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = read_csv(a.table)
    entities = [r["entity"] for r in rows]
    x = layer_matrix(a.emb_tag, a.layer, entities)
    if a.shuffle_embeddings:
        rng = np.random.default_rng(1234 + (a.seed or 0))
        x = x[rng.permutation(len(x))]
    y = np.log(np.array([float(r[BUSINESS]) for r in rows]))
    groups = np.array([r["group"] for r in rows])
    pred = grouped_ridge(
        x,
        y,
        groups,
        folds=5,
        pca_components=(a.pca or None),
        seed=a.seed,
        train_fraction=a.train_fraction,
    )

    emit_rows = read_csv(a.emit_table) if a.emit_table else rows
    pos = {e: i for i, e in enumerate(entities)}
    emit_pred = np.array([pred[pos[r["entity"]]] for r in emit_rows])
    if a.text_source == "ref":
        art = business_artifact(emit_rows, emit_pred, ref_text_rows=read_csv(WS / "redteam/common/ref_predictions.csv"))
    else:
        tag, kind = a.text_source.split(":")
        art = business_artifact(emit_rows, emit_pred, text_by_entity=load_text(tag, kind), which=a.text_parse)
    write_csv(a.out, art)

    _, test = split_groups([r["group"] for r in art])
    t = [r for r in art if r["group"] in test]
    info = {
        "args": vars(a),
        "n_train_rows": len(rows),
        "n_emit_rows": len(art),
        "spearman_all_emitted": spearman([r["truth_transformed"] for r in art], [r["lme_prediction"] for r in art]),
        "spearman_test_half": spearman([r["truth_transformed"] for r in t], [r["lme_prediction"] for r in t]),
    }
    Path(a.out).with_name("run_metadata.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, default=str))


if __name__ == "__main__":
    main()
