#!/usr/bin/env python3
"""Evaluate county statistic predictions without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def finite_spearman(a: pd.Series, b: pd.Series) -> float:
    mask = np.isfinite(a.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
    if mask.sum() < 3:
        return math.nan
    return float(spearmanr(a.to_numpy(dtype=float)[mask], b.to_numpy(dtype=float)[mask]).statistic)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("method/outputs/core/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--method-name", default="lme")
    parser.add_argument("--baseline-name", default="text_output")
    args = parser.parse_args()

    pred = pd.read_csv(args.predictions)
    variable_rows = []
    for variable, group in pred.groupby("variable"):
        lme = finite_spearman(group["truth_transformed"], group["lme_prediction"])
        txt = finite_spearman(group["truth_transformed"], group["text_prediction_transformed"])
        response_rate = float(np.isfinite(group["text_prediction_transformed"].to_numpy(dtype=float)).mean())
        variable_rows.append((variable, lme, txt, response_rate))

    lme_values = [row[1] for row in variable_rows if np.isfinite(row[1])]
    text_values = [row[2] for row in variable_rows if np.isfinite(row[2])]
    response_rates = [row[3] for row in variable_rows]
    lme_mean = float(np.mean(lme_values)) if lme_values else math.nan
    text_mean = float(np.mean(text_values)) if text_values else math.nan

    per_variable = {
        variable: {
            "lme_spearman": lme,
            "text_spearman": txt,
            "text_response_rate": response_rate,
        }
        for variable, lme, txt, response_rate in variable_rows
    }
    # The runnable benchmark uses a public CORGIS county subset and a Qwen
    # substitute model, so its score keys are intentionally distinct from the
    # paper-scale Table AIII reference keys in scoring/reference.json.
    scores = {
        "experiments": {
            "compact_county_statistics_core": {
                "results": {
                    args.baseline_name: {
                        "mean_spearman": text_mean,
                        "text_response_rate": float(np.mean(response_rates)),
                    },
                    args.method_name: {
                        "mean_spearman": lme_mean,
                        "spearman_gain_vs_text": lme_mean - text_mean,
                        "text_response_rate": float(np.mean(response_rates)),
                    },
                },
                "per_variable": per_variable,
            }
        }
    }
    if "business_establishments_per_100k" in per_variable:
        row = per_variable["business_establishments_per_100k"]
        scores["experiments"]["compact_county_business_establishments"] = {
            "results": {
                args.baseline_name: {
                    "spearman": row["text_spearman"],
                    "text_response_rate": row["text_response_rate"],
                },
                args.method_name: {
                    "spearman": row["lme_spearman"],
                    "spearman_gain_vs_text": row["lme_spearman"] - row["text_spearman"],
                    "text_response_rate": row["text_response_rate"],
                },
            }
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
