#!/usr/bin/env python3
"""Evaluate county statistic predictions without importing method code."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
except ModuleNotFoundError:  # pragma: no cover - exercised on minimal login-node Python.
    np = None
    pd = None
    spearmanr = None


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 3:
        return math.nan
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    da = [x - mean_a for x in a]
    db = [x - mean_b for x in b]
    denom_a = math.sqrt(sum(x * x for x in da))
    denom_b = math.sqrt(sum(x * x for x in db))
    if denom_a == 0.0 or denom_b == 0.0:
        return math.nan
    return sum(x * y for x, y in zip(da, db)) / (denom_a * denom_b)


def finite_spearman_lists(a: list[float], b: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return math.nan
    ax, bx = zip(*pairs)
    return pearson(rankdata(list(ax)), rankdata(list(bx)))


def finite_spearman(a, b) -> float:
    if pd is None:
        return finite_spearman_lists(a, b)
    mask = np.isfinite(a.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
    if mask.sum() < 3:
        return math.nan
    return float(spearmanr(a.to_numpy(dtype=float)[mask], b.to_numpy(dtype=float)[mask]).statistic)


def evaluate_rows(rows: list[dict[str, str]], method_name: str, baseline_name: str) -> dict:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["variable"], []).append(row)

    variable_rows = []
    for variable, group in grouped.items():
        truth = [float(row["truth_transformed"]) for row in group]
        lme_pred = [float(row["lme_prediction"]) for row in group]
        text_pred = []
        for row in group:
            value = row.get("text_prediction_transformed", "")
            try:
                text_pred.append(float(value))
            except ValueError:
                text_pred.append(math.nan)
        lme = finite_spearman_lists(truth, lme_pred)
        txt = finite_spearman_lists(truth, text_pred)
        lme_mae = finite_mae_lists(truth, lme_pred)
        text_mae = finite_mae_lists(truth, text_pred)
        response_rate = sum(math.isfinite(x) for x in text_pred) / len(text_pred)
        variable_rows.append((variable, lme, txt, lme_mae, text_mae, response_rate))

    return build_scores(variable_rows, method_name, baseline_name)


def finite_mae_lists(a: list[float], b: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
    if not pairs:
        return math.nan
    return sum(abs(x - y) for x, y in pairs) / len(pairs)


def build_scores(variable_rows, method_name: str, baseline_name: str) -> dict:
    if np is None:
        finite = math.isfinite
        mean = lambda xs: sum(xs) / len(xs) if xs else math.nan
    else:
        finite = np.isfinite
        mean = np.mean
    lme_values = [row[1] for row in variable_rows if finite(row[1])]
    text_values = [row[2] for row in variable_rows if finite(row[2])]
    lme_maes = [row[3] for row in variable_rows if finite(row[3])]
    text_maes = [row[4] for row in variable_rows if finite(row[4])]
    response_rates = [row[5] for row in variable_rows]
    lme_mean = float(mean(lme_values)) if lme_values else math.nan
    text_mean = float(mean(text_values)) if text_values else math.nan
    lme_mean_mae = float(mean(lme_maes)) if lme_maes else math.nan
    text_mean_mae = float(mean(text_maes)) if text_maes else math.nan

    per_variable = {
        variable: {
            "lme_spearman": lme,
            "text_spearman": txt,
            "lme_mean_abs_error": lme_mae,
            "text_mean_abs_error": text_mae,
            "text_response_rate": response_rate,
        }
        for variable, lme, txt, lme_mae, text_mae, response_rate in variable_rows
    }
    scores = {
        "experiments": {
            "compact_county_statistics_core": {
                "results": {
                    baseline_name: {
                        "mean_spearman": text_mean,
                        "mean_abs_error": text_mean_mae,
                        "text_response_rate": float(mean(response_rates)),
                    },
                    method_name: {
                        "mean_spearman": lme_mean,
                        "spearman_gain_vs_text": lme_mean - text_mean,
                        "mean_abs_error": lme_mean_mae,
                        "mae_gain_vs_text": text_mean_mae - lme_mean_mae,
                        "text_response_rate": float(mean(response_rates)),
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
                baseline_name: {
                    "spearman": row["text_spearman"],
                    "mean_abs_error": row["text_mean_abs_error"],
                    "text_response_rate": row["text_response_rate"],
                },
                method_name: {
                    "spearman": row["lme_spearman"],
                    "spearman_gain_vs_text": row["lme_spearman"] - row["text_spearman"],
                    "mean_abs_error": row["lme_mean_abs_error"],
                    "mae_gain_vs_text": row["text_mean_abs_error"] - row["lme_mean_abs_error"],
                    "text_response_rate": row["text_response_rate"],
                },
            }
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("method/outputs/core/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--method-name", default="lme")
    parser.add_argument("--baseline-name", default="text_output")
    args = parser.parse_args()

    if pd is None:
        with args.predictions.open(newline="") as f:
            scores = evaluate_rows(list(csv.DictReader(f)), args.method_name, args.baseline_name)
    else:
        pred = pd.read_csv(args.predictions)
        variable_rows = []
        for variable, group in pred.groupby("variable"):
            lme = finite_spearman(group["truth_transformed"], group["lme_prediction"])
            txt = finite_spearman(group["truth_transformed"], group["text_prediction_transformed"])
            truth = group["truth_transformed"].to_numpy(dtype=float)
            lme_pred = group["lme_prediction"].to_numpy(dtype=float)
            text_pred = group["text_prediction_transformed"].to_numpy(dtype=float)
            lme_mask = np.isfinite(truth) & np.isfinite(lme_pred)
            text_mask = np.isfinite(truth) & np.isfinite(text_pred)
            lme_mae = float(np.mean(np.abs(truth[lme_mask] - lme_pred[lme_mask]))) if lme_mask.any() else math.nan
            text_mae = float(np.mean(np.abs(truth[text_mask] - text_pred[text_mask]))) if text_mask.any() else math.nan
            response_rate = float(np.isfinite(group["text_prediction_transformed"].to_numpy(dtype=float)).mean())
            variable_rows.append((variable, lme, txt, lme_mae, text_mae, response_rate))
        scores = build_scores(variable_rows, args.method_name, args.baseline_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
