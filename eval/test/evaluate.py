#!/usr/bin/env python3
"""Held-out test-slice evaluator for county-statistics prediction artifacts.

This file is intentionally self-contained and does not import from method/ or
eval/train/. It uses the complementary state-group split to the visible train
evaluator and, when train scores exist, evaluates the same discovered method
entries on the held-out rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SLICE_NAME = "test"
SPLIT_SEED = "county-statistics-train-test-v1330"
BUSINESS_VARIABLE = "business_establishments_per_100k"


def stable_key(value: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{value}".encode("utf-8")).hexdigest()


def selected_groups(rows: list[dict[str, str]]) -> set[str]:
    groups = sorted({row["group"] for row in rows}, key=stable_key)
    midpoint = len(groups) // 2
    return set(groups[midpoint:])


def finite(value: float) -> bool:
    return math.isfinite(value)


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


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


def spearman(a: list[float], b: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(a, b) if finite(x) and finite(y)]
    if len(pairs) < 3:
        return math.nan
    ax, bx = zip(*pairs)
    return pearson(rankdata(list(ax)), rankdata(list(bx)))


def mean_absolute_error(a: list[float], b: list[float]) -> float:
    errors = [abs(x - y) for x, y in zip(a, b) if finite(x) and finite(y)]
    if not errors:
        return math.nan
    return sum(errors) / len(errors)


def mean(values: list[float]) -> float:
    finite_values = [value for value in values if finite(value)]
    if not finite_values:
        return math.nan
    return sum(finite_values) / len(finite_values)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def discover_prediction_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    if root.is_dir():
        return sorted(root.glob("**/predictions.csv"))
    return []


def method_name_for_path(path: Path, prediction_column: str | None = None) -> str:
    if prediction_column and prediction_column.endswith("_prediction"):
        return prediction_column.removesuffix("_prediction")
    try:
        rel_parent = path.parent.relative_to(Path("method/outputs"))
        name = "__".join(rel_parent.parts)
    except ValueError:
        name = path.parent.name
    return name or path.stem


def method_prediction_columns(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    ignored = {
        "text_prediction_raw",
        "text_prediction_transformed",
    }
    columns = []
    for column in rows[0].keys():
        if column in ignored:
            continue
        if column.endswith("_prediction") or column == "prediction":
            columns.append(column)
    return columns


def score_prediction_file(path: Path) -> tuple[str, dict, dict | None]:
    rows = read_rows(path)
    if not rows:
        raise ValueError(f"{path} contains no prediction rows")
    required = {"variable", "group", "truth_transformed"}
    missing = required.difference(rows[0].keys())
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    groups = selected_groups(rows)
    rows = [row for row in rows if row["group"] in groups]
    if not rows:
        raise ValueError(f"{path} has no rows in the {SLICE_NAME} split")

    prediction_columns = method_prediction_columns(rows)
    if not prediction_columns:
        raise ValueError(f"{path} has no method prediction columns")
    if len(prediction_columns) > 1:
        raise ValueError(
            f"{path} has multiple method prediction columns {prediction_columns}; "
            "use one predictions.csv per method variant"
        )
    prediction_column = prediction_columns[0]
    method_name = method_name_for_path(path, prediction_column)

    by_variable: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_variable.setdefault(row["variable"], []).append(row)

    per_variable = {}
    for variable, variable_rows in sorted(by_variable.items()):
        truth = [parse_float(row.get("truth_transformed")) for row in variable_rows]
        method_pred = [parse_float(row.get(prediction_column)) for row in variable_rows]
        text_pred = [parse_float(row.get("text_prediction_transformed")) for row in variable_rows]
        per_variable[variable] = {
            "method_spearman": spearman(truth, method_pred),
            "text_spearman": spearman(truth, text_pred),
            "method_mean_abs_error": mean_absolute_error(truth, method_pred),
            "text_mean_abs_error": mean_absolute_error(truth, text_pred),
            "text_response_rate": sum(finite(value) for value in text_pred) / len(text_pred),
            "n_rows": len(variable_rows),
        }

    method_values = [row["method_spearman"] for row in per_variable.values()]
    text_values = [row["text_spearman"] for row in per_variable.values()]
    method_errors = [row["method_mean_abs_error"] for row in per_variable.values()]
    text_errors = [row["text_mean_abs_error"] for row in per_variable.values()]
    response_rates = [row["text_response_rate"] for row in per_variable.values()]
    core = {
        "method": {
            "mean_spearman": mean(method_values),
            "spearman_gain_vs_text": mean(method_values) - mean(text_values),
            "mean_abs_error": mean(method_errors),
            "mae_gain_vs_text": mean(text_errors) - mean(method_errors),
            "text_response_rate": mean(response_rates),
        },
        "text": {
            "mean_spearman": mean(text_values),
            "mean_abs_error": mean(text_errors),
            "text_response_rate": mean(response_rates),
        },
        "per_variable": per_variable,
    }

    business = None
    if BUSINESS_VARIABLE in per_variable:
        row = per_variable[BUSINESS_VARIABLE]
        business = {
            "method": {
                "spearman": row["method_spearman"],
                "spearman_gain_vs_text": row["method_spearman"] - row["text_spearman"],
                "mean_abs_error": row["method_mean_abs_error"],
                "mae_gain_vs_text": row["text_mean_abs_error"] - row["method_mean_abs_error"],
                "text_response_rate": row["text_response_rate"],
            },
            "text": {
                "spearman": row["text_spearman"],
                "mean_abs_error": row["text_mean_abs_error"],
                "text_response_rate": row["text_response_rate"],
            },
        }
    return method_name, core, business


def train_method_sources(train_scores: Path) -> dict[str, Path]:
    if not train_scores.exists():
        return {}
    with train_scores.open() as f:
        data = json.load(f)
    sources = data.get("metadata", {}).get("prediction_sources", {})
    if not sources:
        return {}
    return {method_name: Path(path) for method_name, path in sources.items()}


def filter_to_train_methods(prediction_files: list[Path], train_scores: Path) -> list[Path]:
    sources = train_method_sources(train_scores)
    if sources:
        missing = [name for name, path in sources.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Train-scored method prediction files are missing for test scoring: "
                + ", ".join(sorted(missing))
            )
        return [sources[name] for name in sorted(sources)]

    if not train_scores.exists():
        return prediction_files

    with train_scores.open() as f:
        data = json.load(f)
    train_results = (
        data.get("experiments", {})
        .get("compact_county_statistics_core", {})
        .get("results", {})
    )
    required_methods = sorted(name for name in train_results if name != "text_output")
    by_name = {method_name_for_path(path): path for path in prediction_files}
    missing = [name for name in required_methods if name not in by_name]
    if missing:
        raise FileNotFoundError(
            "Could not map train-scored methods to prediction files for test scoring: "
            + ", ".join(missing)
        )
    return [by_name[name] for name in required_methods]


def merge_scores(prediction_files: list[Path]) -> dict:
    if not prediction_files:
        raise ValueError("No predictions.csv files found to score")

    scores = {
        "metadata": {
            "slice": SLICE_NAME,
            "split_seed": SPLIT_SEED,
            "split_rule": "deterministic 50/50 partition over state groups",
            "prediction_sources": {},
        },
        "experiments": {
            "compact_county_statistics_core": {
                "results": {},
                "per_variable": {},
            }
        },
    }
    business_results = {}

    wrote_text_baseline = False
    for path in prediction_files:
        method_name, core, business = score_prediction_file(path)
        if method_name in scores["experiments"]["compact_county_statistics_core"]["results"]:
            raise ValueError(f"Duplicate method name discovered: {method_name}")
        scores["metadata"]["prediction_sources"][method_name] = str(path)

        core_exp = scores["experiments"]["compact_county_statistics_core"]
        if not wrote_text_baseline:
            core_exp["results"]["text_output"] = core["text"]
            core_exp["per_variable"]["text_output"] = {
                variable: {
                    "text_spearman": values["text_spearman"],
                    "text_mean_abs_error": values["text_mean_abs_error"],
                    "text_response_rate": values["text_response_rate"],
                    "n_rows": values["n_rows"],
                }
                for variable, values in core["per_variable"].items()
            }
        core_exp["results"][method_name] = core["method"]
        core_exp["per_variable"][method_name] = core["per_variable"]

        if business is not None:
            if not wrote_text_baseline:
                business_results["text_output"] = business["text"]
            business_results[method_name] = business["method"]
        wrote_text_baseline = True

    if business_results:
        scores["experiments"]["compact_county_business_establishments"] = {
            "results": business_results
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("method/outputs"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    prediction_files = discover_prediction_files(args.predictions)
    prediction_files = filter_to_train_methods(prediction_files, args.train_scores)
    scores = merge_scores(prediction_files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, allow_nan=True)
        f.write("\n")
    print(json.dumps(scores, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
