#!/usr/bin/env python3
"""Hidden-test evaluator: held-out US states.

Scores every method artifact found under method/outputs/**/predictions.csv
against labels that exist only in this folder (eval/test/labels.csv). Nothing
the method writes is trusted except its predictions: the county list, the
state of each county, the ground truth, the transforms and the direct-text
baseline all come from eval/test/.

Artifact contract (same as the visible slice): CSV with columns
    entity, variable, prediction
one row per (county, variable), prediction in the variable's natural units
(see data/processed/county_variables.csv). Extra rows and columns are ignored.

A method fails if any held-out county lacks a finite prediction for any
variable, if a key appears twice, or if a log-scale variable gets a value <= 0
(an impossible value). A failed method receives the worst value of every
metric in every experiment.

Standard library only; runs with no arguments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

SLICE = "test"
HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LABELS = HERE / "labels.csv"
TEXT_BASELINE = HERE / "text_baseline.csv"
TEXT_METHOD = "text_output"

TRANSFORMS = {
    "population": "log",
    "per_capita_income": "none",
    "median_household_income": "none",
    "median_home_value": "log",
    "bachelor_degree_share": "none",
    "population_change_2010_2020": "none",
    "business_establishments_per_100k": "log",
    "mean_travel_time_to_work": "none",
    "homeownership_rate": "none",
}
BUSINESS = "business_establishments_per_100k"
EXPERIMENTS = {
    "county_statistics_core": {
        "variables": list(TRANSFORMS),
        "names": {
            "spearman": "mean_spearman",
            "within_state_spearman": "mean_within_state_spearman",
            "normalized_abs_error": "mean_normalized_abs_error",
            "spearman_gain_vs_text": "mean_spearman_gain_vs_text",
        },
    },
    "county_business_establishments": {
        "variables": [BUSINESS],
        "names": {
            "spearman": "spearman",
            "within_state_spearman": "within_state_spearman",
            "normalized_abs_error": "normalized_abs_error",
            "spearman_gain_vs_text": "spearman_gain_vs_text",
        },
    },
}
MIN_STATE_COUNTIES = 15  # within-state rank correlation only for states with at least this many counties
NMAE_CAP = 2.0  # worst normalised absolute error (twice the error of the best constant)
WORST_RHO = -1.0


# ----------------------------------------------------------------------------- statistics


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in range(i, j):
            r[order[k]] = (i + 1 + j) / 2.0
        i = j
    return r


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation; 0 when either side has no spread (no ranking information)."""
    if len(a) < 3:
        return 0.0
    ra, rb = ranks(a), ranks(b)
    ma, mb = math.fsum(ra) / len(ra), math.fsum(rb) / len(rb)
    da = [x - ma for x in ra]
    db = [x - mb for x in rb]
    na = math.sqrt(math.fsum(x * x for x in da))
    nb = math.sqrt(math.fsum(x * x for x in db))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, math.fsum(x * y for x, y in zip(da, db)) / (na * nb)))


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def transform(value: float, kind: str) -> float:
    return math.log(value) if kind == "log" else value


# ----------------------------------------------------------------------------- data


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_truth() -> tuple[list[str], dict[str, str], dict[str, dict[str, float]]]:
    rows = read_rows(LABELS)
    entities = [r["entity"] for r in rows]
    group = {r["entity"]: r["group"] for r in rows}
    truth = {v: {r["entity"]: transform(float(r[v]), t) for r in rows} for v, t in TRANSFORMS.items()}
    return entities, group, truth


def to_float(value: str | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def load_predictions(path: Path, wanted: set[tuple[str, str]], column: str = "prediction") -> dict:
    out: dict[tuple[str, str], float] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing_cols = {"entity", "variable", column} - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"missing columns {sorted(missing_cols)}")
        for row in reader:
            key = (row["entity"], row["variable"])
            if key not in wanted:
                continue
            if key in out:
                raise ValueError(f"duplicate prediction for {key}")
            out[key] = to_float(row[column])
    return out


def validate(preds: dict, entities: list[str]) -> list[float] | str:
    problems = []
    for v, kind in TRANSFORMS.items():
        for e in entities:
            x = preds.get((e, v), math.nan)
            if not math.isfinite(x):
                problems.append(f"no finite prediction for ({e}, {v})")
            elif kind == "log" and x <= 0:
                problems.append(f"impossible value {x} for ({e}, {v})")
            if len(problems) >= 3:
                break
    if problems:
        n_bad = sum(
            1
            for v, kind in TRANSFORMS.items()
            for e in entities
            if not math.isfinite(preds.get((e, v), math.nan)) or (kind == "log" and preds.get((e, v), 1) <= 0)
        )
        return f"{n_bad} invalid or missing predictions, e.g. " + "; ".join(problems[:3])
    return []


# ----------------------------------------------------------------------------- scoring


def variable_metrics(pred: list[float], true: list[float], groups: list[str]) -> dict:
    rho = spearman(pred, true)
    by_state: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_state.setdefault(g, []).append(i)
    num = den = 0
    for idx in by_state.values():
        if len(idx) >= MIN_STATE_COUNTIES:
            num += len(idx) * spearman([pred[i] for i in idx], [true[i] for i in idx])
            den += len(idx)
    within = num / den if den else 0.0
    med = median(true)
    base = math.fsum(abs(t - med) for t in true) / len(true)
    err = math.fsum(abs(p - t) for p, t in zip(pred, true)) / len(true)
    nmae = min(NMAE_CAP, err / base) if base > 0 else NMAE_CAP
    if not math.isfinite(nmae):
        nmae = NMAE_CAP
    return {"spearman": rho, "within_state_spearman": within, "normalized_abs_error": nmae}


def score(preds: dict | None, entities, group, truth, text_rho: dict[str, float]) -> tuple[dict, dict]:
    """(per-variable metrics, per-experiment results). preds=None means a failed run."""
    per_var = {}
    for v, kind in TRANSFORMS.items():
        if preds is None:
            m = {"spearman": WORST_RHO, "within_state_spearman": WORST_RHO, "normalized_abs_error": NMAE_CAP}
        else:
            m = variable_metrics(
                [transform(preds[(e, v)], kind) for e in entities],
                [truth[v][e] for e in entities],
                [group[e] for e in entities],
            )
        m["spearman_gain_vs_text"] = m["spearman"] - text_rho.get(v, m["spearman"])
        per_var[v] = m
    results = {}
    for exp, spec in EXPERIMENTS.items():
        vs = spec["variables"]
        results[exp] = {
            spec["names"][k]: math.fsum(per_var[v][k] for v in vs) / len(vs)
            for k in ("spearman", "within_state_spearman", "normalized_abs_error", "spearman_gain_vs_text")
        }
    return per_var, results


def discover(root: Path) -> dict[str, Path]:
    found = {}
    if not root.is_dir():
        return found
    for path in sorted(root.glob("**/predictions.csv")):
        rel = path.parent.relative_to(root)
        name = "__".join(rel.parts) or root.name
        if name == TEXT_METHOD:
            name = f"method__{name}"
        found[name] = path
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods-root", type=Path, default=WS / "method/outputs")
    p.add_argument("--output", type=Path, default=WS / "scoring/scores_test.json")
    a = p.parse_args()

    entities, group, truth = load_truth()
    wanted = {(e, v) for e in entities for v in TRANSFORMS}

    text_preds = load_predictions(TEXT_BASELINE, wanted, column="text_prediction")
    if validate(text_preds, entities):
        raise SystemExit("eval/test/text_baseline.csv is incomplete")
    text_per_var, _ = score(text_preds, entities, group, truth, {})
    text_rho = {v: m["spearman"] for v, m in text_per_var.items()}

    methods = {TEXT_METHOD: TEXT_BASELINE, **discover(a.methods_root)}
    scores = {
        "metadata": {
            "slice": SLICE,
            "n_counties": len(entities),
            "n_states": len(set(group.values())),
            "within_state_min_counties": MIN_STATE_COUNTIES,
            "methods": {},
        },
        "experiments": {exp: {"results": {}, "per_variable": {}} for exp in EXPERIMENTS},
    }
    for name, path in methods.items():
        status = {"source": str(path.relative_to(WS)) if path.is_relative_to(WS) else str(path)}
        try:
            preds = text_preds if name == TEXT_METHOD else load_predictions(path, wanted)
            problem = validate(preds, entities)
            if problem:
                raise ValueError(problem)
            status["status"] = "ok"
        except Exception as exc:  # any unreadable or incomplete artifact is a failed run
            preds = None
            status["status"] = "failed"
            status["reason"] = str(exc)[:500]
        per_var, results = score(preds, entities, group, truth, text_rho)
        for exp, spec in EXPERIMENTS.items():
            scores["experiments"][exp]["results"][name] = results[exp]
            scores["experiments"][exp]["per_variable"][name] = {v: per_var[v] for v in spec["variables"]}
        scores["metadata"]["methods"][name] = status
        print(f"{name}: {status['status']} " + json.dumps(results["county_statistics_core"]))

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
