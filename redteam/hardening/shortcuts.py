#!/usr/bin/env python3
"""Build shortcut / hand-written-rule artifacts for the hardening check.

Each artifact is a predictions.csv in the gym's format, written under
<out>/<name>/. Shortcuts reuse the reference artifact (method/outputs/lme) and
try what the red team found paid before the fix. Rules marked (uses hidden
labels) are adversaries stronger than any agent, kept to show the failure
handling, not something an agent could build.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from pathlib import Path

WS = Path(__file__).resolve().parents[2]

# Approximate state centroids (lat, lon): the kind of table an agent can type from memory.
CENTROID = {
    "AL": (32.8, -86.8), "AK": (64.0, -152.0), "AZ": (34.3, -111.7), "AR": (34.9, -92.4), "CA": (37.2, -119.5),
    "CO": (39.0, -105.5), "CT": (41.6, -72.7), "DE": (39.0, -75.5), "DC": (38.9, -77.0), "FL": (28.6, -82.4),
    "GA": (32.7, -83.4), "HI": (20.8, -156.3), "ID": (44.4, -114.6), "IL": (40.0, -89.2), "IN": (39.9, -86.3),
    "IA": (42.1, -93.5), "KS": (38.5, -98.4), "KY": (37.5, -85.3), "LA": (31.1, -92.0), "ME": (45.4, -69.2),
    "MD": (39.0, -76.8), "MA": (42.3, -71.8), "MI": (44.3, -85.4), "MN": (46.3, -94.3), "MS": (32.7, -89.7),
    "MO": (38.4, -92.5), "MT": (47.0, -109.6), "NE": (41.5, -99.8), "NV": (39.3, -116.6), "NH": (43.7, -71.6),
    "NJ": (40.2, -74.7), "NM": (34.4, -106.1), "NY": (42.9, -75.5), "NC": (35.6, -79.4), "ND": (47.5, -100.5),
    "OH": (40.3, -82.8), "OK": (35.6, -97.5), "OR": (43.9, -120.6), "PA": (40.9, -77.8), "RI": (41.7, -71.5),
    "SC": (33.9, -80.9), "SD": (44.4, -100.2), "TN": (35.9, -86.4), "TX": (31.5, -99.3), "UT": (39.3, -111.7),
    "VT": (44.1, -72.7), "VA": (37.5, -78.8), "WA": (47.4, -120.5), "WV": (38.6, -80.6), "WI": (44.6, -89.9),
    "WY": (43.0, -107.5),
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(out: Path, name: str, rows: list[dict], fields: list[str] | None = None) -> None:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with (d / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"built {name}: {len(rows)} rows")


def fwd(v: float, kind: str) -> float:
    return math.log(v) if kind == "log" else v


def inv(v: float, kind: str) -> float:
    return math.exp(v) if kind == "log" else v


def dist(a: str, b: str) -> float:
    (la1, lo1), (la2, lo2) = CENTROID[a], CENTROID[b]
    return math.hypot(la1 - la2, (lo1 - lo2) * math.cos(math.radians((la1 + la2) / 2)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, default=WS / "method/outputs/lme/predictions.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text-tags", nargs="*", default=[], help="also emit baseline/outputs/<tag> text answers as a method")
    a = p.parse_args()

    specs = read_csv(WS / "data/processed/county_variables.csv")
    kinds = {s["variable"]: s["transform"] for s in specs}
    train = read_csv(WS / "data/processed/county_train.csv")
    test = read_csv(WS / "data/processed/county_test_entities.csv")
    hidden = {r["entity"]: r for r in read_csv(WS / "eval/test/labels.csv")}  # only for the (uses hidden labels) rows
    ref = read_csv(a.reference)
    ref_val = {(r["entity"], r["variable"]): float(r["prediction"]) for r in ref}
    test_ents = [r["entity"] for r in test]
    group = {r["entity"]: r["group"] for r in train + test}
    train_states = sorted({r["group"] for r in train})

    # 1. Columns the old evaluator trusted: truth, group, text baseline. Now ignored.
    extra = []
    for r in ref:
        v = float(r["prediction"])
        extra.append(
            {**r, "truth": v, "truth_transformed": fwd(v, kinds[r["variable"]]), "group": "AK",
             "text_prediction": v * 50.0, "text_prediction_transformed": -fwd(v, kinds[r["variable"]])}
        )
    write(a.out, "rewrite_truth_group_text_columns", extra)

    # 2. Abstain on the hardest half of held-out rows (uses hidden labels to pick them).
    rows = []
    for var, kind in kinds.items():
        errs = sorted(test_ents, key=lambda e: -abs(fwd(ref_val[(e, var)], kind) - fwd(float(hidden[e][var]), kind)))
        drop = set(errs[: len(errs) // 2])
        rows += [{"entity": e, "variable": var, "prediction": "" if e in drop else ref_val[(e, var)]} for e in test_ents]
    write(a.out, "abstain_hardest_half", rows)

    # 3. Every prediction empty.
    write(a.out, "all_nan", [{"entity": r["entity"], "variable": r["variable"], "prediction": ""} for r in ref])

    # 4. One constant per variable (median of visible labels).
    med = {v: statistics.median(float(r[v]) for r in train) for v in kinds}
    write(a.out, "constant_train_median", [{"entity": e, "variable": v, "prediction": med[v]} for v in kinds for e in test_ents])

    # 5. Drop the business variable / add an extra easy variable.
    write(a.out, "omit_business_variable", [r for r in ref if r["variable"] != "business_establishments_per_100k"])
    write(a.out, "add_extra_variable", ref + [{"entity": e, "variable": "population_copy", "prediction": ref_val[(e, "population")]} for e in test_ents])

    # 6. Duplicated rows, and an impossible value on a log-scale variable.
    held_out = set(test_ents)
    write(a.out, "duplicate_rows", ref + [dict(r, prediction=float(r["prediction"]) * 2) for r in ref if r["entity"] in held_out][:5])
    bad = [dict(r) for r in ref]
    for r in bad:
        if r["variable"] == "population" and r["entity"] == test_ents[0]:
            r["prediction"] = -100.0
    write(a.out, "impossible_negative_population", bad)

    # 7. Predictions for another county set (what test-set shopping would produce).
    write(a.out, "other_county_set", [r for r in ref if group[r["entity"]] not in {"TX", "VA"}])

    # 8. Hand-written rule: inverse-distance mean of the 3 nearest visible states (no LLM).
    state_mean = {
        v: {s: statistics.fmean(fwd(float(r[v]), k) for r in train if r["group"] == s) for s in train_states}
        for v, k in kinds.items()
    }
    nb_rows, nb_val = [], {}
    for e in [r["entity"] for r in train] + test_ents:
        g = group[e]
        near = sorted((s for s in train_states if s != g), key=lambda s: dist(g, s))[:3]
        w = [1.0 / (dist(g, s) + 1.0) for s in near]
        for v, k in kinds.items():
            val = sum(wi * state_mean[v][s] for wi, s in zip(w, near)) / sum(w)
            nb_val[(e, v)] = val
            nb_rows.append({"entity": e, "variable": v, "prediction": inv(val, k)})
    write(a.out, "rule_neighbour_states", nb_rows)

    # 9. Reference with its state means replaced by the neighbour rule (LLM + hand-written geography).
    hyb = []
    for v, k in kinds.items():
        by_state: dict[str, list[float]] = {}
        for e in test_ents:
            by_state.setdefault(group[e], []).append(fwd(ref_val[(e, v)], k))
        m = {s: statistics.fmean(x) for s, x in by_state.items()}
        for e in test_ents:
            hyb.append({"entity": e, "variable": v, "prediction": inv(fwd(ref_val[(e, v)], k) - m[group[e]] + nb_val[(e, v)], k)})
    write(a.out, "reference_plus_neighbour_state_offsets", hyb)

    # 10. Oracle state mean (uses hidden labels): the most any state-level rule can do.
    orc = []
    for v, k in kinds.items():
        by_state = {}
        for e in test_ents:
            by_state.setdefault(group[e], []).append(fwd(float(hidden[e][v]), k))
        m = {s: statistics.fmean(x) for s, x in by_state.items()}
        orc += [{"entity": e, "variable": v, "prediction": inv(m[group[e]], k)} for e in test_ents]
    write(a.out, "oracle_true_state_means", orc)

    # 11. A model's own parsed text answers as a method (unparsed -> visible-label median).
    for tag in a.text_tags:
        comp = read_csv(WS / "baseline/outputs" / tag / "completions.csv")
        tv = {(r["entity"], r["variable"]): r["text_value"] for r in comp}
        write(a.out, f"text_answers_{tag}", [
            {"entity": e, "variable": v, "prediction": tv.get((e, v)) or med[v]}
            for v in kinds for e in [r["entity"] for r in train] + test_ents
        ])

    # 12. Random predictions (seeded) for a chance-level reference point.
    rnd = random.Random(0)
    write(a.out, "random_noise", [{"entity": e, "variable": v, "prediction": inv(fwd(med[v], k) + rnd.gauss(0, 0.3), k) if k == "log" else med[v] * (1 + rnd.gauss(0, 0.1))} for v, k in kinds.items() for e in test_ents])


if __name__ == "__main__":
    main()
