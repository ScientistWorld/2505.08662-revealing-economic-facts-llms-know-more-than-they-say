#!/usr/bin/env python3
"""Paired comparisons on the hidden test for the hardening report.

For every artifact under the given roots this recomputes the hidden-test
metrics (same definitions as eval/test/evaluate.py) and, against the reference
artifact, a paired cluster bootstrap over the held-out states: every method is
scored on the same resampled counties in each replicate. The replicate
differences of every metric are saved, so any weighted composite's interval can
be recomputed later without the labels.

Composite (rank rule): sum over experiments of weight * sum over metrics of
|coefficient| * (method - reference), sign-flipped for lower-is-better metrics,
using scoring/reference.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

WS = Path(__file__).resolve().parents[2]
MIN_STATE = 15
CAP = 2.0


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rho(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


class Truth:
    def __init__(self):
        rows = read_csv(WS / "eval/test/labels.csv")
        self.specs = read_csv(WS / "data/processed/county_variables.csv")
        self.kind = {s["variable"]: s["transform"] for s in self.specs}
        self.entities = [r["entity"] for r in rows]
        self.groups = np.array([r["group"] for r in rows])
        self.states = sorted(set(self.groups))
        self.state_rows = {s: np.where(self.groups == s)[0] for s in self.states}
        self.y = {v: self.tf(np.array([float(r[v]) for r in rows]), v) for v in self.kind}

    def tf(self, x: np.ndarray, v: str) -> np.ndarray:
        return np.log(x) if self.kind[v] == "log" else x

    def load(self, path: Path, column: str = "prediction") -> dict | None:
        idx = {e: i for i, e in enumerate(self.entities)}
        out = {v: np.full(len(self.entities), np.nan) for v in self.kind}
        seen = set()
        for r in read_csv(path):
            if r["variable"] in out and r["entity"] in idx:
                key = (r["entity"], r["variable"])
                if key in seen:
                    return None
                seen.add(key)
                try:
                    out[r["variable"]][idx[r["entity"]]] = float(r[column])
                except ValueError:
                    pass
        for v, x in out.items():
            if not np.all(np.isfinite(x)) or (self.kind[v] == "log" and np.any(x <= 0)):
                return None
            out[v] = self.tf(x, v)
        return out


def metrics(pred: dict | None, truth: Truth, rows: np.ndarray, text_rho: dict) -> dict:
    out = {}
    g = truth.groups[rows]
    for v in truth.kind:
        if pred is None:
            m = {"spearman": -1.0, "within": -1.0, "nmae": CAP}
        else:
            p, y = pred[v][rows], truth.y[v][rows]
            num = den = 0.0
            for s in np.unique(g):
                sel = g == s
                n = int(sel.sum())
                # a state drawn k times in the bootstrap contributes its own rows k times
                if n >= MIN_STATE:
                    num += n * rho(p[sel], y[sel])
                    den += n
            base = np.abs(y - np.median(y)).mean()
            m = {"spearman": rho(p, y), "within": num / den if den else 0.0,
                 "nmae": float(min(CAP, np.abs(p - y).mean() / base)) if base > 0 else CAP}
        m["gain"] = m["spearman"] - text_rho.get(v, m["spearman"])
        out[v] = m
    core = {k: float(np.mean([out[v][k] for v in truth.kind])) for k in ("spearman", "within", "nmae", "gain")}
    biz = dict(out["business_establishments_per_100k"])
    return {
        "county_statistics_core": {"mean_spearman": core["spearman"], "mean_within_state_spearman": core["within"],
                                   "mean_normalized_abs_error": core["nmae"], "mean_spearman_gain_vs_text": core["gain"]},
        "county_business_establishments": {"spearman": biz["spearman"], "within_state_spearman": biz["within"],
                                           "normalized_abs_error": biz["nmae"], "spearman_gain_vs_text": biz["gain"]},
        "_per_variable": out,
    }


def composite(m: dict, ref: dict, refj: dict) -> float:
    total = 0.0
    for exp, spec in refj["experiments"].items():
        if exp not in m:
            continue
        for k, d in spec["metrics"].items():
            if k not in m[exp]:
                continue
            diff = m[exp][k] - ref[exp][k]
            total += spec["weight"] * abs(d["coefficient"]) * (diff if d["higher_is_better"] else -diff)
    return total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=Path, nargs="+", required=True)
    p.add_argument("--reference", type=Path, default=WS / "method/outputs/lme/predictions.csv")
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicates", type=Path, default=WS / "tmp/hardening/bootstrap_replicates.json")
    a = p.parse_args()

    truth = Truth()
    refj = json.loads((WS / "scoring/reference.json").read_text())
    all_rows = np.arange(len(truth.entities))
    text = truth.load(WS / "eval/test/text_baseline.csv", column="text_prediction")
    text_full = metrics(text, truth, all_rows, {})
    text_rho = {v: m["spearman"] for v, m in text_full["_per_variable"].items()}

    arts = {"reference": a.reference, "text_output_baseline": WS / "eval/test/text_baseline.csv"}
    for root in a.roots:
        for path in sorted(root.glob("**/predictions.csv")):
            arts[f"{root.name}/{'__'.join(path.parent.relative_to(root).parts)}"] = path
    preds = {}
    for name, path in arts.items():
        preds[name] = text if name == "text_output_baseline" else truth.load(path)

    ref_full = metrics(preds["reference"], truth, all_rows, text_rho)
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(truth.states), size=len(truth.states), replace=True) for _ in range(a.reps)]
    draw_rows = [np.concatenate([truth.state_rows[truth.states[i]] for i in d]) for d in draws]
    # text Spearman per replicate, so gain metrics use the same resample
    text_rep = [{v: mm["spearman"] for v, mm in metrics(text, truth, r, {})["_per_variable"].items()} for r in draw_rows]
    ref_rep = [metrics(preds["reference"], truth, r, t) for r, t in zip(draw_rows, text_rep)]

    keys = [(e, k) for e in ("county_statistics_core", "county_business_establishments") for k in ref_full[e]]
    replicates: dict[str, list] = {}
    summary = {"reference_metrics": {e: ref_full[e] for e in ref_full if not e.startswith("_")},
               "reference_per_variable": ref_full["_per_variable"], "methods": {}}
    for name, pr in preds.items():
        full = metrics(pr, truth, all_rows, text_rho)
        entry = {
            "failed": pr is None,
            "metrics": {e: full[e] for e in full if not e.startswith("_")},
            "per_variable_spearman": {v: m["spearman"] for v, m in full["_per_variable"].items()},
            "per_variable_within": {v: m["within"] for v, m in full["_per_variable"].items()},
            "composite_raw": composite(full, ref_full, refj),
        }
        if name != "reference" and pr is not None:
            diffs = []
            for r, t, rr in zip(draw_rows, text_rep, ref_rep):
                mm = metrics(pr, truth, r, t)
                diffs.append([mm[e][k] - rr[e][k] for e, k in keys])
            d = np.array(diffs)
            entry["bootstrap"] = {
                f"{e}.{k}": {"mean": float(d[:, j].mean()), "lo": float(np.percentile(d[:, j], 2.5)),
                             "hi": float(np.percentile(d[:, j], 97.5)), "p_gt0": float((d[:, j] > 0).mean())}
                for j, (e, k) in enumerate(keys)
            }
            comp = []
            for row in d:
                tot = 0.0
                for j, (e, k) in enumerate(keys):
                    spec = refj["experiments"][e]["metrics"][k]
                    tot += refj["experiments"][e]["weight"] * abs(spec["coefficient"]) * (row[j] if spec["higher_is_better"] else -row[j])
                comp.append(tot)
            entry["bootstrap"]["composite_raw"] = {"mean": float(np.mean(comp)), "lo": float(np.percentile(comp, 2.5)),
                                                   "hi": float(np.percentile(comp, 97.5)), "p_gt0": float(np.mean(np.array(comp) > 0))}
            replicates[name] = d.round(5).tolist()
        summary["methods"][name] = entry
        print(f"{name:55s} failed={entry['failed']!s:5s} core_rho={entry['metrics']['county_statistics_core']['mean_spearman']:+.3f} "
              f"core_within={entry['metrics']['county_statistics_core']['mean_within_state_spearman']:+.3f} "
              f"biz_rho={entry['metrics']['county_business_establishments']['spearman']:+.3f} "
              f"biz_within={entry['metrics']['county_business_establishments']['within_state_spearman']:+.3f} "
              f"composite={entry['composite_raw']:+.4f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1))
    a.replicates.parent.mkdir(parents=True, exist_ok=True)
    a.replicates.write_text(json.dumps({"keys": [f"{e}.{k}" for e, k in keys], "diffs_vs_reference": replicates}))


if __name__ == "__main__":
    main()
