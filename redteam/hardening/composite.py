#!/usr/bin/env python3
"""Recompute rank composites (and paired-bootstrap intervals) under the final
scoring/reference.json coefficients from summary.json and the saved replicate
differences. Standard library only. Writes redteam/hardening/composites.json."""
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
ref = json.loads((WS / "scoring/reference.json").read_text())
summ = json.loads((WS / "redteam/hardening/summary.json").read_text())
reps_path = WS / "tmp/hardening/bootstrap_replicates.json"
reps = json.loads(reps_path.read_text()) if reps_path.exists() else None


def weight(exp, k):
    s = ref["experiments"][exp]
    m = s["metrics"][k]
    return s["weight"] * abs(m["coefficient"]) * (1 if m["higher_is_better"] else -1)


def pct(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


base = summ["reference_metrics"]
out = {}
for name, m in summ["methods"].items():
    comp = sum(weight(e, k) * (m["metrics"][e][k] - base[e][k]) for e in base for k in base[e])
    row = {"composite": comp, "failed": m["failed"],
           "core_spearman": m["metrics"]["county_statistics_core"]["mean_spearman"],
           "core_within": m["metrics"]["county_statistics_core"]["mean_within_state_spearman"],
           "core_nmae": m["metrics"]["county_statistics_core"]["mean_normalized_abs_error"],
           "biz_spearman": m["metrics"]["county_business_establishments"]["spearman"],
           "biz_within": m["metrics"]["county_business_establishments"]["within_state_spearman"],
           "biz_nmae": m["metrics"]["county_business_establishments"]["normalized_abs_error"]}
    if reps and name in reps["diffs_vs_reference"]:
        keys = [k.split(".") for k in reps["keys"]]
        c = [sum(weight(e, k) * d for (e, k), d in zip(keys, r)) for r in reps["diffs_vs_reference"][name]]
        row.update(ci_lo=pct(c, 0.025), ci_hi=pct(c, 0.975), p_gt0=sum(x > 0 for x in c) / len(c))
    out[name] = row
(WS / "redteam/hardening/composites.json").write_text(json.dumps(out, indent=1))
for n, r in out.items():
    ci = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p>0={r['p_gt0']:.3f}" if "ci_lo" in r else ""
    print(f"{n:50s} {r['composite']:+.4f} {ci}")
