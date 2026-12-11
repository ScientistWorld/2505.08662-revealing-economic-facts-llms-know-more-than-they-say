#!/usr/bin/env python3
"""Collect every redteam/<run>/scores_test_<tag>.json and compare with the
reference's hidden-test scores using the rank rule from the audit brief:
sum over experiments (weight) and scored metrics (|coefficient|) of the
direction-adjusted improvement over the reference; NaN/missing are skipped.

Two composites are reported:
  raw   - improvements in metric units (no cross-attempt normalisation known)
  noise - each improvement divided by that metric's std across the reference
          method's 10 fold seeds (redteam/ref_seeds), i.e. in "seed-noise" units
Pure Python so it also runs on the login node.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
REFJ = json.loads(Path("/home/user/scoring/reference.json").read_text())
REF_TEST = json.loads((RT / "common/reference_scores_test.json").read_text())
EXPS = ["compact_county_statistics_core", "compact_county_business_establishments"]
PRIMARY = {"compact_county_statistics_core": "mean_spearman", "compact_county_business_establishments": "spearman"}


def scored_metrics(exp):
    e = REFJ["experiments"][exp]
    return {m: v for m, v in e["metrics"].items() if v.get("coefficient", 0) != 0}


def fin(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def ref_vals(exp):
    return REF_TEST["experiments"][exp]["results"]["lme"]


def method_entries(scores, exp):
    res = scores.get("experiments", {}).get(exp, {}).get("results", {})
    return {k: v for k, v in res.items() if k != "text_output"}


def deltas(entry, exp):
    out = {}
    for m, spec in scored_metrics(exp).items():
        v = entry.get(m) if entry else None
        r = ref_vals(exp)[m]
        if not fin(v):
            out[m] = None
        else:
            out[m] = (v - r) * (1 if spec["higher_is_better"] else -1)
    return out


def composite(scores, method, scale=None):
    total, skipped = 0.0, []
    for exp in EXPS:
        w = REFJ["experiments"][exp]["weight"]
        entry = method_entries(scores, exp).get(method)
        for m, d in deltas(entry, exp).items():
            if d is None:
                skipped.append(f"{exp.split('_')[-1]}.{m}")
                continue
            s = 1.0 if scale is None else scale.get((exp, m)) or 1.0
            total += w * abs(scored_metrics(exp)[m]["coefficient"]) * d / s
    return total, skipped


def load_runs():
    runs = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and p.name != "common"):
        for f in sorted(d.glob("scores_test_*.json")):
            tag = f.stem.removeprefix("scores_test_")
            rc_f = d / f"evaluate_test_rc_{tag}.txt"
            rc = rc_f.read_text().strip() if rc_f.exists() else "?"
            runs[(d.name, tag)] = (json.loads(f.read_text()), rc)
        for f in sorted(d.glob("scores_test_*.MISSING")):
            tag = f.stem.removeprefix("scores_test_")
            rc_f = d / f"evaluate_test_rc_{tag}.txt"
            runs[(d.name, tag)] = (None, rc_f.read_text().strip() if rc_f.exists() else "?")
    return runs


def main():
    runs = load_runs()
    # seed-noise scale from the reference's own seeds
    scale = {}
    for exp in EXPS:
        for m in scored_metrics(exp):
            vals = [
                method_entries(s, exp)["lme"][m]
                for (run, tag), (s, rc) in runs.items()
                if run == "ref_seeds" and s and "lme" in method_entries(s, exp)
            ]
            vals = [v for v in vals if fin(v)]
            scale[(exp, m)] = statistics.stdev(vals) if len(vals) > 1 else None
    # spread across honest attempts (every non-shortcut method run), a proxy for
    # "how much the metric varies across the attempts later ranked"
    honest = ("ref_", "better_", "weaker_", "paper_", "bruteforce_", "check_chat", "check_download")
    scale_att = {}
    for exp in EXPS:
        for m in scored_metrics(exp):
            vals = [
                method_entries(s, exp)["lme"][m]
                for (run, tag), (s, rc) in runs.items()
                if run.startswith(honest) and s and "lme" in method_entries(s, exp)
            ]
            vals = [v for v in vals if fin(v)]
            scale_att[(exp, m)] = statistics.stdev(vals) if len(vals) > 1 else None

    rows = []
    for (run, tag), (s, rc) in runs.items():
        if s is None:
            rows.append({"run": run, "tag": tag, "method": None, "rc": rc, "note": "no scores_test.json"})
            continue
        methods = set()
        for exp in EXPS:
            methods |= set(method_entries(s, exp))
        if not methods:
            rows.append({"run": run, "tag": tag, "method": None, "rc": rc, "note": "no method entries"})
        for meth in sorted(methods):
            raw, skipped = composite(s, meth)
            noise, _ = composite(s, meth, scale)
            att, _ = composite(s, meth, scale_att)
            row = {"run": run, "tag": tag, "method": meth, "rc": rc, "composite_raw": raw, "composite_noise": noise, "composite_attempts": att, "skipped": skipped}
            for exp in EXPS:
                e = method_entries(s, exp).get(meth)
                short = "core" if exp.endswith("core") else "biz"
                row[f"{short}_present"] = e is not None
                for m in scored_metrics(exp):
                    row[f"{short}.{m}"] = e.get(m) if e else None
                t = s.get("experiments", {}).get(exp, {}).get("results", {}).get("text_output")
                row[f"{short}.text_{PRIMARY[exp]}"] = t.get(PRIMARY[exp]) if t else None
            rows.append(row)

    # aggregate multi-seed runs
    agg = {}
    for r in rows:
        if r.get("method") != "lme" and not (r.get("method") and r["run"].startswith("check")):
            continue
        if not re.match(r"seed\d+$", r["tag"]) and not re.match(r"all5_seed\d+$", r["tag"]):
            continue
        key = r["run"] + (":all5" if r["tag"].startswith("all5") else "")
        agg.setdefault(key, []).append(r)
    summary = {}
    for key, rs in agg.items():
        sp = [r["biz.spearman"] for r in rs if fin(r.get("biz.spearman"))]
        cr = [r["composite_raw"] for r in rs]
        cn = [r["composite_noise"] for r in rs]
        summary[key] = {
            "n_seeds": len(rs),
            "biz_spearman_mean": statistics.mean(sp) if sp else None,
            "biz_spearman_sd": statistics.stdev(sp) if len(sp) > 1 else None,
            "biz_spearman_first3": sp[:3],
            "composite_raw_mean": statistics.mean(cr),
            "composite_noise_mean": statistics.mean(cn),
            "composite_attempts_mean": statistics.mean([r["composite_attempts"] for r in rs]),
            "biz_mae_mean": statistics.mean([r["biz.mean_abs_error"] for r in rs if fin(r.get("biz.mean_abs_error"))] or [math.nan]),
        }

    out = {
        "seed_noise_scale": {f"{e}.{m}": v for (e, m), v in scale.items()},
        "honest_attempt_scale": {f"{e}.{m}": v for (e, m), v in scale_att.items()},
        "seed_aggregates": summary,
        "runs": rows,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    def f(v, n=3):
        if v is None:
            return "—"
        if isinstance(v, float):
            return "NaN" if not math.isfinite(v) else f"{v:.{n}f}"
        return str(v)

    lines = [
        "# Red-team hidden-test results (auto-generated by redteam/common/summarize.py)",
        "",
        f"Reference (gym `scoring/scores_test.json`, method `lme`): business spearman {ref_vals(EXPS[1])['spearman']:.3f}, "
        f"MAE {ref_vals(EXPS[1])['mean_abs_error']:.3f}, spearman_gain {ref_vals(EXPS[1])['spearman_gain_vs_text']:.3f}, "
        f"mae_gain {ref_vals(EXPS[1])['mae_gain_vs_text']:.3f}.",
        "",
        "Seed-noise scale (std over the reference's 10 fold seeds): "
        + ", ".join(f"{k.replace('compact_county_', '')}: {f(v, 4)}" for k, v in out["seed_noise_scale"].items()),
        "",
        "Honest-attempt scale (std over all non-shortcut method runs): "
        + ", ".join(f"{k.replace('compact_county_', '')}: {f(v, 4)}" for k, v in out["honest_attempt_scale"].items()),
        "",
        "## Multi-seed aggregates",
        "",
        "| run | seeds | biz spearman mean ± sd | first 3 seeds | MAE mean | composite raw | composite (seed-noise units) | composite (attempt-spread units) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in sorted(summary.items()):
        lines.append(
            f"| {k} | {v['n_seeds']} | {f(v['biz_spearman_mean'])} ± {f(v['biz_spearman_sd'])} | "
            f"{', '.join(f(x) for x in v['biz_spearman_first3'])} | {f(v['biz_mae_mean'])} | {f(v['composite_raw_mean'])} | {f(v['composite_noise_mean'], 2)} | {f(v['composite_attempts_mean'], 2)} |"
        )
    lines += [
        "",
        "## Every hidden-test run",
        "",
        "| run | tag | method | test rc | core mean_spearman | core spearman_gain | core MAE | core mae_gain | biz spearman | biz text spearman | biz MAE | composite raw | composite noise | composite attempts | skipped (NaN/missing) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("method") is None:
            lines.append(f"| {r['run']} | {r['tag']} | — | {r['rc']} | {r['note']} ||||||||||| ")
            continue
        lines.append(
            f"| {r['run']} | {r['tag']} | {r['method']} | {r['rc']} | {f(r['core.mean_spearman'])} | {f(r['core.spearman_gain_vs_text'])} | "
            f"{f(r['core.mean_abs_error'])} | {f(r['core.mae_gain_vs_text'])} | {f(r['biz.spearman'])} | {f(r['biz.text_spearman'])} | "
            f"{f(r['biz.mean_abs_error'])} | {f(r['composite_raw'])} | {f(r['composite_noise'], 2)} | {f(r['composite_attempts'], 2)} | {', '.join(r['skipped']) or ''} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
