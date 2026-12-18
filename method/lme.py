#!/usr/bin/env python3
"""Linear model on embeddings (LME), paper Section 2.3.

For each variable: take the last-token hidden state of the completion prompt
at one layer (paper: layer 25 of Llama 3 8B-Instruct, all 4096 dimensions, no
PCA), standardise it, and fit a ridge regression to the transformed statistic.
Ridge alpha is chosen from 50 log-spaced values in [1e-5, 1e5] by grouped
(state) 5-fold cross-validation inside the training set (minimum mean MSE).

Two sets of predictions are written to <out>/predictions.csv
(columns: entity, variable, prediction; prediction in the variable's units):
  * held-out-state counties: one model fitted on every visible-label county;
  * visible-label counties: out-of-fold predictions from grouped 5-fold CV
    over the visible states (each county is predicted by a model that never
    saw its state).

The ridge is solved in its dual (kernel) form on the GPU. This is the same
estimator as sklearn's StandardScaler + RidgeCV(alphas, cv=GroupKFold) pipeline
(checked against it with --check-sklearn), only faster.

The options other than the defaults exist for the gym's variant checks
(layer choice, generic prompt, PCA, fewer labels, shuffled embeddings, other
model, several layers or prompts, and the model's own text answers as extra
features).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

WS = Path(__file__).resolve().parents[1]
ALPHAS = np.logspace(-5, 5, 50)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def forward_transform(values: np.ndarray, kind: str) -> np.ndarray:
    return np.log(values) if kind == "log" else values.astype(float)


def inverse_transform(values: np.ndarray, kind: str) -> np.ndarray:
    return np.exp(values) if kind == "log" else values


# ----------------------------------------------------------------------------- ridge


def center_kernels(k_tt: torch.Tensor, k_vt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernels of features centred on the training rows' mean (fit_intercept=True)."""
    col = k_tt.mean(0, keepdim=True)
    tot = k_tt.mean()
    k_tt_c = k_tt - k_tt.mean(1, keepdim=True) - col + tot
    k_vt_c = k_vt - k_vt.mean(1, keepdim=True) - col + tot
    return k_tt_c, k_vt_c


def ridge_path(k_tt: torch.Tensor, k_vt: torch.Tensor, y: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """Ridge predictions for every alpha: (n_pred, n_alpha)."""
    k_tt_c, k_vt_c = center_kernels(k_tt, k_vt)
    ym = y.mean()
    evals, u = torch.linalg.eigh(k_tt_c)
    evals = evals.clamp(min=0)
    uy = u.T @ (y - ym)
    w = uy[:, None] / (evals[:, None] + alphas[None, :])
    return (k_vt_c @ u) @ w + ym


def group_splits(groups: np.ndarray, n_splits: int, seed: int | None) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = np.unique(groups)
    n_splits = min(n_splits, len(uniq))
    if n_splits < 2:
        return []
    if seed is None:
        return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))
    rng = np.random.default_rng(seed)
    fold_of = {g: i % n_splits for i, g in enumerate(rng.permutation(uniq))}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_splits)]


def standardize(blocks: list[np.ndarray], fit_rows: np.ndarray) -> list[torch.Tensor]:
    out = []
    rows = torch.as_tensor(np.asarray(fit_rows), device=DEV)
    for b in blocks:
        t = torch.as_tensor(b, dtype=DT, device=DEV)
        mu = t[rows].mean(0)
        sd = t[rows].std(0, unbiased=False)
        sd[sd == 0] = 1.0
        out.append((t - mu) / sd)
    return out


def fit_predict(
    blocks: list[np.ndarray],
    scale_grid: list[tuple[float, ...]],
    y: np.ndarray,
    groups: np.ndarray,
    train_rows: np.ndarray,
    pred_rows: np.ndarray,
    inner_seed: int | None,
) -> tuple[np.ndarray, dict]:
    """Standardise on train_rows, choose (block scales, alpha) by grouped inner CV, refit, predict pred_rows."""
    z = standardize(blocks, train_rows)
    tr = torch.as_tensor(train_rows, device=DEV)
    pr = torch.as_tensor(pred_rows, device=DEV)
    grams_tt = [b[tr] @ b[tr].T for b in z]
    grams_pt = [b[pr] @ b[tr].T for b in z]
    y_tr = torch.as_tensor(y[train_rows], dtype=DT, device=DEV)
    alphas = torch.as_tensor(ALPHAS, dtype=DT, device=DEV)
    splits = group_splits(groups[train_rows], 5, inner_seed)
    best = (math.inf, None, None)
    for scales in scale_grid:
        k = sum(s * s * g for s, g in zip(scales, grams_tt))
        if not splits:
            best = (0.0, scales, 1.0)
            break
        mse = torch.zeros(len(ALPHAS), dtype=DT, device=DEV)
        for itr, iva in splits:
            itr_t = torch.as_tensor(itr, device=DEV)
            iva_t = torch.as_tensor(iva, device=DEV)
            p = ridge_path(k[itr_t][:, itr_t], k[iva_t][:, itr_t], y_tr[itr_t], alphas)
            mse += ((p - y_tr[iva_t][:, None]) ** 2).mean(0)
        mse /= len(splits)
        i = int(torch.argmin(mse))
        if float(mse[i]) < best[0]:
            best = (float(mse[i]), scales, float(ALPHAS[i]))
    _, scales, alpha = best
    k_tt = sum(s * s * g for s, g in zip(scales, grams_tt))
    k_pt = sum(s * s * g for s, g in zip(scales, grams_pt))
    a = torch.as_tensor([alpha], dtype=DT, device=DEV)
    pred = ridge_path(k_tt, k_pt, y_tr, a)[:, 0].cpu().numpy()
    return pred, {"alpha": alpha, "block_scales": list(scales), "inner_cv_mse": best[0]}


# ----------------------------------------------------------------------------- features


class Cache:
    def __init__(self, tag: str):
        self.dir = WS / "method/cache" / tag
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self._arrays: dict[str, np.ndarray] = {}

    def layer(self, kind: str, layer: int) -> np.ndarray:
        if kind not in self._arrays:
            self._arrays[kind] = np.load(self.dir / f"{kind}.npy", mmap_mode="r")
        li = self.meta["layers"].index(layer)
        return np.asarray(self._arrays[kind][:, li, :], dtype=np.float64)


def text_block(text_tag: str, entities: list[str], specs: list[dict], train_n: int) -> np.ndarray:
    rows = read_csv(WS / "baseline/outputs" / text_tag / "completions.csv")
    val = {(r["entity"], r["variable"]): (float(r["text_value"]) if r["text_value"] else math.nan) for r in rows}
    cols = []
    for s in specs:
        v = np.array([val.get((e, s["variable"]), math.nan) for e in entities], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = forward_transform(np.where(v > 0, v, math.nan), s["transform"]) if s["transform"] == "log" else v
        med = np.nanmedian(v[:train_n])
        cols.append(np.where(np.isfinite(v), v, med))
    return np.stack(cols, axis=1)


def pca_features(x: np.ndarray, k: int) -> np.ndarray:
    """PCA fitted on all observations (paper Section 2.3)."""
    t = torch.as_tensor(x, dtype=DT, device=DEV)
    t = t - t.mean(0)
    u, s, _ = torch.linalg.svd(t, full_matrices=False)
    return (u[:, :k] * s[:k]).cpu().numpy()


# ----------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="llama3_8b", help="method/cache/<tag> hidden states")
    p.add_argument("--layers", type=int, nargs="+", default=[25], help="hidden_states indices (paper: 25)")
    p.add_argument("--prompt", default="completion", choices=["completion", "generic", "all_completion"])
    p.add_argument("--pca", type=int, default=0, help="0 = no PCA (paper default)")
    p.add_argument("--n-train", type=int, default=0, help="0 = every visible county; else a random subset")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--inner-seed", type=int, default=None, help="None = sklearn GroupKFold folds")
    p.add_argument("--shuffle-embeddings", action="store_true")
    p.add_argument("--text-features", default=None, help="tag of baseline/outputs/<tag> text answers to add")
    p.add_argument("--variables", nargs="*", default=None)
    p.add_argument("--no-oof", action="store_true", help="skip visible-county out-of-fold predictions")
    p.add_argument("--check-sklearn", action="store_true")
    p.add_argument("--out", type=Path, default=WS / "method/outputs/lme")
    a = p.parse_args()

    specs = read_csv(WS / "data/processed/county_variables.csv")
    if a.variables:
        specs = [s for s in specs if s["variable"] in a.variables]
    train = read_csv(WS / "data/processed/county_train.csv")
    test = read_csv(WS / "data/processed/county_test_entities.csv")
    entities = [r["entity"] for r in train] + [r["entity"] for r in test]
    groups = np.array([r["group"] for r in train] + [r["group"] for r in test])
    n_tr = len(train)
    cache = Cache(a.tag)
    if cache.meta["entities"] != entities:
        raise SystemExit("hidden-state cache was built for a different county list")
    all_specs = read_csv(WS / "data/processed/county_variables.csv")
    txt = text_block(a.text_features, entities, all_specs, n_tr) if a.text_features else None

    rng = np.random.default_rng(a.subset_seed)
    train_idx = np.arange(n_tr)
    if a.n_train:
        train_idx = np.sort(rng.choice(n_tr, size=a.n_train, replace=False))
    test_idx = np.arange(n_tr, len(entities))

    rows, info = [], {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "variables": {}}
    for spec in specs:
        var = spec["variable"]
        kinds = {"completion": [var], "generic": ["generic"], "all_completion": [s["variable"] for s in all_specs]}[a.prompt]
        emb = np.concatenate([cache.layer(k, l) for k in kinds for l in a.layers], axis=1)
        if a.shuffle_embeddings:
            emb = emb[np.random.default_rng(1234).permutation(len(emb))]
        if a.pca:
            emb = pca_features(emb, a.pca)
        blocks, grid = [emb], [(1.0,)]
        if txt is not None:
            blocks.append(txt)
            grid = [(1.0, s) for s in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)]
        y = np.full(len(entities), np.nan)
        y[:n_tr] = forward_transform(np.array([float(r[var]) for r in train]), spec["transform"])

        pred_test, fit_info = fit_predict(blocks, grid, y, groups, train_idx, test_idx, a.inner_seed)
        out = {e: v for e, v in zip((entities[i] for i in test_idx), pred_test)}
        oof_info = []
        if not a.no_oof:
            for otr, ova in group_splits(groups[:n_tr], 5, None):
                fit_rows = np.intersect1d(otr, train_idx) if a.n_train else otr
                pv, fi = fit_predict(blocks, grid, y, groups, fit_rows, ova, a.inner_seed)
                oof_info.append(fi)
                out.update({entities[i]: v for i, v in zip(ova, pv)})
        for e, v in out.items():
            rows.append({"entity": e, "variable": var, "prediction": repr(float(inverse_transform(np.array(v), spec["transform"])))})
        info["variables"][var] = {"test_fit": fit_info, "oof_fits": oof_info}
        print(f"{var}: alpha={fit_info['alpha']:.3g} scales={fit_info['block_scales']}", flush=True)

        if a.check_sklearn and var == "business_establishments_per_100k":
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            x = blocks[0]
            inner = list(GroupKFold(n_splits=5).split(x[train_idx], groups=groups[train_idx]))
            sk = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=inner, scoring="neg_mean_squared_error"))
            sk.fit(x[train_idx], y[train_idx])
            diff = float(np.max(np.abs(sk.predict(x[test_idx]) - pred_test)))
            info["sklearn_check"] = {"variable": var, "max_abs_diff": diff, "sklearn_alpha": float(sk[-1].alpha_), "alpha": fit_info["alpha"]}
            print(f"sklearn check: max |diff| = {diff:.3g}, alpha sklearn {sk[-1].alpha_:.3g} vs {fit_info['alpha']:.3g}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["entity", "variable", "prediction"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    info["model_path"] = cache.meta["model_path"]
    (a.out / "run_metadata.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {a.out / 'predictions.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
