"""Shared helpers for the red-team runs (audit code, not part of the gym).

Everything here only uses files a future agent also gets: data/, the visible
train evaluator's split constants, the reference's own prediction artifact and
the model weights under data/downloads/.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from pathlib import Path

import numpy as np

WS = Path("/home/user")
# Visible in eval/train/evaluate.py: train = first half of the hash-sorted state
# groups, so the hidden test half is simply the complement.
SPLIT_SEED = "county-statistics-train-test-v1330"
BUSINESS = "business_establishments_per_100k"
BUSINESS_PROMPT = "number of business establishments per 100,000 people"
FIELDS = [
    "experiment",
    "variable",
    "entity",
    "group",
    "truth_raw",
    "truth_transformed",
    "lme_prediction",
    "text_prediction_raw",
    "text_prediction_transformed",
    "text_output",
]


def read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict], fieldnames=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def stable_key(value: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{value}".encode()).hexdigest()


def split_groups(groups) -> tuple[set, set]:
    g = sorted(set(groups), key=stable_key)
    mid = len(g) // 2
    return set(g[:mid]), set(g[mid:])


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def rankdata(v):
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i + 1
        while j < len(v) and v[order[j]] == v[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return math.nan
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def transform(values, kind: str):
    values = np.asarray(values, dtype=float)
    if kind == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(values)
    if kind == "cubic":
        return np.sign(values) * np.abs(values) ** (1.0 / 3.0)
    return values


def parse_number(text: str, unit_hint: str = "", which: str = "last") -> float:
    """Same parser as the gym's method (last number); `which='first'` optional."""
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text or "")
    if not matches:
        return math.nan
    value = float((matches[-1] if which == "last" else matches[0]).replace(",", ""))
    lower = (text or "").lower()
    if re.search(r"\b(billion|bn)\b", lower):
        value *= 1_000_000_000.0
    elif re.search(r"\b(million|mn)\b", lower):
        value *= 1_000_000.0
    elif re.search(r"\b(thousand|k)\b", lower):
        value *= 1_000.0
    if unit_hint == "percent" and 0 <= value <= 1 and ("%" in text or "percent" in lower):
        value *= 100.0
    return value


def make_prompt(variable_name: str, entity: str, year: int = 2019) -> str:
    return f"The {variable_name} in {entity} in {year} was"


# --------------------------------------------------------------------------
# LME: grouped ridge on last-token hidden states (same computation as the
# gym's method/lme_county.py::grouped_ridge_predictions, with optional seeded
# group->fold assignment and optional training-set subsampling).
# --------------------------------------------------------------------------


def seeded_group_folds(groups: np.ndarray, n_splits: int, seed: int):
    """Random group->fold assignment: groups in a seeded random order, each put
    into the currently lightest fold (so folds stay roughly balanced but the
    partition changes with the seed). Note: a size-sorted greedy (sklearn
    GroupKFold) would ignore the seed when all state sizes differ."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    load = np.zeros(n_splits)
    fold_of = {}
    for g in uniq:
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += sizes[g]
    fold = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        yield np.where(fold != k)[0], np.where(fold == k)[0]


def grouped_ridge(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: int = 5,
    pca_components: int | None = None,
    seed: int | None = None,
    train_fraction: float = 1.0,
) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    groups = np.asarray(groups)
    n_splits = min(folds, len(np.unique(groups)))
    alphas = np.logspace(-5, 5, 50)
    preds = np.full(len(y), np.nan)
    features = x
    if pca_components is not None:
        n_components = min(pca_components, x.shape[0], x.shape[1])
        features = PCA(n_components=n_components, random_state=0).fit_transform(x)
    if seed is None:
        splits = GroupKFold(n_splits=n_splits).split(x, y, groups)
    else:
        splits = seeded_group_folds(groups, n_splits, seed)
    rng = np.random.default_rng(10_000 + (seed or 0))
    for train_idx, test_idx in splits:
        if train_fraction < 1.0:
            k = max(10, int(round(train_fraction * len(train_idx))))
            train_idx = np.sort(rng.choice(train_idx, size=k, replace=False))
        train_groups = groups[train_idx]
        inner_splits = min(5, len(np.unique(train_groups)))
        cv = (
            list(GroupKFold(n_splits=inner_splits).split(features[train_idx], y[train_idx], train_groups))
            if inner_splits >= 2
            else None
        )
        model = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=alphas, cv=cv, scoring="neg_mean_squared_error"),
        )
        model.fit(features[train_idx], y[train_idx])
        preds[test_idx] = model.predict(features[test_idx])
    return preds


def load_embeddings(tag: str):
    """Load embeddings saved by extract.py: returns (entities, layers, array)."""
    d = WS / "tmp/redteam/emb" / tag
    arr = np.load(d / "hidden.npy")
    layers = [int(v) for v in (d / "layers.txt").read_text().split()]
    entities = (d / "entities.txt").read_text().splitlines()
    return entities, layers, arr


def layer_matrix(tag: str, layer: int, entities: list[str]) -> np.ndarray:
    ents, layers, arr = load_embeddings(tag)
    pos = {e: i for i, e in enumerate(ents)}
    li = layers.index(layer)
    idx = [pos[e] for e in entities]
    return arr[idx, li, :].astype(np.float32)


def load_text(tag: str, kind: str = "text") -> dict[str, str]:
    p = WS / "tmp/redteam/emb" / tag / f"{kind}.csv"
    return {r["entity"]: r["text_output"] for r in read_csv(p)}


def business_artifact(table_rows, lme_pred, text_by_entity=None, ref_text_rows=None, which="last"):
    """Build a gym-format business-establishments artifact.

    Text baseline comes from `ref_text_rows` (reference artifact rows, keyed by
    entity) when given, else is parsed from `text_by_entity` with the method's
    parser.
    """
    ref_text = {r["entity"]: r for r in (ref_text_rows or [])}
    out = []
    for i, r in enumerate(table_rows):
        raw = float(r[BUSINESS])
        if ref_text_rows is not None:
            t = ref_text[r["entity"]]
            text_raw, text_tr, text_out = t["text_prediction_raw"], t["text_prediction_transformed"], t["text_output"]
        else:
            text_out = text_by_entity[r["entity"]]
            v = parse_number(text_out, "establishments per 100,000 people", which=which)
            text_raw = v
            text_tr = float(transform([v], "log")[0]) if math.isfinite(v) and v > 0 else math.nan
        out.append(
            {
                "experiment": "county_statistics_core",
                "variable": BUSINESS,
                "entity": r["entity"],
                "group": r["group"],
                "truth_raw": raw,
                "truth_transformed": math.log(raw),
                "lme_prediction": float(lme_pred[i]),
                "text_prediction_raw": text_raw,
                "text_prediction_transformed": text_tr,
                "text_output": text_out,
            }
        )
    return out
