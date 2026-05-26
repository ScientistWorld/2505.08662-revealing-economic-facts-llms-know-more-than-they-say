#!/usr/bin/env python3
"""Build a compact county-level benchmark table from CORGIS demographics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


VARIABLES = {
    "population": {
        "source": "Population.2020 Population",
        "prompt_name": "population",
        "transform": "log",
        "unit_hint": "people",
    },
    "median_household_income": {
        "source": "Income.Median Houseold Income",
        "prompt_name": "median household income",
        "transform": "log",
        "unit_hint": "US dollars",
    },
    "per_capita_income": {
        "source": "Income.Per Capita Income",
        "prompt_name": "per capita income",
        "transform": "log",
        "unit_hint": "US dollars",
    },
    "median_home_value": {
        "source": "Housing.Median Value of Owner-Occupied Units",
        "prompt_name": "median value of owner-occupied housing units",
        "transform": "log",
        "unit_hint": "US dollars",
    },
    "bachelor_degree_or_higher": {
        "source": "Education.Bachelor's Degree or Higher",
        "prompt_name": "percentage of adults with a bachelor's degree or higher",
        "transform": "none",
        "unit_hint": "percent",
    },
    "business_establishments_per_100k": {
        "source": None,
        "prompt_name": "number of business establishments per 100,000 people",
        "transform": "log",
        "unit_hint": "establishments per 100,000 people",
    },
}

DERIVED_COLUMNS = {
    "business_establishments_per_100k": ["Employment.Firms.Total", "Population.2020 Population"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/downloads/county_demographics.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/county_economic.csv"))
    parser.add_argument("--max-counties", type=int, default=900)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    source_columns = [spec["source"] for spec in VARIABLES.values() if spec["source"] is not None]
    derived_columns = sorted({col for cols in DERIVED_COLUMNS.values() for col in cols})
    columns = list(dict.fromkeys(["County", "State"] + source_columns + derived_columns))
    df = raw[columns].copy()
    df = df.replace(-1, pd.NA).dropna()
    df["entity"] = df["County"].astype(str) + ", " + df["State"].astype(str)
    df["group"] = df["State"].astype(str)

    out = df[["entity", "group"]].copy()
    for name, spec in VARIABLES.items():
        if name == "business_establishments_per_100k":
            firms = pd.to_numeric(df["Employment.Firms.Total"], errors="coerce")
            population = pd.to_numeric(df["Population.2020 Population"], errors="coerce")
            out[name] = firms / population * 100_000.0
        else:
            out[name] = pd.to_numeric(df[spec["source"]], errors="coerce")
    out = out.dropna()
    out = out[(out["population"] > 0) & (out["business_establishments_per_100k"] > 0)]

    # Keep whole state groups together to preserve grouped evaluation semantics.
    states = pd.Series(out["group"].unique()).sample(frac=1.0, random_state=args.seed).tolist()
    chosen = []
    total = 0
    for state in states:
        n = int((out["group"] == state).sum())
        if total + n <= args.max_counties or total < args.max_counties * 0.75:
            chosen.append(state)
            total += n
    out = out[out["group"].isin(chosen)].sort_values(["group", "entity"]).reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    meta = []
    for name, spec in VARIABLES.items():
        meta.append({"variable": name, **{k: v for k, v in spec.items() if k != "source"}})
    pd.DataFrame(meta).to_csv(args.output.with_name("county_variables.csv"), index=False)
    print(f"Wrote {len(out)} counties across {out['group'].nunique()} states to {args.output}")


if __name__ == "__main__":
    main()
