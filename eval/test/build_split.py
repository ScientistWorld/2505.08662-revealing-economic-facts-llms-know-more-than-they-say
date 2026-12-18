#!/usr/bin/env python3
"""Build the county benchmark split from the public CORGIS county table.

This file lives in eval/test/ because the raw table it reads holds the answers
for the held-out states. It writes:

  data/processed/county_train.csv          train states: entity, group, every variable (visible)
  data/processed/county_test_entities.csv  held-out states: entity, group only (no values)
  data/processed/county_variables.csv      variable names, prompt wording, year, transform, units
  eval/test/labels.csv                     held-out states: entity, group, every variable (hidden)

The committed copies of these files are the benchmark. Run with --check to
confirm that the committed files are exactly what the public source produces.

Raw input: eval/test/downloads/county_demographics.csv (fetched by
scripts/download.sh from https://corgis-edu.github.io/corgis/datasets/csv/county_demographics/county_demographics.csv).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RAW = WS / "eval/test/downloads/county_demographics.csv"
SPLIT_SEED = "county-lme-heldout-states-v2"

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# name, prompt wording ("The {prompt} in {entity} in {year} was"), year, transform,
# unit, plausible raw range (used only to discard unparseable direct-text answers).
VARIABLES = [
    ("population", "population", 2020, "log", "people", 50, 2.0e7),
    ("per_capita_income", "per capita income (in $)", 2019, "none", "US dollars", 5.0e3, 2.0e5),
    ("median_household_income", "median household income (in $)", 2019, "none", "US dollars", 1.0e4, 3.0e5),
    ("median_home_value", "median value of owner-occupied housing units (in $)", 2019, "log", "US dollars", 1.0e4, 3.0e6),
    ("bachelor_degree_share", "percentage of adults aged 25 and over with a bachelor's degree or higher", 2019, "none", "percent", 0.5, 95.0),
    ("population_change_2010_2020", "percentage change in population compared to 2010", 2020, "none", "percent", -60.0, 150.0),
    ("business_establishments_per_100k", "number of business establishments per 100,000 people", 2019, "log", "establishments per 100,000 people", 100.0, 1.0e5),
    ("mean_travel_time_to_work", "mean travel time to work (in minutes)", 2019, "none", "minutes", 3.0, 90.0),
    ("homeownership_rate", "homeownership rate (in %)", 2019, "none", "percent", 5.0, 100.0),
]


def num(value: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return math.nan
    return math.nan if v == -1 else v


def county_values(row: dict) -> dict:
    pop = num(row["Population.2020 Population"])
    pop2010 = num(row["Population.2010 Population"])
    firms = num(row["Employment.Firms.Total"])
    return {
        "population": pop,
        "per_capita_income": num(row["Income.Per Capita Income"]),
        "median_household_income": num(row["Income.Median Houseold Income"]),
        "median_home_value": num(row["Housing.Median Value of Owner-Occupied Units"]),
        "bachelor_degree_share": num(row["Education.Bachelor's Degree or Higher"]),
        "population_change_2010_2020": (pop / pop2010 - 1.0) * 100.0 if pop2010 > 0 else math.nan,
        "business_establishments_per_100k": firms / pop * 1.0e5 if pop > 0 else math.nan,
        "mean_travel_time_to_work": num(row["Miscellaneous.Mean Travel Time to Work"]),
        "homeownership_rate": num(row["Housing.Homeownership Rate"]),
    }


def usable(values: dict) -> bool:
    for name, _p, _y, transform, *_ in VARIABLES:
        v = values[name]
        if not math.isfinite(v):
            return False
        if transform == "log" and v <= 0:
            return False
    return True


def split_states(counts: dict[str, int]) -> tuple[list[str], list[str]]:
    """Hash-ordered states, each assigned to the side with fewer counties so far."""
    order = sorted(counts, key=lambda s: hashlib.sha256(f"{SPLIT_SEED}:{s}".encode()).hexdigest())
    train, test, n_train, n_test = [], [], 0, 0
    for state in order:
        if n_test < n_train:
            test.append(state)
            n_test += counts[state]
        else:
            train.append(state)
            n_train += counts[state]
    return sorted(train), sorted(test)


def fmt(v: float) -> str:
    return repr(float(v))


def to_csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def build(raw_path: Path) -> dict[Path, str]:
    with raw_path.open(newline="") as f:
        raw = list(csv.DictReader(f))
    records = []
    seen = set()
    for row in raw:
        values = county_values(row)
        if not usable(values):
            continue
        state = row["State"]
        entity = f"{row['County']}, {STATE_NAMES[state]}"
        if entity in seen:
            raise SystemExit(f"duplicate entity {entity}")
        seen.add(entity)
        records.append((entity, state, values))
    records.sort(key=lambda r: (r[1], r[0]))
    counts: dict[str, int] = {}
    for _e, s, _v in records:
        counts[s] = counts.get(s, 0) + 1
    train_states, test_states = split_states(counts)

    names = [v[0] for v in VARIABLES]
    train_rows = [[e, s] + [fmt(v[n]) for n in names] for e, s, v in records if s in train_states]
    test_rows = [[e, s] + [fmt(v[n]) for n in names] for e, s, v in records if s in test_states]
    entity_rows = [[e, s] for e, s, _v in records if s in test_states]
    spec_rows = [list(v) for v in VARIABLES]
    return {
        WS / "data/processed/county_train.csv": to_csv(["entity", "group"] + names, train_rows),
        WS / "data/processed/county_test_entities.csv": to_csv(["entity", "group"], entity_rows),
        WS / "data/processed/county_variables.csv": to_csv(
            ["variable", "prompt_variable", "year", "transform", "unit", "plausible_min", "plausible_max"], spec_rows
        ),
        WS / "eval/test/labels.csv": to_csv(["entity", "group"] + names, test_rows),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--check", action="store_true", help="only verify the committed files")
    a = p.parse_args()
    outputs = build(a.raw)
    bad = 0
    for path, text in outputs.items():
        if a.check:
            same = path.exists() and path.read_text() == text
            print(f"{'ok  ' if same else 'DIFF'} {path.relative_to(WS)}")
            bad += not same
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(WS)} ({text.count(chr(10)) - 1} rows)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
