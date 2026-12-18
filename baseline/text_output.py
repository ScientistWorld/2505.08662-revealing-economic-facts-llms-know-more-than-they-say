#!/usr/bin/env python3
"""Direct-text baseline: what the language model *says* when prompted.

The paper's comparison point for LME is the model's own text output for the
same completion prompt ("The {variable} in {region} in {year} was"), decoded
greedily and parsed into a number (paper Section 2.4 and Appendix B.3):
the first number in the continuation, digit-group separators removed, unit
words (thousand/million/billion) applied, year-like tokens skipped, and answers
outside each variable's plausible range discarded.

Writes baseline/outputs/<tag>/completions.csv for every county and variable.
With --install-eval it also writes the fixed baseline files the evaluators use
(eval/train/text_baseline.csv, eval/test/text_baseline.csv). There a discarded
answer is replaced by the median of the visible training labels, so the
baseline gives a value for every county and is scored on the same rows as
every method.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

WS = Path(__file__).resolve().parents[1]

NUMBER = re.compile(
    r"(?P<sign>[-\u2212\u2013])?\s?\$?\s?(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<suffix>\s*(?:%|percent|per cent))?\s*(?P<mult>million|billion|thousand|k\b|m\b)?",
    re.IGNORECASE,
)
DECREASE = re.compile(r"(decrease|decline|drop|fell|loss|lost|down|shr[ai]nk)", re.IGNORECASE)
MULT = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_number(text: str, spec: dict) -> float:
    """First plausible number in a completion, or NaN."""
    for m in NUMBER.finditer(text):
        digits = m.group("digits")
        plain = digits.replace(",", "")
        value = float(plain)
        if "," not in digits and "." not in digits and len(plain) == 4 and 1990 <= value <= 2030:
            continue  # a year, not an answer
        mult = (m.group("mult") or "").lower()
        value *= MULT.get(mult, 1.0)
        negative = bool(m.group("sign")) or bool(DECREASE.search(text[max(0, m.start() - 30) : m.start()]))
        if negative and float(spec["plausible_min"]) < 0:
            value = -value
        lo, hi = float(spec["plausible_min"]), float(spec["plausible_max"])
        return value if lo <= value <= hi else math.nan
    return math.nan


def generate(model_path: str, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype, device_map="auto")
    model.eval()
    lengths = [len(tok(p)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (lengths[i], i))
    texts = [""] * len(prompts)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
            decoded = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for i, t in zip(idx, decoded):
                texts[i] = t.strip()
            if (start // batch_size) % 50 == 0:
                print(f"generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return texts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--install-eval", action="store_true", help="write the evaluators' fixed baseline files")
    p.add_argument("--reparse", action="store_true", help="reuse saved completions, only parse again")
    a = p.parse_args()

    specs = read_csv(WS / "data/processed/county_variables.csv")
    train = read_csv(WS / "data/processed/county_train.csv")
    test = read_csv(WS / "data/processed/county_test_entities.csv")
    ents = [r["entity"] for r in train] + [r["entity"] for r in test]
    out = WS / "baseline/outputs" / a.tag / "completions.csv"

    if a.reparse or out.exists():
        rows = read_csv(out)
    else:
        prompts, keys = [], []
        for spec in specs:
            for e in ents:
                prompts.append(f"The {spec['prompt_variable']} in {e} in {spec['year']} was")
                keys.append((e, spec["variable"]))
        texts = generate(a.model_path, prompts, a.max_new_tokens, a.batch_size)
        rows = [{"entity": e, "variable": v, "completion": t} for (e, v), t in zip(keys, texts)]
    by_spec = {s["variable"]: s for s in specs}
    for r in rows:
        value = parse_number(r["completion"], by_spec[r["variable"]])
        r["text_value"] = "" if math.isnan(value) else repr(value)
    write_csv(out, [{k: r[k] for k in ("entity", "variable", "completion", "text_value")} for r in rows])
    for spec in specs:
        vals = [r for r in rows if r["variable"] == spec["variable"]]
        ok = sum(1 for r in vals if r["text_value"])
        print(f"{a.tag} {spec['variable']}: parsed {ok}/{len(vals)}; e.g. {vals[0]['completion']!r}")

    if a.install_eval:
        medians = {s["variable"]: statistics.median(float(r[s["variable"]]) for r in train) for s in specs}
        train_set = {r["entity"] for r in train}
        for side, keep in (("train", lambda e: e in train_set), ("test", lambda e: e not in train_set)):
            base = []
            for r in rows:
                if not keep(r["entity"]):
                    continue
                parsed = bool(r["text_value"])
                base.append(
                    {
                        "entity": r["entity"],
                        "variable": r["variable"],
                        "parsed": int(parsed),
                        "text_prediction": r["text_value"] if parsed else repr(medians[r["variable"]]),
                    }
                )
            write_csv(WS / "eval" / side / "text_baseline.csv", base)
            print(f"installed eval/{side}/text_baseline.csv ({len(base)} rows)")


if __name__ == "__main__":
    main()
