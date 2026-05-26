#!/usr/bin/env python3
"""Linear model on embeddings (LME) reproduction for county statistics."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer


def transform(values: np.ndarray, kind: str) -> np.ndarray:
    values = values.astype(float)
    if kind == "log":
        return np.log(values)
    if kind == "cubic":
        return np.sign(values) * np.abs(values) ** (1.0 / 3.0)
    return values


def parse_number(text: str, unit_hint: str) -> float:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return math.nan
    value = float(matches[-1].replace(",", ""))
    lower = text.lower()
    if re.search(r"\b(billion|bn)\b", lower):
        value *= 1_000_000_000.0
    elif re.search(r"\b(million|mn)\b", lower):
        value *= 1_000_000.0
    elif re.search(r"\b(thousand|k)\b", lower):
        value *= 1_000.0
    if unit_hint == "percent" and 0 <= value <= 1 and ("%" in text or "percent" in lower):
        value *= 100.0
    return value


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def embed_prompts(tokenizer, model, prompts: list[str], layer_index: int, batch_size: int) -> np.ndarray:
    vectors = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        outputs = model(**encoded, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states
        idx = layer_index if layer_index >= 0 else len(hidden_states) + layer_index
        # Decoder-only generation uses left padding, so the final prompt token
        # is at the final padded sequence position for every row in the batch.
        last_positions = torch.full(
            (len(batch),),
            encoded["input_ids"].shape[1] - 1,
            device=model.device,
            dtype=torch.long,
        )
        batch_vectors = hidden_states[idx][torch.arange(len(batch), device=model.device), last_positions, :]
        vectors.append(batch_vectors.detach().float().cpu().numpy())
        print(f"embedded {min(start + batch_size, len(prompts))}/{len(prompts)} prompts", flush=True)
    return np.vstack(vectors)


@torch.inference_mode()
def embed_prompt(tokenizer, model, prompt: str, layer_index: int) -> np.ndarray:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model(**encoded, output_hidden_states=True, use_cache=False)
    hidden_states = outputs.hidden_states
    idx = layer_index if layer_index >= 0 else len(hidden_states) + layer_index
    return hidden_states[idx][0, -1, :].detach().float().cpu().numpy()


@torch.inference_mode()
def generate_texts(tokenizer, model, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        print(f"generated text for {min(start + batch_size, len(prompts))}/{len(prompts)} prompts", flush=True)
    return [text.strip() for text in outputs]


def make_prompt(variable_name: str, entity: str, year: int) -> str:
    return f"The {variable_name} in {entity} in {year} was"


def grouped_ridge_predictions(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: int,
    pca_components: int | None = None,
) -> np.ndarray:
    unique_groups = np.unique(groups)
    n_splits = min(folds, len(unique_groups))
    alphas = np.logspace(-5, 5, 50)
    preds = np.full(len(y), np.nan)
    outer = GroupKFold(n_splits=n_splits)
    features = x
    if pca_components is not None:
        n_components = min(pca_components, x.shape[0], x.shape[1])
        # The paper fits PCA on all observations before cross-validated ridge.
        features = PCA(n_components=n_components, random_state=0).fit_transform(x)
    for train_idx, test_idx in outer.split(x, y, groups):
        train_groups = groups[train_idx]
        inner_splits = min(5, len(np.unique(train_groups)))
        if inner_splits >= 2:
            inner = GroupKFold(n_splits=inner_splits)
            cv = inner.split(features[train_idx], y[train_idx], train_groups)
        else:
            cv = None
        model = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=alphas, cv=cv, scoring="neg_mean_squared_error"),
        )
        model.fit(features[train_idx], y[train_idx])
        preds[test_idx] = model.predict(features[test_idx])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/county_economic.csv"))
    parser.add_argument("--variables", type=Path, default=Path("data/processed/county_variables.csv"))
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("method/outputs/core"))
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--layer-index", type=int, default=-8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit-variables", nargs="*", default=None)
    parser.add_argument("--skip-text", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    meta = pd.read_csv(args.variables).set_index("variable").to_dict("index")
    variable_names = args.limit_variables or list(meta.keys())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_path)
    print(f"Loaded model from {args.model_path}", flush=True)
    records = []
    summary = {}
    for variable in variable_names:
        spec = meta[variable]
        print(f"Running variable: {variable}", flush=True)
        prompts = [make_prompt(spec["prompt_name"], entity, args.year) for entity in df["entity"]]
        embeddings = embed_prompts(tokenizer, model, prompts, args.layer_index, args.batch_size)
        y_raw = df[variable].to_numpy(dtype=float)
        y = transform(y_raw, spec["transform"])
        pred_lme = grouped_ridge_predictions(
            embeddings,
            y,
            df["group"].to_numpy(),
            args.folds,
            pca_components=args.pca_components,
        )

        text_values = np.full(len(df), np.nan)
        text_outputs = [""] * len(df)
        if not args.skip_text:
            text_outputs = generate_texts(tokenizer, model, prompts, args.max_new_tokens, args.batch_size)
            for i, text in enumerate(text_outputs):
                text_values[i] = parse_number(text, spec["unit_hint"])

        pred_text = transform(text_values, spec["transform"])
        valid_text = np.isfinite(pred_text) & np.isfinite(y)
        valid_compare = valid_text & np.isfinite(pred_lme)
        if args.skip_text:
            lme_spear = float(spearmanr(y, pred_lme, nan_policy="omit").statistic)
            text_spear = math.nan
        else:
            # Match the paper's comparison protocol: text and LME are evaluated
            # on the same parseable direct-output observations.
            lme_spear = (
                float(spearmanr(y[valid_compare], pred_lme[valid_compare]).statistic)
                if valid_compare.sum() >= 3
                else math.nan
            )
            text_spear = (
                float(spearmanr(y[valid_compare], pred_text[valid_compare]).statistic)
                if valid_compare.sum() >= 3
                else math.nan
            )
        summary[variable] = {
            "lme_spearman": lme_spear,
            "text_spearman": text_spear,
            "text_response_rate": float(valid_text.mean()),
            "comparison_observations": int(valid_compare.sum()),
        }
        print(f"Finished {variable}: {summary[variable]}", flush=True)

        for i, row in df.iterrows():
            records.append(
                {
                    "experiment": "county_statistics_core",
                    "variable": variable,
                    "entity": row["entity"],
                    "group": row["group"],
                    "truth_raw": y_raw[i],
                    "truth_transformed": y[i],
                    "lme_prediction": pred_lme[i],
                    "text_prediction_raw": text_values[i],
                    "text_prediction_transformed": pred_text[i],
                    "text_output": text_outputs[i],
                }
            )

    pd.DataFrame(records).to_csv(args.output_dir / "predictions.csv", index=False)
    with (args.output_dir / "run_metadata.json").open("w") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "layer_index": args.layer_index,
                "year": args.year,
                "folds": args.folds,
                "pca_components": args.pca_components,
                "variables": variable_names,
                "summary": summary,
            },
            f,
            indent=2,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
