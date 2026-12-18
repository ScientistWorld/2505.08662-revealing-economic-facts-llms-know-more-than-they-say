#!/usr/bin/env python3
"""GPU step of LME: last-token hidden states of completion prompts.

For every county (visible-label states and held-out states) and every prompt
kind (one completion prompt per variable, plus the paper's generic prompt) this
saves the hidden state of the prompt's final token at the requested layers:

    method/cache/<tag>/<prompt_kind>.npy   float16, shape (n_entities, n_layers, hidden)
    method/cache/<tag>/meta.json           entity order, layers, prompts, model path

Prompt (paper, Section 2.2):  "The {variable} in {region} in {year} was"
Generic prompt (paper):       "{region} in 2019"

Rows are padded on the left and positions are taken from the attention mask,
so a prompt's hidden states do not depend on which other prompts share its batch.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def entities() -> list[str]:
    train = read_csv(WS / "data/processed/county_train.csv")
    test = read_csv(WS / "data/processed/county_test_entities.csv")
    return [r["entity"] for r in train] + [r["entity"] for r in test]


def prompt_kinds() -> dict[str, str]:
    """prompt kind -> template with {entity}."""
    kinds = {}
    for spec in read_csv(WS / "data/processed/county_variables.csv"):
        kinds[spec["variable"]] = f"The {spec['prompt_variable']} in {{entity}} in {spec['year']} was"
    kinds["generic"] = "{entity} in 2019"
    return kinds


def load_model(path: str):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype, device_map="auto")
    model.eval()
    return tok, model


@torch.inference_mode()
def embed(tok, model, prompts: list[str], layers: list[int], batch_size: int) -> np.ndarray:
    lengths = [len(tok(p)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (lengths[i], i))
    out = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        hs = model(**enc, position_ids=pos, output_hidden_states=True, use_cache=False).hidden_states
        vec = torch.stack([hs[l][:, -1, :] for l in layers], dim=1).float().cpu().numpy().astype(np.float16)
        if out is None:
            out = np.zeros((len(prompts), len(layers), vec.shape[-1]), dtype=np.float16)
        out[idx] = vec
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True, help="indices into hidden_states (0 = embeddings)")
    p.add_argument("--kinds", nargs="*", default=None, help="subset of prompt kinds (default: all)")
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()

    out_dir = WS / "method/cache" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ents = entities()
    kinds = prompt_kinds()
    wanted = a.kinds or list(kinds)
    meta_path = out_dir / "meta.json"
    meta = {
        "model_path": a.model_path,
        "layers": a.layers,
        "entities": ents,
        "templates": {k: kinds[k] for k in wanted},
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("entities") != ents or old.get("layers") != a.layers:
            raise SystemExit(f"{meta_path} was written for another entity list or layer set")
        meta["templates"] = {**old.get("templates", {}), **meta["templates"]}
    todo = [k for k in wanted if not (out_dir / f"{k}.npy").exists()]
    if not todo:
        print(f"{a.tag}: all prompt kinds already extracted")
        meta_path.write_text(json.dumps(meta, indent=1))
        return
    tok, model = load_model(a.model_path)
    n_hidden = model.config.num_hidden_layers
    print(f"{a.tag}: {len(ents)} entities, {n_hidden} transformer layers, layers {a.layers}", flush=True)
    for kind in todo:
        prompts = [kinds[kind].format(entity=e) for e in ents]
        arr = embed(tok, model, prompts, a.layers, a.batch_size)
        np.save(out_dir / f"{kind}.npy", arr)
        print(f"{a.tag}/{kind}: saved {arr.shape}; example prompt: {prompts[0]!r}", flush=True)
    meta["num_hidden_layers"] = n_hidden
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
