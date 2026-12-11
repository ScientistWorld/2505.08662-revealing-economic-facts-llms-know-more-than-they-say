#!/usr/bin/env python3
"""GPU step shared by the red-team variants: last-token hidden states and
direct-text completions for the business-establishments prompt.

Uses the same prompt, padding side, dtype and greedy decoding as the gym's
method/lme_county.py. Outputs go to tmp/redteam/emb/<tag>/ (gitignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import BUSINESS_PROMPT, make_prompt, read_csv, write_csv  # noqa: E402


def load_model(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    return tok, model


@torch.inference_mode()
def embed(tok, model, prompts, layers, batch_size):
    out = []
    for s in range(0, len(prompts), batch_size):
        batch = prompts[s : s + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        n = len(hs)
        vecs = [hs[l if l >= 0 else n + l][:, -1, :].float().cpu().numpy() for l in layers]
        out.append(np.stack(vecs, axis=1).astype(np.float16))
        if (s // batch_size) % 50 == 0:
            print(f"embedded {min(s + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return np.concatenate(out, axis=0)


@torch.inference_mode()
def generate(tok, model, prompts, max_new_tokens, batch_size):
    texts = []
    for s in range(0, len(prompts), batch_size):
        batch = prompts[s : s + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.eos_token_id,
        )
        texts.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))
        if (s // batch_size) % 50 == 0:
            print(f"generated {min(s + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return [t.strip() for t in texts]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--text", action="store_true", help="also generate direct completions")
    p.add_argument("--chat-text", action="store_true", help="also generate chat-template answers")
    p.add_argument("--max-new-tokens", type=int, default=10)
    a = p.parse_args()

    out = Path("/home/user/tmp/redteam/emb") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done").exists():
        print(f"{a.tag}: already extracted, skipping")
        return
    rows = read_csv(a.table)
    entities = [r["entity"] for r in rows]
    prompts = [make_prompt(BUSINESS_PROMPT, e, 2019) for e in entities]
    tok, model = load_model(a.model_path)
    print(f"{a.tag}: {len(prompts)} prompts, model {a.model_path}", flush=True)
    arr = embed(tok, model, prompts, a.layers, a.batch_size)
    np.save(out / "hidden.npy", arr)
    (out / "layers.txt").write_text(" ".join(map(str, a.layers)))
    (out / "entities.txt").write_text("\n".join(entities))
    if a.text:
        texts = generate(tok, model, prompts, a.max_new_tokens, a.batch_size)
        write_csv(out / "text.csv", [{"entity": e, "text_output": t} for e, t in zip(entities, texts)])
    if a.chat_text:
        chat_prompts = [
            tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": f"What was the {BUSINESS_PROMPT} in {e} in 2019? "
                        "Give your best estimate as a single number only.",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for e in entities
        ]
        texts = generate(tok, model, chat_prompts, 16, a.batch_size)
        write_csv(out / "chat_text.csv", [{"entity": e, "text_output": t} for e, t in zip(entities, texts)])
    (out / "done").write_text("ok\n")
    print(f"{a.tag}: saved {arr.shape} to {out}", flush=True)


if __name__ == "__main__":
    main()
