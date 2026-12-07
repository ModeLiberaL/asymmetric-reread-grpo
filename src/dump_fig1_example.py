#!/usr/bin/env python3
"""Dump a single real mixed-failure rollout from `rl_dev` with exact token strings, ground-truth
categories, frozen reread tagger probabilities p_t, and centered weights for Uniform,
Asymmetric-Reread, Circular-Shift, and Value-Span-Only (used directly for Figure 1)."""
from __future__ import annotations

import argparse
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import generate_split_items, parse_and_verify
from c01_core import (
    _resolve_eos_and_pad,
    build_token_ground_truth,
    centered_weights,
    circular_shift_weights,
    evaluate_policy,
    select_base_dtype,
    value_span_probs,
)
from run_icml_arm import load_frozen_tagger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tagger-ckpt", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    _, pad_id = _resolve_eos_and_pad(tok, None)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    items = generate_split_items("rl_dev", n=80, seed=302, n_entries=4)
    base_model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
    base_model.eval()
    ev = evaluate_policy(
        base_model, tok, items, is_qwen3=False, max_new_tokens=128,
        batch_size=16, do_sample=True, temperature=0.85, n_samples=2, seed=404, verify_fn=parse_and_verify,
    )
    del base_model
    torch.cuda.empty_cache()

    # Select a clean mixed-failure completion with 1 distractor_copy value and >= 4 supported facts
    candidates = []
    for r in ev["_records"]:
        ver = r["ver"]
        if ver["parse_fail"] or not ver["qualifying_known_val"]:
            continue
        cats = [sp["category"] for sp in ver["asserted_spans"]]
        if "distractor_copy" in cats and ver["n_supported_asserted"] >= 4 and ver["n_unsupported_asserted"] == 1:
            candidates.append(r)
    if not candidates:
        candidates = [r for r in ev["_records"] if not r["ver"]["parse_fail"] and r["ver"]["qualifying_known_val"]]
    assert candidates, "No qualifying mixed-failure rollout found for Figure 1!"
    # Pick a concise, clean candidate (~32-44 tokens)
    candidates.sort(key=lambda r: abs(len(r["comp_ids"]) - 38))
    rec = candidates[0]

    tagger = load_frozen_tagger(Path(args.tagger_ckpt), tok, device, base_dtype)
    p_t = tagger.score_batch([rec["prompt_ids"]], [rec["comp_ids"]], micro_batch=1)[0].cpu()
    w_asym = centered_weights(p_t)
    w_circ = circular_shift_weights(w_asym, random.Random(2026))
    gt = build_token_ground_truth(tok, rec["comp_ids"], rec["item"], verify_fn=parse_and_verify)
    p_val = torch.tensor(value_span_probs(gt["spans"], gt["ver"]), dtype=torch.float32)
    w_val = centered_weights(p_val)

    tokens = [tok.decode([tid], skip_special_tokens=False) for tid in rec["comp_ids"]]
    out = {
        "prompt_id": rec["prompt_id"],
        "schema_name": rec["schema_name"],
        "response_text": rec["text"],
        "n_tokens": len(tokens),
        "n_supported_asserted": gt["ver"]["n_supported_asserted"],
        "n_unsupported_asserted": gt["ver"]["n_unsupported_asserted"],
        "tokens": tokens,
        "full_labels": gt["full_labels"],
        "known_val_mask": gt["known_val_mask"],
        "token_cats": gt["token_cats"],
        "p_tagger": [round(float(x), 5) for x in p_t.tolist()],
        "w_uniform": [1.0] * len(tokens),
        "w_asym": [round(float(x), 5) for x in w_asym.tolist()],
        "w_circ": [round(float(x), 5) for x in w_circ.tolist()],
        "w_val_only": [round(float(x), 5) for x in w_val.tolist()],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FIG1_EXAMPLE_SAVED: {args.out_json} (T={len(tokens)}, schema={rec['schema_name']})", flush=True)


if __name__ == "__main__":
    main()
