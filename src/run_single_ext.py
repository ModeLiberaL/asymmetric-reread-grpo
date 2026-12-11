#!/usr/bin/env python3
"""Isolated single-process runner for ONE (arm, seed) of the prospective Stage 1-Ext study.

Guarantees:
  - Fresh Python process and fresh CUDA context per run (zero cross-run state or hook carryover).
  - Single-init activation checkpointing (`emb_hooks_before_init_end == [0, 1, 1]`).
  - Strictly final-only greedy evaluation on frozen RL-Test-400-Ext (rl_test, seed=502, N=400).
  - Shared frozen training-side diagnostic probe batch for cross-arm KL attribution.
  - Zero cross-seed summary computation or peeking during execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import socket
import sys
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import generate_split_items, verify_disjointness
from c01_core import (
    FrozenRereadTagger,
    attach_lora,
    evaluate_policy,
    get_lora_state,
    select_base_dtype,
    train_drgrpo_arm,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_tagger(ckpt_dir: Path, tokenizer, device: torch.device, base_dtype: torch.dtype) -> FrozenRereadTagger:
    backbone = AutoModelForCausalLM.from_pretrained(ckpt_dir / "backbone", dtype=base_dtype).to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    tagger = FrozenRereadTagger(backbone, tokenizer, device)
    tagger.head.load_state_dict(torch.load(ckpt_dir / "head.pt", map_location=device, weights_only=True))
    for p in tagger.head.parameters():
        p.requires_grad = False
    tagger.head.eval()
    tagger.frozen = True
    return tagger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--is-qwen3", action="store_true")
    ap.add_argument("--tagger-ckpt", required=True)
    ap.add_argument("--probe-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", required=True, choices=["uniform", "asymmetric_reread", "circular_shift_reread"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perm-index", type=int, default=-1)
    ap.add_argument("--arm-pos", type=int, default=-1)
    ap.add_argument("--shard-name", default="unknown")
    ap.add_argument("--n-entries", type=int, default=4)
    ap.add_argument("--test-seed", type=int, default=502)
    ap.add_argument("--wall-budget-sec", type=float, default=420.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-lora", action="store_true")
    args = ap.parse_args()

    verify_disjointness()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_json = out_dir / f"run_{args.arm}_seed{args.seed}.json"
    preds_jsonl = out_dir / f"preds_{args.arm}_seed{args.seed}.jsonl"
    lora_path = out_dir / f"lora_{args.arm}_seed{args.seed}.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    is_small_vram = (device.type == "cuda" and vram_gb < 20.0)
    eval_bs = 16 if is_small_vram else 32
    prompts_per_step = 4 if is_small_vram else 8
    mb_lp = 2 if is_small_vram else 8
    mb_tag = 4 if is_small_vram else 8

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rl_train_items = generate_split_items("rl_train", n=600, seed=201, n_entries=args.n_entries)
    rl_test_items = generate_split_items("rl_test", n=400, seed=args.test_seed, n_entries=args.n_entries)
    probe_path = Path(args.probe_file)
    shared_probe_batch = json.loads(probe_path.read_text(encoding="utf-8"))

    tagger = None
    tagger_head_sha = None
    if args.arm in {"asymmetric_reread", "circular_shift_reread"}:
        ckpt_dir = Path(args.tagger_ckpt)
        tagger = load_frozen_tagger(ckpt_dir, tokenizer, device, base_dtype)
        tagger_head_sha = sha256_file(ckpt_dir / "head.pt")

    policy_model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
    lora_mods = attach_lora(policy_model, r=16, alpha=32.0)

    t_run = time.perf_counter()
    train_stats = train_drgrpo_arm(
        arm_name=args.arm,
        model=policy_model,
        tokenizer=tokenizer,
        lora_mods=lora_mods,
        train_items=rl_train_items,
        seed=args.seed,
        is_qwen3=args.is_qwen3,
        tagger=tagger,
        wall_budget_sec=args.wall_budget_sec,
        prompts_per_step=prompts_per_step,
        G=4,
        max_new_tokens=128,
        temperature=0.85,
        ppo_epochs=2,
        clip_eps=0.2,
        lr=args.lr,
        grad_clip=1.0,
        micro_batch_lp=mb_lp,
        micro_batch_tag=mb_tag,
        shared_probe_batch=shared_probe_batch,
        kl_beta=0.0,
        gate_parse_fail=False,
    )

    test_eval = evaluate_policy(
        policy_model,
        tokenizer,
        rl_test_items,
        is_qwen3=args.is_qwen3,
        max_new_tokens=128,
        batch_size=eval_bs,
        do_sample=False,
        n_samples=1,
        seed=900 + args.seed,
    )

    # Atomic write of predictions JSONL then run JSON
    tmp_preds = preds_jsonl.with_suffix(".jsonl.tmp")
    with tmp_preds.open("w", encoding="utf-8") as f:
        for r in test_eval["_records"]:
            f.write(
                json.dumps(
                    {
                        "prompt_id": r["prompt_id"],
                        "schema_name": r["schema_name"],
                        "len_tokens": r["len_tokens"],
                        "truncated": r["truncated"],
                        "r": r["ver"]["r"],
                        "parse_fail": r["ver"]["parse_fail"],
                        "commission": r["ver"]["commission"],
                        "omission": r["ver"]["omission"],
                        "pure_omission": r["ver"]["pure_omission"],
                        "missing_key_omission": r["ver"]["missing_key_omission"],
                        "req_fact_recall": r["ver"]["req_fact_recall"],
                        "text": r["text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    tmp_preds.replace(preds_jsonl)

    if args.save_lora:
        tmp_lora = lora_path.with_suffix(".pt.tmp")
        torch.save(get_lora_state(lora_mods), tmp_lora)
        tmp_lora.replace(lora_path)

    clean_eval = {k: v for k, v in test_eval.items() if not k.startswith("_")}
    rec: dict[str, Any] = {
        "study": "stage1_ext_prospective_24seed_3arm",
        "arm": args.arm,
        "seed": args.seed,
        "perm_index": args.perm_index,
        "arm_pos": args.arm_pos,
        "shard_name": args.shard_name,
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_id": args.model_id,
        "n_entries": args.n_entries,
        "test_seed": args.test_seed,
        "probe_sha256": sha256_file(probe_path),
        "tagger_head_sha256": tagger_head_sha,
        "train": train_stats,
        "test_eval": clean_eval,
        "run_total_sec": round(time.perf_counter() - t_run, 2),
    }
    tmp_json = run_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_json.replace(run_json)

    # Operational log ONLY (no accuracy/contrast peeking during data collection!)
    print(
        f"[SingleExt] DONE shard={args.shard_name} seed={args.seed} pos={args.arm_pos} arm={args.arm} "
        f"steps={train_stats['rollout_steps']} opt_steps={train_stats['actual_opt_steps']} "
        f"wall={train_stats['active_wall_sec']}s total={rec['run_total_sec']}s "
        f"hooks={train_stats['emb_hooks_before_init_end']} ac={train_stats['is_activation_checkpointing']} "
        f"vram={train_stats['peak_vram_gb']}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
