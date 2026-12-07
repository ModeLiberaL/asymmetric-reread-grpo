#!/usr/bin/env python3
"""Balanced isolated-subprocess shard runner for the ICML experimental suite.

Supports arbitrary arm lists (4-arm or 6-arm) with cyclic position balancing across seeds,
fresh Python/CUDA process per run, resumability, and zero cross-run state carryover.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-name", required=True)
    ap.add_argument("--benchmark", choices=["toollog", "real_fc"], required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--is-qwen3", action="store_true")
    ap.add_argument("--n-entries", type=int, default=4)
    ap.add_argument("--test-seed", type=int, default=503)
    ap.add_argument("--fc-cache", default="/content/c01_work/real_fc_splits.json")
    ap.add_argument("--tagger-ckpt", required=True)
    ap.add_argument("--probe-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-name", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--wall-budget-sec", type=float, default=300.0)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--no-gate-parse-fail", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-lora-seeds", nargs="*", type=int, default=[])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).resolve().parent / "run_icml_arm.py"
    save_lora_set = set(args.save_lora_seeds)

    k = len(args.arms)
    total = len(args.seeds) * k
    idx = 0
    t_all = time.perf_counter()
    print(
        f"[ICMLShard:{args.shard_name}] study={args.study_name} benchmark={args.benchmark} "
        f"model={args.model_id} arms={args.arms} seeds={args.seeds} "
        f"budget={args.wall_budget_sec}s B={args.prompts_per_step} G={args.G} lr={args.lr} kl_beta={args.kl_beta}",
        flush=True,
    )

    for seed in args.seeds:
        # Cyclic rotation balances every arm equally across execution positions 0..k-1
        rot = seed % k
        arm_order = args.arms[rot:] + args.arms[:rot]
        for pos, arm in enumerate(arm_order):
            idx += 1
            run_json = out_dir / f"run_{arm}_seed{seed}.json"
            preds_jsonl = out_dir / f"preds_{arm}_seed{seed}.jsonl"
            want_lora = seed in save_lora_set
            lora_pt = out_dir / f"lora_{arm}_seed{seed}.pt"
            if run_json.exists() and preds_jsonl.exists() and ((not want_lora) or lora_pt.exists()):
                print(f"[ICMLShard:{args.shard_name}] [{idx}/{total}] SKIP seed={seed} arm={arm}", flush=True)
                continue

            cmd = [
                sys.executable, "-u", str(worker), "run",
                "--study-name", args.study_name,
                "--benchmark", args.benchmark,
                "--model-id", args.model_id,
                "--n-entries", str(args.n_entries),
                "--test-seed", str(args.test_seed),
                "--fc-cache", args.fc_cache,
                "--tagger-ckpt", args.tagger_ckpt,
                "--probe-file", args.probe_file,
                "--out-dir", str(out_dir),
                "--arm", arm,
                "--seed", str(seed),
                "--arm-pos", str(pos),
                "--shard-name", args.shard_name,
                "--wall-budget-sec", str(args.wall_budget_sec),
                "--prompts-per-step", str(args.prompts_per_step),
                "--G", str(args.G),
                "--lr", str(args.lr),
                "--kl-beta", str(args.kl_beta),
                "--max-steps", str(args.max_steps),
            ]
            if args.is_qwen3:
                cmd.append("--is-qwen3")
            if args.no_gate_parse_fail:
                cmd.append("--no-gate-parse-fail")
            if want_lora:
                cmd.append("--save-lora")

            print(f"[ICMLShard:{args.shard_name}] [{idx}/{total}] LAUNCH seed={seed} pos={pos} arm={arm}", flush=True)
            t0 = time.perf_counter()
            res = subprocess.run(cmd, check=False)
            dt = time.perf_counter() - t0
            if res.returncode != 0:
                print(f"[ICMLShard:{args.shard_name}] ERROR seed={seed} arm={arm} rc={res.returncode} ({dt:.1f}s)", flush=True)
                sys.exit(res.returncode)

    print(
        f"[ICMLShard:{args.shard_name}] COMPLETE {total}/{total} runs in {(time.perf_counter()-t_all)/60.0:.2f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
