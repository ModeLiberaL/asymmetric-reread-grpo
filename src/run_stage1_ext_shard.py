#!/usr/bin/env python3
"""Shard orchestrator for prospective Stage 1-Ext (24 seeds: 6..29 x 3 arms = 72 runs).

Spawns a fresh isolated `run_single_ext.py` subprocess for every (arm, seed) in exact balanced
permutation order (`BALANCED_PERMS[seed % 6]`, each of the 6 permutations appears exactly 4 times
across seeds 6..29). Fully resumable, zero cross-seed peeking during execution.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

BALANCED_PERMS: list[tuple[str, str, str]] = [
    ("uniform", "asymmetric_reread", "circular_shift_reread"),
    ("uniform", "circular_shift_reread", "asymmetric_reread"),
    ("asymmetric_reread", "uniform", "circular_shift_reread"),
    ("asymmetric_reread", "circular_shift_reread", "uniform"),
    ("circular_shift_reread", "uniform", "asymmetric_reread"),
    ("circular_shift_reread", "asymmetric_reread", "uniform"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tagger-ckpt", required=True)
    ap.add_argument("--probe-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-name", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--test-seed", type=int, default=502)
    ap.add_argument("--wall-budget-sec", type=float, default=420.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-lora-max-seed", type=int, default=11)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).resolve().parent / "run_single_ext.py"

    total_runs = len(args.seeds) * 3
    done_runs = 0
    t_shard0 = time.perf_counter()

    print(
        f"[Shard:{args.shard_name}] Starting {total_runs} runs across seeds={args.seeds} "
        f"(test_seed={args.test_seed}, budget={args.wall_budget_sec}s, lr={args.lr})",
        flush=True,
    )

    for seed in args.seeds:
        perm_idx = seed % 6
        arm_order = BALANCED_PERMS[perm_idx]
        for pos, arm in enumerate(arm_order):
            done_runs += 1
            run_json = out_dir / f"run_{arm}_seed{seed}.json"
            preds_jsonl = out_dir / f"preds_{arm}_seed{seed}.jsonl"
            save_lora = seed <= args.save_lora_max_seed
            lora_path = out_dir / f"lora_{arm}_seed{seed}.pt"
            if run_json.exists() and preds_jsonl.exists() and ((not save_lora) or lora_path.exists()):
                print(
                    f"[Shard:{args.shard_name}] [{done_runs}/{total_runs}] SKIP existing seed={seed} arm={arm}",
                    flush=True,
                )
                continue

            cmd = [
                sys.executable,
                "-u",
                str(worker),
                "--model-id", args.model_id,
                "--tagger-ckpt", args.tagger_ckpt,
                "--probe-file", args.probe_file,
                "--out-dir", str(out_dir),
                "--arm", arm,
                "--seed", str(seed),
                "--perm-index", str(perm_idx),
                "--arm-pos", str(pos),
                "--shard-name", args.shard_name,
                "--test-seed", str(args.test_seed),
                "--wall-budget-sec", str(args.wall_budget_sec),
                "--lr", str(args.lr),
            ]
            if save_lora:
                cmd.append("--save-lora")

            print(
                f"[Shard:{args.shard_name}] [{done_runs}/{total_runs}] LAUNCH seed={seed} perm={perm_idx} pos={pos} arm={arm}",
                flush=True,
            )
            t0 = time.perf_counter()
            res = subprocess.run(cmd, check=False)
            dt = time.perf_counter() - t0
            if res.returncode != 0:
                print(
                    f"[Shard:{args.shard_name}] ERROR seed={seed} arm={arm} rc={res.returncode} after {dt:.1f}s",
                    flush=True,
                )
                sys.exit(res.returncode)

    print(
        f"[Shard:{args.shard_name}] ALL {total_runs}/{total_runs} RUNS COMPLETE in {(time.perf_counter()-t_shard0)/60.0:.2f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
