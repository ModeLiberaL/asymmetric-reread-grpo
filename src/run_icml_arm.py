#!/usr/bin/env python3
"""Universal isolated single-run worker & tagger-prep script for the ICML experimental suite.

Supports:
  - Benchmarks: `toollog` (controlled 4-way disjoint multi-domain tool-log suite) and
                `real_fc` (real-world function-name-disjoint Hermes/Glaive multi-argument tool calling).
  - Models: any ungated HF causal LM (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`,
            `unsloth/Llama-3.2-3B-Instruct`, `Qwen/Qwen3-1.7B`, etc.).
  - All 6 arms: `uniform`, `asymmetric_reread`, `circular_shift_reread`, `value_span_only`,
                `symmetric_reread`, `string_mismatch`.
  - Clean KL regularization (`--kl-beta`), syntax-validity gating (`--gate-parse-fail`),
    fresh subprocess isolation, single-init activation checkpointing (only when VRAM requires it),
    shared frozen probe KL tracking, and optional LoRA saving for downstream RAGTruth transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import (
    generate_split_items,
    make_synthetic_tagger_examples,
    parse_and_verify,
    verify_disjointness,
)
from c01_core import (
    FrozenRereadTagger,
    _resolve_eos_and_pad,
    attach_lora,
    build_frozen_probe_batch,
    circular_shift_delta_auroc,
    evaluate_policy,
    get_lora_state,
    prompt_clustered_bootstrap_ci,
    select_base_dtype,
    train_drgrpo_arm,
    verify_onpolicy_logprobs_match,
)
from c01_real_fc import load_real_fc_splits, make_fc_tagger_corruptions, parse_and_verify_fc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_benchmark(benchmark: str, n_entries: int, test_seed: int, fc_cache: str, allow_legacy_cache: bool = False):
    if benchmark == "toollog":
        verify_disjointness()
        return {
            "tagger_fit": generate_split_items("tagger_fit", n=400, seed=101, n_entries=n_entries),
            "rl_train": generate_split_items("rl_train", n=600, seed=201, n_entries=n_entries),
            "rl_dev": generate_split_items("rl_dev", n=200, seed=302, n_entries=n_entries),
            "rl_test": generate_split_items("rl_test", n=400, seed=test_seed, n_entries=n_entries),
            "verify_fn": parse_and_verify,
            "max_new_tokens": 128,
        }
    elif benchmark == "real_fc":
        splits = load_real_fc_splits(seed=2026, cache_path=fc_cache, allow_legacy_cache=allow_legacy_cache)
        return {
            "tagger_fit": splits["tagger_fit"][:400],
            "rl_train": splits["rl_train"][:800],
            "rl_dev": splits["rl_dev"][:200],
            "rl_test": splits["rl_test"][:400],
            "verify_fn": parse_and_verify_fc,
            "max_new_tokens": 160,
        }
    raise ValueError(f"Unknown benchmark: {benchmark}")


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


def cmd_prep(args: argparse.Namespace) -> None:
    """Fit & freeze reread tagger strictly on `tagger_fit`, run Gate 0 calibration on `rl_dev`,
    and save frozen shared probe batch on `rl_train`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    bm = load_benchmark(args.benchmark, args.n_entries, args.test_seed, args.fc_cache, allow_legacy_cache=args.allow_legacy_cache)
    verify_fn = bm["verify_fn"]
    max_new = bm["max_new_tokens"]

    tok = AutoTokenizer.from_pretrained(args.model_id)
    _, pad_id = _resolve_eos_and_pad(tok, None)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    tagger_dir = Path(args.tagger_ckpt)
    probe_path = Path(args.probe_file)
    report_path = Path(args.out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Base policy Gate 0 eval on rl_dev + build frozen probe on rl_train + sample on-policy tagger_fit rollouts
    base_model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
    base_model.eval()
    eval_bs = 32 if (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory > 20e9) else 16
    if any(x in args.model_id for x in ("3B", "4B", "7B", "8B")):
        eval_bs = min(eval_bs, 8 if ("7B" in args.model_id or "8B" in args.model_id) else 16)

    lp_check = verify_onpolicy_logprobs_match(
        base_model, tok, bm["rl_dev"][:4], is_qwen3=args.is_qwen3, temperature=0.85, max_new_tokens=64
    )
    dev_greedy = evaluate_policy(
        base_model, tok, bm["rl_dev"], is_qwen3=args.is_qwen3, max_new_tokens=max_new,
        batch_size=eval_bs, do_sample=False, n_samples=1, seed=1001, verify_fn=verify_fn,
    )
    test_greedy = evaluate_policy(
        base_model, tok, bm["rl_test"], is_qwen3=args.is_qwen3, max_new_tokens=max_new,
        batch_size=eval_bs, do_sample=False, n_samples=1, seed=1002, verify_fn=verify_fn,
    )
    dev_stoch = evaluate_policy(
        base_model, tok, bm["rl_dev"], is_qwen3=args.is_qwen3, max_new_tokens=max_new,
        batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=4, seed=2002, verify_fn=verify_fn,
    )
    # Build frozen shared probe on rl_train
    probe_batch = build_frozen_probe_batch(
        base_model, tok, bm["rl_train"], is_qwen3=args.is_qwen3, n_prompts=16, G=4,
        max_new_tokens=max_new, temperature=0.85, probe_seed=7777, batch_size=eval_bs, verify_fn=verify_fn,
    )
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    probe_path.write_text(json.dumps(probe_batch, ensure_ascii=False), encoding="utf-8")

    # Collect on-policy rollouts strictly on `tagger_fit` (both benchmarks) so tagger sees real policy errors!
    onpol_fit_examples: list[dict[str, Any]] = []
    fit_eval = evaluate_policy(
        base_model, tok, bm["tagger_fit"][:220], is_qwen3=args.is_qwen3, max_new_tokens=max_new,
        batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=2, seed=3003, verify_fn=verify_fn,
    )
    for rec in fit_eval["_records"]:
        if not rec["ver"]["parse_fail"]:
            onpol_fit_examples.append({
                "user_prompt": rec["item"]["user_prompt"],
                "comp_ids": rec["comp_ids"],
                "full_labels": rec["full_labels"],
                "item": rec["item"],
            })

    del base_model
    torch.cuda.empty_cache()

    # 2. Fit and freeze reread tagger strictly on `tagger_fit` (skip if already saved)
    fit_metrics: dict[str, Any] = {}
    if (tagger_dir / "head.pt").exists() and (tagger_dir / "backbone").exists() and not args.force_refit:
        tagger = load_frozen_tagger(tagger_dir, tok, device, base_dtype)
        fit_metrics = {"reused_existing": True}
    else:
        if args.benchmark == "toollog":
            synth_ex = make_synthetic_tagger_examples(bm["tagger_fit"], seed=77)
        else:
            synth_ex = make_fc_tagger_corruptions(bm["tagger_fit"], seed=77)
        all_ex = synth_ex + onpol_fit_examples
        random.Random(77).shuffle(all_ex)
        n_val = max(60, int(0.15 * len(all_ex)))
        val_ex, tr_ex = all_ex[:n_val], all_ex[n_val:]
        tagger_model_id = args.tagger_model if getattr(args, "tagger_model", "") else args.model_id
        tag_backbone = AutoModelForCausalLM.from_pretrained(tagger_model_id, dtype=base_dtype).to(device)
        tagger = FrozenRereadTagger(tag_backbone, tok, device)
        fit_metrics = tagger.fit_and_freeze(
            tr_ex, val_ex, is_qwen3=args.is_qwen3, steps=args.tagger_steps,
            batch_size=8, lr=3e-4, pos_weight=3.0, seed=77, verify_fn=verify_fn,
        )
        fit_metrics["tagger_model_id"] = tagger_model_id
        tagger.save_checkpoint(tagger_dir)

    # 3. Evaluate on-policy mixed-failed AUROC & Delta-AUROC on rl_dev
    mf_recs = dev_stoch.get("_mixed_failed_records", [])
    qual_recs = [r for r in mf_recs if r["ver"].get("qualifying_commission", False)]
    qual_kv = [r for r in mf_recs if r["ver"].get("qualifying_known_val", False)]
    p_by_prompt_raw: dict[str, list[float]] = {}
    p_by_prompt_delta: dict[str, list[float]] = {}
    kv_aurocs: list[float] = []
    if qual_recs:
        ps = tagger.score_batch([r["prompt_ids"] for r in qual_recs], [r["comp_ids"] for r in qual_recs], micro_batch=4)
        for rec, p_t in zip(qual_recs, ps):
            res = circular_shift_delta_auroc(p_t.cpu().numpy(), rec["full_labels"])
            if res is not None:
                p_by_prompt_raw.setdefault(rec["prompt_id"], []).append(res[0])
                p_by_prompt_delta.setdefault(rec["prompt_id"], []).append(res[1])
            if rec["ver"].get("qualifying_known_val", False):
                res_kv = circular_shift_delta_auroc(p_t.cpu().numpy(), rec["known_val_labels"], eval_mask=rec["known_val_mask"])
                if res_kv is not None:
                    kv_aurocs.append(res_kv[0])

    # Pure-omission flatness check
    pom_recs = [r for r in mf_recs if r["ver"].get("pure_omission", False)]
    pom_w_dev = []
    if pom_recs:
        ps_pom = tagger.score_batch([r["prompt_ids"] for r in pom_recs], [r["comp_ids"] for r in pom_recs], micro_batch=4)
        for p_t in ps_pom:
            pom_w_dev.append(float((p_t - p_t.mean()).abs().mean().item()))

    report = {
        "benchmark": args.benchmark,
        "model_id": args.model_id,
        "n_entries": args.n_entries,
        "split_sizes": {k: len(bm[k]) for k in ("tagger_fit", "rl_train", "rl_dev", "rl_test")},
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(base_dtype),
        "logprob_check": lp_check,
        "dev_greedy": {k: v for k, v in dev_greedy.items() if not k.startswith("_")},
        "test_greedy": {k: v for k, v in test_greedy.items() if not k.startswith("_")},
        "dev_stoch_group_stats": dev_stoch.get("group_stats", {}),
        "tagger_fit": fit_metrics,
        "onpolicy_full_auroc": prompt_clustered_bootstrap_ci(p_by_prompt_raw),
        "onpolicy_delta_auroc": prompt_clustered_bootstrap_ci(p_by_prompt_delta),
        "onpolicy_known_val_auroc_mean": round(float(np.mean(kv_aurocs)), 5) if kv_aurocs else None,
        "onpolicy_known_val_n": len(kv_aurocs),
        "pure_omit_mean_abs_w_minus_1": round(float(np.mean(pom_w_dev)), 5) if pom_w_dev else None,
        "pure_omit_n": len(pom_w_dev),
        "tagger_head_sha256": sha256_file(tagger_dir / "head.pt"),
        "probe_sha256": sha256_file(probe_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PREP_COMPLETE:\n" + json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    """Execute ONE isolated (arm, seed) training + final greedy evaluation run."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0

    bm = load_benchmark(args.benchmark, args.n_entries, args.test_seed, args.fc_cache, allow_legacy_cache=args.allow_legacy_cache)
    verify_fn = bm["verify_fn"]
    max_new = bm["max_new_tokens"]

    tok = AutoTokenizer.from_pretrained(args.model_id)
    _, pad_id = _resolve_eos_and_pad(tok, None)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_json = out_dir / f"run_{args.arm}_seed{args.seed}.json"
    preds_jsonl = out_dir / f"preds_{args.arm}_seed{args.seed}.jsonl"
    lora_path = out_dir / f"lora_{args.arm}_seed{args.seed}.pt"

    probe_path = Path(args.probe_file)
    shared_probe_batch = json.loads(probe_path.read_text(encoding="utf-8"))

    tagger = None
    tagger_head_sha = None
    if args.arm in {"asymmetric_reread", "circular_shift_reread", "symmetric_reread", "reread_shaping", "reread_shaping_bounded"}:
        ckpt_dir = Path(args.tagger_ckpt)
        tagger = load_frozen_tagger(ckpt_dir, tok, device, base_dtype)
        tagger_head_sha = sha256_file(ckpt_dir / "head.pt")

    policy_model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
    lora_mods = attach_lora(policy_model, r=16, alpha=32.0)

    is_7b_plus = any(x in args.model_id for x in ("7B", "8B"))
    is_big_model = any(x in args.model_id for x in ("3B", "4B", "7B", "8B"))
    is_l4_plus = (vram_gb >= 20.0)
    eval_bs = 8 if is_7b_plus else (32 if (is_l4_plus and not is_big_model and args.benchmark != "real_fc") else 16)
    mb_lp = args.micro_batch_lp if args.micro_batch_lp > 0 else (1 if is_7b_plus else (2 if (is_big_model or args.benchmark == "real_fc" or not is_l4_plus) else 4))
    mb_tag = args.micro_batch_tag if args.micro_batch_tag > 0 else (4 if (is_big_model or args.benchmark == "real_fc" or not is_l4_plus) else 8)

    t_run = time.perf_counter()
    train_stats = train_drgrpo_arm(
        arm_name=args.arm,
        model=policy_model,
        tokenizer=tok,
        lora_mods=lora_mods,
        train_items=bm["rl_train"],
        seed=args.seed,
        is_qwen3=args.is_qwen3,
        tagger=tagger,
        wall_budget_sec=args.wall_budget_sec,
        prompts_per_step=args.prompts_per_step,
        G=args.G,
        max_new_tokens=max_new,
        temperature=0.85,
        ppo_epochs=2,
        clip_eps=0.2,
        lr=args.lr,
        grad_clip=1.0,
        micro_batch_lp=mb_lp,
        micro_batch_tag=mb_tag,
        shared_probe_batch=shared_probe_batch,
        kl_beta=args.kl_beta,
        gate_parse_fail=(not args.no_gate_parse_fail),
        verify_fn=verify_fn,
        max_steps=(args.max_steps if args.max_steps > 0 else None),
    )

    test_eval = evaluate_policy(
        policy_model, tok, bm["rl_test"], is_qwen3=args.is_qwen3,
        max_new_tokens=max_new, batch_size=eval_bs, do_sample=False, n_samples=1,
        seed=900 + args.seed, verify_fn=verify_fn,
    )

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
        "study": args.study_name,
        "benchmark": args.benchmark,
        "arm": args.arm,
        "seed": args.seed,
        "arm_pos": args.arm_pos,
        "shard_name": args.shard_name,
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "dtype": str(base_dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_id": args.model_id,
        "n_entries": args.n_entries,
        "test_seed": args.test_seed,
        "kl_beta": args.kl_beta,
        "gate_parse_fail": (not args.no_gate_parse_fail),
        "probe_sha256": sha256_file(probe_path),
        "tagger_head_sha256": tagger_head_sha,
        "train": train_stats,
        "test_eval": clean_eval,
        "run_total_sec": round(time.perf_counter() - t_run, 2),
    }
    tmp_json = run_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_json.replace(run_json)

    print(
        f"[ICMLRun] DONE study={args.study_name} seed={args.seed} pos={args.arm_pos} arm={args.arm} "
        f"acc={clean_eval['all_fact_acc']*100:.2f}% comm={clean_eval['commission_rate']*100:.2f}% "
        f"pom={clean_eval['pure_omission_rate']*100:.2f}% pf={clean_eval['parse_fail_rate']*100:.2f}% "
        f"steps={train_stats['rollout_steps']} opt={train_stats['actual_opt_steps']} "
        f"wall={train_stats['active_wall_sec']}s tag={train_stats['tagger_overhead_pct']}% "
        f"kl_fin={train_stats['shared_probe_kl'].get('final',{}).get('kl_k3',0):.4f} "
        f"hooks={train_stats['emb_hooks_before_init_end']} ac={train_stats['is_activation_checkpointing']} "
        f"vram={train_stats['peak_vram_gb']}GB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep")
    p_prep.add_argument("--benchmark", choices=["toollog", "real_fc"], required=True)
    p_prep.add_argument("--model-id", required=True)
    p_prep.add_argument("--is-qwen3", action="store_true")
    p_prep.add_argument("--n-entries", type=int, default=4)
    p_prep.add_argument("--test-seed", type=int, default=503)
    p_prep.add_argument("--fc-cache", default="/content/c01_work/real_fc_splits.json")
    p_prep.add_argument("--allow-legacy-cache", action="store_true")
    p_prep.add_argument("--tagger-ckpt", required=True)
    p_prep.add_argument("--probe-file", required=True)
    p_prep.add_argument("--out-report", required=True)
    p_prep.add_argument("--tagger-steps", type=int, default=200)
    p_prep.add_argument("--tagger-model", default="")
    p_prep.add_argument("--force-refit", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("--study-name", required=True)
    p_run.add_argument("--benchmark", choices=["toollog", "real_fc"], required=True)
    p_run.add_argument("--model-id", required=True)
    p_run.add_argument("--is-qwen3", action="store_true")
    p_run.add_argument("--n-entries", type=int, default=4)
    p_run.add_argument("--test-seed", type=int, default=503)
    p_run.add_argument("--fc-cache", default="/content/c01_work/real_fc_splits.json")
    p_run.add_argument("--allow-legacy-cache", action="store_true")
    p_run.add_argument("--tagger-ckpt", required=True)
    p_run.add_argument("--probe-file", required=True)
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--arm", required=True, choices=[
        "uniform", "asymmetric_reread", "circular_shift_reread",
        "value_span_only", "symmetric_reread", "string_mismatch",
        "surprisal_reweight", "reread_shaping", "reread_shaping_bounded",
    ])
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--arm-pos", type=int, default=0)
    p_run.add_argument("--shard-name", default="l4")
    p_run.add_argument("--wall-budget-sec", type=float, default=300.0)
    p_run.add_argument("--prompts-per-step", type=int, default=8)
    p_run.add_argument("--G", type=int, default=4)
    p_run.add_argument("--lr", type=float, default=5e-5)
    p_run.add_argument("--kl-beta", type=float, default=0.02)
    p_run.add_argument("--no-gate-parse-fail", action="store_true")
    p_run.add_argument("--max-steps", type=int, default=0)
    p_run.add_argument("--micro-batch-lp", type=int, default=0)
    p_run.add_argument("--micro-batch-tag", type=int, default=0)
    p_run.add_argument("--save-lora", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prep":
        cmd_prep(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
