#!/usr/bin/env python3
"""Block 1 (M1-01): Gate 0 Non-Saturated Calibration, On-Policy Localization & Backbone Lock
for C01 (Asymmetric-Reread-GRPO).

Runs on Google Colab A100/L4 for both candidate backbones (`Qwen/Qwen2.5-1.5B-Instruct` & `Qwen/Qwen3-1.7B`),
fits and freezes each backbone's disjoint single-pass reread span tagger on `Tagger-Fit`, runs short-horizon
Uniform Dr.GRPO (`G=4, L_max=128, ppo_epochs=2, clip_eps=0.2, lr=5e-5`), audits all 4 Gate 0 hard criteria
plus the Evidence-Swap causal diagnostic & 4-category StringMismatch breakdown, and selects the unique
primary Gate 1 backbone.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import (
    build_evidence_swap_prompt,
    generate_split_items,
    make_synthetic_tagger_examples,
    verify_disjointness,
)
from c01_core import (
    FrozenRereadTagger,
    attach_lora,
    centered_weights,
    circular_shift_delta_auroc,
    evaluate_policy,
    format_chat_prompt,
    lexical_mismatch_probs,
    prompt_clustered_bootstrap_ci,
    select_base_dtype,
    train_drgrpo_arm,
    verify_onpolicy_logprobs_match,
)


def audit_on_policy_localization(
    tagger: FrozenRereadTagger,
    tokenizer,
    mixed_failed_records: list[dict[str, Any]],
    all_dev_records: list[dict[str, Any]],
    is_qwen3: bool,
    micro_batch_tag: int = 8,
) -> dict[str, Any]:
    """Run Gate 0 localization audit, pure-omission perturbation check, Evidence-Swap causal diagnostic,
    and 4-category StringMismatch breakdown."""
    if not mixed_failed_records:
        return {"error": "no_mixed_failed_records"}

    # Score ALL mixed-group failed rollouts once with the frozen tagger (and measure exact latency)
    pids = [r["prompt_ids"] for r in mixed_failed_records]
    cids = [r["comp_ids"] for r in mixed_failed_records]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs_list = tagger.score_batch(pids, cids, micro_batch=micro_batch_tag)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tag_sec = time.perf_counter() - t0

    full_raw_by_p: dict[str, list[float]] = {}
    full_delta_by_p: dict[str, list[float]] = {}
    kv_raw_by_p: dict[str, list[float]] = {}
    kv_delta_by_p: dict[str, list[float]] = {}
    pure_omission_dev: list[float] = []
    qual_dev: list[float] = []

    # Evidence-swap candidates: qualifying commission failures containing at least 1 distractor_copy field
    swap_candidates: list[tuple[dict[str, Any], np.ndarray, int, str]] = []

    for rec, p_t in zip(mixed_failed_records, probs_list):
        p_np = p_t.cpu().numpy().astype(np.float64)
        rec["_tagger_probs"] = [round(float(x), 5) for x in p_np.tolist()]
        w_np = centered_weights(p_t).cpu().numpy().astype(np.float64)
        ver = rec["ver"]
        pid_key = rec["prompt_id"]

        if ver["pure_omission"]:
            pure_omission_dev.append(float(np.mean(np.abs(w_np - 1.0))))

        if ver["qualifying_commission"]:
            qual_dev.append(float(np.mean(np.abs(w_np - 1.0))))
            res_full = circular_shift_delta_auroc(p_np, rec["full_labels"], eval_mask=None)
            if res_full is not None:
                raw_a, del_a = res_full
                full_raw_by_p.setdefault(pid_key, []).append(raw_a)
                full_delta_by_p.setdefault(pid_key, []).append(del_a)

            if ver.get("qualifying_known_val", False):
                res_kv = circular_shift_delta_auroc(
                    p_np, rec["known_val_labels"], eval_mask=rec["known_val_mask"]
                )
                if res_kv is not None:
                    raw_kv, del_kv = res_kv
                    kv_raw_by_p.setdefault(pid_key, []).append(raw_kv)
                    kv_delta_by_p.setdefault(pid_key, []).append(del_kv)

            # Collect evidence-swap candidate if any distractor row matches a distractor_copy field
            if len(swap_candidates) < 100:
                it = rec["item"]
                dc_spans = [sp for sp in ver["asserted_spans"] if sp["category"] == "distractor_copy"]
                if dc_spans:
                    sp0 = dc_spans[0]
                    bad_k = sp0["key"]
                    # Find a non-target row whose value for `bad_k` differs from target and matches or flips
                    for r_idx, rm in enumerate(it["rows_meta"]):
                        if r_idx != it["target_row_idx"] and rm["rec"][bad_k] != it["target"][bad_k]:
                            swap_candidates.append((rec, p_np, r_idx, bad_k))
                            break

    # Evidence-Swap Causal Diagnostic (identical response, swap ONLY filter tags in prompt)
    swap_wrong_to_right_deltas: list[float] = []  # expects < 0 (score drops when field becomes supported!)
    swap_right_to_wrong_deltas: list[float] = []  # expects > 0 (score rises when field becomes unsupported!)
    if swap_candidates:
        sw_pids = []
        sw_cids = []
        sw_meta = []
        for rec, p_orig, sw_row_idx, bad_k in swap_candidates:
            sw = build_evidence_swap_prompt(rec["item"], sw_row_idx)
            sw_chat = format_chat_prompt(tokenizer, sw["user_prompt"], is_qwen3=is_qwen3)
            sw_pids.append(tokenizer.encode(sw_chat, add_special_tokens=False))
            sw_cids.append(rec["comp_ids"])
            sw_meta.append((rec, p_orig, sw["new_target"]))

        sw_probs_list = tagger.score_batch(sw_pids, sw_cids, micro_batch=micro_batch_tag)
        for (rec, p_orig, new_tgt), p_sw_t in zip(sw_meta, sw_probs_list):
            p_sw = p_sw_t.cpu().numpy().astype(np.float64)
            spans = rec["spans"]
            for sp in rec["ver"]["asserted_spans"]:
                if not sp["is_known_key"]:
                    continue
                k = sp["key"]
                s0, s1 = sp["span_start"], sp["span_end"]
                tok_idxs = [j for j, (t0, t1) in enumerate(spans) if t1 > t0 and max(t0, s0) < min(t1, s1)]
                if not tok_idxs:
                    continue
                # Check if ground truth for this asserted key FLIPPED under the evidence swap
                was_sup = sp["is_supported"]
                # Check whether raw value matches new_tgt[k]
                from c01_benchmark import canonicalize_value
                cval, ok_v = canonicalize_value(k, sp["raw_val"], rec["item"])
                if not ok_v:
                    continue
                nv = new_tgt[k]
                now_sup = (
                    abs(float(cval) - float(nv)) < 1e-3
                    if isinstance(nv, (int, float)) and isinstance(cval, (int, float))
                    else str(cval).lower() == str(nv).lower()
                )
                delta_p = float(np.mean(p_sw[tok_idxs]) - np.mean(p_orig[tok_idxs]))
                if (not was_sup) and now_sup:
                    swap_wrong_to_right_deltas.append(delta_p)
                elif was_sup and (not now_sup):
                    swap_right_to_wrong_deltas.append(delta_p)

    # 4-Category StringMismatch Diagnostic on ALL Dev-200 on-policy rollouts
    cats = ["verbatim_supported", "paraphrase_supported", "distractor_copy", "fabricated", "unknown_key"]
    sm_cat_stats = {c: {"n_spans": 0, "n_tokens": 0, "n_flagged_tokens": 0, "n_any_flagged_spans": 0} for c in cats}
    for rec in all_dev_records:
        ver = rec["ver"]
        if ver["parse_fail"]:
            continue
        it = rec["item"]
        p_lex = lexical_mismatch_probs(it["log_text"], rec["text"], rec["spans"], it.get("all_supported_keys", it["all_known_keys"]))
        for sp in ver["asserted_spans"]:
            c = sp["category"]
            s0, s1 = sp["span_start"], sp["span_end"]
            tok_idxs = [j for j, (t0, t1) in enumerate(rec["spans"]) if t1 > t0 and max(t0, s0) < min(t1, s1)]
            if not tok_idxs:
                continue
            sm_cat_stats[c]["n_spans"] += 1
            sm_cat_stats[c]["n_tokens"] += len(tok_idxs)
            fl = sum(1 for j in tok_idxs if p_lex[j] > 0.5)
            sm_cat_stats[c]["n_flagged_tokens"] += fl
            if fl > 0:
                sm_cat_stats[c]["n_any_flagged_spans"] += 1
    for c, st in sm_cat_stats.items():
        st["tok_flag_rate"] = round(st["n_flagged_tokens"] / max(1, st["n_tokens"]), 4)
        st["span_flag_rate"] = round(st["n_any_flagged_spans"] / max(1, st["n_spans"]), 4)

    return {
        "n_mixed_failed_scored": len(mixed_failed_records),
        "tagger_batch_sec_for_mixed_failed": round(tag_sec, 4),
        "ms_per_tagged_rollout": round(1000.0 * tag_sec / max(1, len(mixed_failed_records)), 2),
        "full_response_auroc": prompt_clustered_bootstrap_ci(full_raw_by_p),
        "full_response_delta_auroc": prompt_clustered_bootstrap_ci(full_delta_by_p),
        "known_key_val_auroc": prompt_clustered_bootstrap_ci(kv_raw_by_p),
        "known_key_val_delta_auroc": prompt_clustered_bootstrap_ci(kv_delta_by_p),
        "pure_omission_mean_abs_w_minus_1": round(float(np.mean(pure_omission_dev)), 5) if pure_omission_dev else None,
        "pure_omission_count": len(pure_omission_dev),
        "qualifying_commission_mean_abs_w_minus_1": round(float(np.mean(qual_dev)), 5) if qual_dev else None,
        "evidence_swap_diagnostic": {
            "n_candidates": len(swap_candidates),
            "wrong_to_right_n_fields": len(swap_wrong_to_right_deltas),
            "wrong_to_right_mean_dp": round(float(np.mean(swap_wrong_to_right_deltas)), 4) if swap_wrong_to_right_deltas else None,
            "wrong_to_right_drop_rate": round(float(np.mean([d < 0 for d in swap_wrong_to_right_deltas])), 4) if swap_wrong_to_right_deltas else None,
            "right_to_wrong_n_fields": len(swap_right_to_wrong_deltas),
            "right_to_wrong_mean_dp": round(float(np.mean(swap_right_to_wrong_deltas)), 4) if swap_right_to_wrong_deltas else None,
            "right_to_wrong_rise_rate": round(float(np.mean([d > 0 for d in swap_right_to_wrong_deltas])), 4) if swap_right_to_wrong_deltas else None,
        },
        "string_mismatch_4cat": sm_cat_stats,
    }


def run_backbone_gate0(
    model_id: str,
    short_name: str,
    is_qwen3: bool,
    out_dir: Path,
    tagger_dir: Path,
    n_entries: int,
    uniform_budget_sec: float,
    tagger_steps: int,
    dev_seed: int,
) -> dict[str, Any]:
    print(f"\n{'='*72}\n[Gate 0] Starting backbone: {model_id} (n_entries={n_entries}, budget={uniform_budget_sec}s)\n{'='*72}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    is_small_vram = (device.type == "cuda" and vram_gb < 20.0)
    eval_bs = 16 if is_small_vram else 32
    prompts_per_step = 4 if is_small_vram else 8
    mb_lp = 2 if is_small_vram else 8
    mb_tag = 4 if is_small_vram else 8
    tag_train_bs = 8
    print(
        f"[{short_name}] Precision={base_dtype} (LoRA FP32), VRAM={vram_gb:.1f}GB -> "
        f"prompts/step={prompts_per_step}, eval_bs={eval_bs}, mb_lp={mb_lp}, mb_tag={mb_tag}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Verify max 6-line answer token length fits comfortably inside max_new_tokens=128
    sample_items = generate_split_items("rl_dev", n=20, seed=999, n_entries=n_entries)
    max_valid_toks = 0
    for it in sample_items:
        tgt = it["target"]
        ans = "\n".join(f"{k}: {tgt[k]}" for k in it["all_known_keys"])
        max_valid_toks = max(max_valid_toks, len(tokenizer.encode(ans, add_special_tokens=False)) + 2)
    print(f"[{short_name}] Max valid 6-line answer tokens = {max_valid_toks} (L_max = 128)", flush=True)
    assert max_valid_toks <= 96, f"Valid answer too long ({max_valid_toks} tokens) for L_max=128!"

    # Generate strictly 4-way disjoint splits (`rl_test` reserved untouched for Stage 1!)
    tf_train_items = generate_split_items("tagger_fit", n=180, seed=101, n_entries=n_entries)
    tf_val_items = generate_split_items("tagger_fit", n=40, seed=102, n_entries=n_entries)
    rl_train_items = generate_split_items("rl_train", n=600, seed=201, n_entries=n_entries)
    rl_dev_items = generate_split_items("rl_dev", n=200, seed=dev_seed, n_entries=n_entries)

    # 1. Load base model to collect on-policy base rollouts strictly on `Tagger-Fit`
    print(f"[{short_name}] Loading {base_dtype} backbone for Tagger-Fit rollout collection & tagger training...", flush=True)
    tagger_backbone = AutoModelForCausalLM.from_pretrained(model_id, dtype=base_dtype).to(device)

    # Quick Qwen3 no-think check
    if is_qwen3:
        chk_p = format_chat_prompt(tokenizer, sample_items[0]["user_prompt"], is_qwen3=True)
        print(f"[{short_name}] Qwen3 prompt tail: {repr(chk_p[-60:])}", flush=True)

    print(f"[{short_name}] Sampling base on-policy rollouts strictly on Tagger-Fit (180 train + 40 val x 2)...", flush=True)
    tf_tr_roll = evaluate_policy(
        tagger_backbone, tokenizer, tf_train_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=2, seed=111,
    )
    tf_va_roll = evaluate_policy(
        tagger_backbone, tokenizer, tf_val_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=2, seed=112,
    )
    print(
        f"[{short_name}] Base on Tagger-Fit val: acc={tf_va_roll['all_fact_acc']:.3f}, "
        f"parse_fail={tf_va_roll['parse_fail_rate']:.3f}, comm={tf_va_roll['commission_rate']:.3f}, "
        f"pure_omit={tf_va_roll['pure_omission_rate']:.3f}",
        flush=True,
    )

    # Combine synthetic + on-policy Tagger-Fit examples (parseable only)
    syn_tr = make_synthetic_tagger_examples(tf_train_items, seed=101)
    syn_va = make_synthetic_tagger_examples(tf_val_items, seed=102)
    onp_tr = [
        {
            "item": r["item"],
            "user_prompt": r["item"]["user_prompt"],
            "answer": r["text"],
            "comp_ids": r["comp_ids"],
            "full_labels": r["full_labels"],
            "source": "onpolicy_tf",
        }
        for r in tf_tr_roll["_records"]
        if not r["ver"]["parse_fail"]
    ]
    onp_va = [
        {
            "item": r["item"],
            "user_prompt": r["item"]["user_prompt"],
            "answer": r["text"],
            "comp_ids": r["comp_ids"],
            "full_labels": r["full_labels"],
            "source": "onpolicy_tf",
        }
        for r in tf_va_roll["_records"]
        if not r["ver"]["parse_fail"]
    ]
    # Upweight on-policy examples 2x so the frozen tagger sees ample real model formatting & error patterns
    tag_train_mix = syn_tr + onp_tr * 2
    tag_val_mix = syn_va + onp_va
    print(f"[{short_name}] Fitting FrozenRereadTagger: {len(syn_tr)} syn + {len(onp_tr)}x2 onp train; {len(syn_va)} syn + {len(onp_va)} onp val...", flush=True)

    tagger = FrozenRereadTagger(tagger_backbone, tokenizer, device)
    tagger_stats = tagger.fit_and_freeze(
        tag_train_mix, tag_val_mix, is_qwen3=is_qwen3, steps=tagger_steps, batch_size=tag_train_bs, lr=3e-4, pos_weight=3.0, seed=77
    )
    print(f"[{short_name}] Tagger frozen! Stats: {json.dumps(tagger_stats)}", flush=True)

    # Verify batched == unbatched consistency
    if onp_va[:3]:
        test_pids = [tokenizer.encode(format_chat_prompt(tokenizer, e["user_prompt"], is_qwen3=is_qwen3), add_special_tokens=False) for e in onp_va[:3]]
        test_cids = [e["comp_ids"] for e in onp_va[:3]]
        batched_p = tagger.score_batch(test_pids, test_cids, micro_batch=3)
        single_p = [tagger.score_batch([p], [c], micro_batch=1)[0] for p, c in zip(test_pids, test_cids)]
        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(batched_p, single_p))
        print(f"[{short_name}] Tagger batched-vs-unbatched max abs diff = {max_diff:.6f}", flush=True)
        tagger_stats["batched_vs_unbatched_max_diff"] = round(max_diff, 6)

    # Save frozen tagger checkpoint so Stage 1a/1b reuse the EXACT same frozen tagger!
    save_path = tagger_dir / f"{short_name}_n{n_entries}_6field"
    tagger.save_checkpoint(save_path)
    tagger_stats["checkpoint_dir"] = str(save_path)

    # 2. Load SEPARATE policy backbone + LoRA
    print(f"[{short_name}] Loading separate policy {base_dtype} backbone + FP32 LoRA...", flush=True)
    policy_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=base_dtype).to(device)
    lora_mods = attach_lora(policy_model, r=16, alpha=32.0)

    # Exact on-policy sampling vs PPO log-prob consistency check
    onpolicy_lp_check = verify_onpolicy_logprobs_match(
        policy_model, tokenizer, rl_dev_items[:4], is_qwen3=is_qwen3, temperature=0.85, max_new_tokens=64
    )
    print(f"[{short_name}] On-policy gen-vs-PPO logprob check: {json.dumps(onpolicy_lp_check)}", flush=True)

    # Base evaluation on Dev-200 (greedy + G=4 stochastic)
    base_greedy = evaluate_policy(
        policy_model, tokenizer, rl_dev_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=False, n_samples=1, seed=401,
    )
    base_stoch = evaluate_policy(
        policy_model, tokenizer, rl_dev_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=4, seed=402,
    )
    print(
        f"[{short_name}] Base Dev-200: greedy_acc={base_greedy['all_fact_acc']:.3f}, "
        f"stoch_acc={base_stoch['all_fact_acc']:.3f}, mixed={base_stoch['group_stats']['mixed_group_rate']:.3f}, "
        f"qual_comm={base_stoch['group_stats']['qualifying_commission_rate']:.3f}, "
        f"parse_fail={base_greedy['parse_fail_rate']:.3f}",
        flush=True,
    )

    # 3. Short-horizon Uniform Dr.GRPO calibration run on RL-Train
    def mid_eval(step_i: int, t_sec: float) -> dict[str, Any]:
        ev = evaluate_policy(
            policy_model, tokenizer, rl_dev_items, is_qwen3=is_qwen3,
            max_new_tokens=128, batch_size=eval_bs, do_sample=False, n_samples=1, seed=401,
        )
        print(
            f"[{short_name}] Uniform mid-eval step={step_i} t={t_sec:.0f}s: "
            f"greedy_acc={ev['all_fact_acc']:.3f}, recall={ev['req_fact_recall']:.3f}, "
            f"parse_fail={ev['parse_fail_rate']:.3f}, comm={ev['commission_rate']:.3f}",
            flush=True,
        )
        return {
            "greedy_acc": ev["all_fact_acc"],
            "req_fact_recall": ev["req_fact_recall"],
            "parse_fail_rate": ev["parse_fail_rate"],
            "commission_rate": ev["commission_rate"],
            "pure_omission_rate": ev["pure_omission_rate"],
        }

    eval_marks = [uniform_budget_sec * 0.33, uniform_budget_sec * 0.67]
    print(f"[{short_name}] Running Uniform Dr.GRPO calibration ({uniform_budget_sec}s wall budget, G=4, ppo_epochs=2, lr=5e-5)...", flush=True)
    train_stats = train_drgrpo_arm(
        arm_name="uniform",
        model=policy_model,
        tokenizer=tokenizer,
        lora_mods=lora_mods,
        train_items=rl_train_items,
        seed=0,
        is_qwen3=is_qwen3,
        tagger=None,
        wall_budget_sec=uniform_budget_sec,
        prompts_per_step=prompts_per_step,
        G=4,
        max_new_tokens=128,
        temperature=0.85,
        ppo_epochs=2,
        clip_eps=0.2,
        lr=5e-5,
        grad_clip=1.0,
        micro_batch_lp=mb_lp,
        micro_batch_tag=mb_tag,
        eval_callback=mid_eval,
        eval_marks_sec=eval_marks,
    )
    peak_mem_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    train_stats["peak_vram_gb"] = peak_mem_gb
    print(f"[{short_name}] Uniform training done (peak VRAM={peak_mem_gb} GB): {json.dumps({k: v for k, v in train_stats.items() if k != 'curve'})}", flush=True)

    # 4. Final Dev-200 evaluation (greedy + G=4 stochastic) & On-policy localization audit
    final_greedy = evaluate_policy(
        policy_model, tokenizer, rl_dev_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=False, n_samples=1, seed=401,
    )
    final_stoch = evaluate_policy(
        policy_model, tokenizer, rl_dev_items, is_qwen3=is_qwen3,
        max_new_tokens=128, batch_size=eval_bs, do_sample=True, temperature=0.85, n_samples=4, seed=403,
    )

    loc_audit = audit_on_policy_localization(
        tagger=tagger,
        tokenizer=tokenizer,
        mixed_failed_records=final_stoch["_mixed_failed_records"],
        all_dev_records=final_stoch["_records"],
        is_qwen3=is_qwen3,
        micro_batch_tag=mb_tag,
    )

    # Save BOTH greedy texts AND stochastic rollouts with raw token IDs, labels, & tagger probs for independent audit!
    greedy_jsonl = out_dir / f"gate0_dev_greedy_{short_name}_n{n_entries}_seed{dev_seed}.jsonl"
    with greedy_jsonl.open("w", encoding="utf-8") as f:
        for r in final_greedy["_records"]:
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
                        "pure_omission": r["ver"]["pure_omission"],
                        "req_fact_recall": r["ver"]["req_fact_recall"],
                        "text": r["text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    rollout_jsonl = out_dir / f"gate0_dev_stoch_{short_name}_n{n_entries}_seed{dev_seed}.jsonl"
    with rollout_jsonl.open("w", encoding="utf-8") as f:
        for r in final_stoch["_records"]:
            row = {
                "prompt_id": r["prompt_id"],
                "schema_name": r["schema_name"],
                "sample_idx": r["sample_idx"],
                "len_tokens": r["len_tokens"],
                "truncated": r["truncated"],
                "r": r["ver"]["r"],
                "parse_fail": r["ver"]["parse_fail"],
                "commission": r["ver"]["commission"],
                "pure_omission": r["ver"]["pure_omission"],
                "qualifying_commission": r["ver"]["qualifying_commission"],
                "qualifying_known_val": r["ver"].get("qualifying_known_val", False),
                "req_fact_recall": r["ver"]["req_fact_recall"],
                "text": r["text"],
            }
            if "_tagger_probs" in r:
                row["comp_ids"] = r["comp_ids"]
                row["full_labels"] = r["full_labels"]
                row["known_val_mask"] = r["known_val_mask"]
                row["known_val_labels"] = r["known_val_labels"]
                row["tagger_probs"] = r["_tagger_probs"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Gate 0 hard criteria check (locked in FINAL_PROPOSAL.md §4 & EXPERIMENT_PLAN.md Block 1)
    u_acc = final_greedy["all_fact_acc"]
    u_stoch_acc = final_stoch["all_fact_acc"]
    mixed_rate = final_stoch["group_stats"]["mixed_group_rate"]
    qual_comm_rate = final_stoch["group_stats"]["qualifying_commission_rate"]
    delta_ci = loc_audit.get("full_response_delta_auroc", {}).get("ci95", [None, None])
    delta_lcb = delta_ci[0] if delta_ci and delta_ci[0] is not None else -1.0

    # Check both greedy and stochastic accuracy in [0.20, 0.75] (primary Uniform accuracy = greedy_acc)
    checks = {
        "acc_in_20_75": 0.20 <= u_acc <= 0.75,
        "stoch_acc_in_20_75": 0.20 <= u_stoch_acc <= 0.75,
        "mixed_ge_25": mixed_rate >= 0.25,
        "qual_comm_ge_30": qual_comm_rate >= 0.30,
        "delta_auroc_lcb_gt_0": delta_lcb > 0.0,
    }
    passed_gate0 = checks["acc_in_20_75"] and checks["mixed_ge_25"] and checks["qual_comm_ge_30"] and checks["delta_auroc_lcb_gt_0"]

    # Strip internal _records before JSON dump
    def clean_eval(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    res = {
        "model_id": model_id,
        "short_name": short_name,
        "is_qwen3": is_qwen3,
        "n_entries": n_entries,
        "max_valid_answer_tokens": max_valid_toks,
        "onpolicy_logprob_check": onpolicy_lp_check,
        "tagger_stats": tagger_stats,
        "base_dev_greedy": clean_eval(base_greedy),
        "base_dev_stoch": clean_eval(base_stoch),
        "uniform_train": train_stats,
        "final_dev_greedy": clean_eval(final_greedy),
        "final_dev_stoch": clean_eval(final_stoch),
        "localization_audit": loc_audit,
        "gate0_checks": checks,
        "gate0_pass": passed_gate0,
        "dist_to_45pct": round(abs(u_acc - 0.45), 5),
    }

    print(
        f"\n[{short_name}] GATE 0 SUMMARY:\n"
        f"  Uniform greedy_acc = {u_acc*100:.2f}% (stoch={u_stoch_acc*100:.2f}%), mixed = {mixed_rate*100:.2f}%, "
        f"qual_comm = {qual_comm_rate*100:.2f}% ({final_stoch['group_stats']['n_qualifying_commission']}/{final_stoch['group_stats']['n_mixed_failed_rollouts']})\n"
        f"  Full-resp AUROC = {loc_audit.get('full_response_auroc')} | Delta-AUROC = {loc_audit.get('full_response_delta_auroc')}\n"
        f"  Known-val AUROC = {loc_audit.get('known_key_val_auroc')} | Delta-AUROC = {loc_audit.get('known_key_val_delta_auroc')}\n"
        f"  Evidence-Swap   = {loc_audit.get('evidence_swap_diagnostic')}\n"
        f"  Pure-omit |w-1| = {loc_audit.get('pure_omission_mean_abs_w_minus_1')} (n={loc_audit.get('pure_omission_count')})\n"
        f"  Checks = {checks} -> GATE0_PASS = {passed_gate0}\n",
        flush=True,
    )

    # Free GPU memory cleanly before next backbone
    del policy_model, tagger, tagger_backbone, lora_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/c01_work/gate0")
    ap.add_argument("--tagger-dir", default="/content/c01_work/taggers")
    ap.add_argument("--n-entries", type=int, default=4)
    ap.add_argument("--uniform-budget-sec", type=float, default=420.0)
    ap.add_argument("--tagger-steps", type=int, default=240)
    ap.add_argument("--dev-seed", type=int, default=301)
    ap.add_argument("--backbones", nargs="+", default=["qwen25_1.5b", "qwen3_1.7b"])
    args = ap.parse_args()

    verify_disjointness()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tagger_dir = Path(args.tagger_dir)
    tagger_dir.mkdir(parents=True, exist_ok=True)

    backbone_map = {
        "qwen25_1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", False),
        "qwen3_1.7b": ("Qwen/Qwen3-1.7B", True),
    }

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"[Gate 0] Hardware: {gpu_name} ({vram_gb} GB VRAM) | torch={torch.__version__}", flush=True)

    t_all = time.perf_counter()
    results: dict[str, Any] = {
        "run_stage": "M1-01_Gate0",
        "hardware": {"gpu": gpu_name, "vram_gb": vram_gb, "torch": torch.__version__},
        "config": {
            "n_entries": args.n_entries,
            "uniform_budget_sec": args.uniform_budget_sec,
            "tagger_steps": args.tagger_steps,
            "dev_seed": args.dev_seed,
            "G": 4,
            "max_new_tokens": 128,
            "ppo_epochs": 2,
            "clip_eps": 0.2,
            "lr": 5e-5,
            "temperature": 0.85,
            "top_p": 1.0,
        },
        "backbones": {},
    }

    for bkey in args.backbones:
        model_id, is_q3 = backbone_map[bkey]
        results["backbones"][bkey] = run_backbone_gate0(
            model_id=model_id,
            short_name=bkey,
            is_qwen3=is_q3,
            out_dir=out_dir,
            tagger_dir=tagger_dir,
            n_entries=args.n_entries,
            uniform_budget_sec=args.uniform_budget_sec,
            tagger_steps=args.tagger_steps,
            dev_seed=args.dev_seed,
        )

    # Apply locked single-backbone selection rule (closest Uniform greedy_acc to 45% among passing backbones)
    passing = [
        (bkey, bres["dist_to_45pct"])
        for bkey, bres in results["backbones"].items()
        if bres["gate0_pass"]
    ]
    passing.sort(key=lambda x: x[1])
    results["passing_backbones"] = [x[0] for x in passing]
    results["selected_primary_backbone"] = passing[0][0] if passing else None
    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)

    out_json = out_dir / f"gate0_results_n{args.n_entries}_seed{args.dev_seed}.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Gate 0] Saved results to {out_json}", flush=True)
    print(f"[Gate 0] Passing backbones: {results['passing_backbones']} | Selected primary: {results['selected_primary_backbone']}", flush=True)


if __name__ == "__main__":
    main()
