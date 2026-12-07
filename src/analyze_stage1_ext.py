#!/usr/bin/env python3
"""Final single-shot statistical analysis & raw-prediction verifier for Stage 1-Ext
(24 prospective paired seeds 6..29 x 3 arms = 72 runs on RL-Test-400-Ext, seed=502).

Refuses to render a final verdict unless all 72/72 runs (28,800 predictions) are present and
independently verified against `parse_and_verify` with zero discrepancies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import generate_split_items, parse_and_verify
from c01_core import paired_t_ci95


ARMS = ["uniform", "asymmetric_reread", "circular_shift_reread"]
EXPECTED_SEEDS = list(range(6, 30))
EQUIV_BOUND_PP = 2.0


def doc_bootstrap_ci(item_diffs: list[float], n_boot: int = 4000, seed: int = 2026) -> list[float]:
    arr = np.asarray(item_diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def verify_and_load_all(out_dir: Path, test_seed: int = 502) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[int, list[dict[str, Any]]]], dict[str, Any]]:
    items = generate_split_items("rl_test", n=400, seed=test_seed, n_entries=4)
    item_by_id = {it["id"]: it for it in items}
    expected_ids = [it["id"] for it in items]

    runs: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ARMS}
    preds: dict[str, dict[int, list[dict[str, Any]]]] = {a: {} for a in ARMS}
    missing: list[str] = []
    mismatches = 0
    total_rows_checked = 0
    hook_anomalies: list[str] = []
    perm_counts: dict[int, int] = {k: 0 for k in range(6)}
    tagger_shas: set[str] = set()
    probe_shas: set[str] = set()
    gpus: dict[str, int] = {}

    for s in EXPECTED_SEEDS:
        for a in ARMS:
            rf = out_dir / f"run_{a}_seed{s}.json"
            pf = out_dir / f"preds_{a}_seed{s}.jsonl"
            if not rf.exists() or not pf.exists():
                missing.append(f"{a}_seed{s}")
                continue
            r_obj = json.loads(rf.read_text(encoding="utf-8"))
            runs[a][s] = r_obj
            rows = [json.loads(line) for line in pf.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(rows) == 400, f"Expected 400 rows in {pf}, got {len(rows)}"
            row_ids = [row["prompt_id"] for row in rows]
            assert row_ids == expected_ids, f"Prompt ID mismatch in {pf}"

            # Independent raw-text re-verification of every single prediction
            for row in rows:
                total_rows_checked += 1
                ver = parse_and_verify(row["text"], item_by_id[row["prompt_id"]])
                if (
                    ver["r"] != row["r"]
                    or ver["parse_fail"] != row["parse_fail"]
                    or ver["commission"] != row["commission"]
                    or ver["pure_omission"] != row["pure_omission"]
                    or abs(ver["req_fact_recall"] - row["req_fact_recall"]) > 1e-6
                ):
                    mismatches += 1
            preds[a][s] = rows

            # Integrity telemetry checks
            hooks = r_obj["train"].get("emb_hooks_before_init_end")
            if hooks != [0, 1, 1] or not r_obj["train"].get("is_activation_checkpointing", False):
                hook_anomalies.append(f"{a}_seed{s}:hooks={hooks}")
            if a == "uniform":
                perm_counts[r_obj.get("perm_index", -1)] = perm_counts.get(r_obj.get("perm_index", -1), 0) + 1
            if r_obj.get("tagger_head_sha256"):
                tagger_shas.add(r_obj["tagger_head_sha256"])
            if r_obj.get("probe_sha256"):
                probe_shas.add(r_obj["probe_sha256"])
            g = r_obj.get("gpu_name", "unknown")
            gpus[g] = gpus.get(g, 0) + 1

    integrity = {
        "n_expected_runs": len(EXPECTED_SEEDS) * len(ARMS),
        "n_missing_runs": len(missing),
        "missing": missing,
        "total_predictions_reverified": total_rows_checked,
        "reverification_mismatches": mismatches,
        "hook_anomalies": hook_anomalies,
        "perm_counts_across_24_seeds": perm_counts,
        "unique_tagger_head_sha256": sorted(tagger_shas),
        "unique_probe_sha256": sorted(probe_shas),
        "gpu_counts": gpus,
    }
    return runs, preds, integrity


def compute_contrast(
    arm_a: str,
    arm_b: str,
    runs: dict[str, dict[int, dict[str, Any]]],
    preds: dict[str, dict[int, list[dict[str, Any]]]],
    seeds: list[int],
) -> dict[str, Any]:
    # Exact integer differences out of 400 items (accuracy) and out of 2000 required facts (recall)
    acc_int_diffs = [
        int(sum(x["r"] for x in preds[arm_a][s]) - sum(x["r"] for x in preds[arm_b][s]))
        for s in seeds
    ]
    acc_pp_diffs = [100.0 * d / 400.0 for d in acc_int_diffs]

    rec_int_diffs = [
        int(round(sum(x["req_fact_recall"] * 5.0 for x in preds[arm_a][s]))
            - round(sum(x["req_fact_recall"] * 5.0 for x in preds[arm_b][s])))
        for s in seeds
    ]
    rec_pp_diffs = [100.0 * d / 2000.0 for d in rec_int_diffs]

    comm_int_diffs = [
        int(sum(1 for x in preds[arm_a][s] if x["commission"]) - sum(1 for x in preds[arm_b][s] if x["commission"]))
        for s in seeds
    ]
    comm_pp_diffs = [100.0 * d / 400.0 for d in comm_int_diffs]

    pom_int_diffs = [
        int(sum(1 for x in preds[arm_a][s] if x["pure_omission"]) - sum(1 for x in preds[arm_b][s] if x["pure_omission"]))
        for s in seeds
    ]
    pom_pp_diffs = [100.0 * d / 400.0 for d in pom_int_diffs]

    # Document-clustered bootstrap over N=400 items (mean across 24 seeds per item)
    per_item_diff_pp = [
        100.0 * float(np.mean([preds[arm_a][s][i]["r"] - preds[arm_b][s][i]["r"] for s in seeds]))
        for i in range(400)
    ]

    # Mechanistic contrasts (shared frozen probe KL & pre-clip grad norm)
    kl_final_diffs = [
        runs[arm_a][s]["train"]["shared_probe_kl"]["final"]["kl_k3"]
        - runs[arm_b][s]["train"]["shared_probe_kl"]["final"]["kl_k3"]
        for s in seeds
    ]
    kl_step1_diffs = [
        runs[arm_a][s]["train"]["shared_probe_kl"]["after_active_step1"]["kl_k3"]
        - runs[arm_b][s]["train"]["shared_probe_kl"]["after_active_step1"]["kl_k3"]
        for s in seeds
    ]
    gnorm_ep1_diffs = [
        runs[arm_a][s]["train"]["mean_grad_norm_pre_clip_ep1"]
        - runs[arm_b][s]["train"]["mean_grad_norm_pre_clip_ep1"]
        for s in seeds
    ]

    return {
        "seeds": seeds,
        "acc_correct_count_diff_per_seed": acc_int_diffs,
        "acc_diff_pp_per_seed": [round(x, 4) for x in acc_pp_diffs],
        "acc_paired_t_pp": paired_t_ci95(acc_pp_diffs, exact_int_diffs=acc_int_diffs),
        "acc_median_pp": round(float(np.median(acc_pp_diffs)), 4),
        "acc_doc_bootstrap_ci95_pp": doc_bootstrap_ci(per_item_diff_pp),
        "recall_paired_t_pp": paired_t_ci95(rec_pp_diffs, exact_int_diffs=rec_int_diffs),
        "commission_paired_t_pp": paired_t_ci95(comm_pp_diffs, exact_int_diffs=comm_int_diffs),
        "pure_omission_paired_t_pp": paired_t_ci95(pom_pp_diffs, exact_int_diffs=pom_int_diffs),
        "shared_probe_final_kl_k3_paired_t": paired_t_ci95(kl_final_diffs),
        "shared_probe_step1_kl_k3_paired_t": paired_t_ci95(kl_step1_diffs),
        "grad_norm_ep1_paired_t": paired_t_ci95(gnorm_ep1_diffs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-seed", type=int, default=502)
    ap.add_argument("--tagger-fit-sec", type=float, default=508.75)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    runs, preds, integrity = verify_and_load_all(out_dir, test_seed=args.test_seed)

    if integrity["n_missing_runs"] > 0:
        print("INCOMPLETE:", json.dumps(integrity, indent=2))
        sys.exit(2)
    assert integrity["reverification_mismatches"] == 0, f"Prediction mismatch found: {integrity}"

    seeds = EXPECTED_SEEDS
    arm_summary: dict[str, Any] = {}
    for a in ARMS:
        evals = [runs[a][s]["test_eval"] for s in seeds]
        trains = [runs[a][s]["train"] for s in seeds]
        accs = [100.0 * e["all_fact_acc"] for e in evals]
        dom_names = sorted(evals[0]["per_domain"].keys())
        per_domain = {
            d: {
                "all_fact_acc_pct": round(100.0 * float(np.mean([e["per_domain"][d]["all_fact_acc"] for e in evals])), 3),
                "req_fact_recall_pct": round(100.0 * float(np.mean([e["per_domain"][d]["req_fact_recall"] for e in evals])), 3),
                "commission_pct": round(100.0 * float(np.mean([e["per_domain"][d]["commission_rate"] for e in evals])), 3),
                "pure_omission_pct": round(100.0 * float(np.mean([e["per_domain"][d]["pure_omission_rate"] for e in evals])), 3),
            }
            for d in dom_names
        }
        arm_summary[a] = {
            "n_seeds": len(seeds),
            "all_fact_acc_pct_mean": round(float(np.mean(accs)), 4),
            "all_fact_acc_pct_std": round(float(np.std(accs, ddof=1)), 4),
            "all_fact_acc_pct_median": round(float(np.median(accs)), 4),
            "req_fact_recall_pct_mean": round(100.0 * float(np.mean([e["req_fact_recall"] for e in evals])), 4),
            "parse_fail_pct_mean": round(100.0 * float(np.mean([e["parse_fail_rate"] for e in evals])), 4),
            "commission_pct_mean": round(100.0 * float(np.mean([e["commission_rate"] for e in evals])), 4),
            "omission_pct_mean": round(100.0 * float(np.mean([e["omission_rate"] for e in evals])), 4),
            "pure_omission_pct_mean": round(100.0 * float(np.mean([e["pure_omission_rate"] for e in evals])), 4),
            "missing_key_omission_pct_mean": round(100.0 * float(np.mean([e["missing_key_omission_rate"] for e in evals])), 4),
            "mean_len_tokens": round(float(np.mean([e["mean_len_tokens"] for e in evals])), 2),
            "truncation_pct_mean": round(100.0 * float(np.mean([e["truncation_rate"] for e in evals])), 4),
            "mean_rollout_steps": round(float(np.mean([t["rollout_steps"] for t in trains])), 2),
            "mean_active_steps": round(float(np.mean([t["active_steps"] for t in trains])), 2),
            "mean_actual_opt_steps": round(float(np.mean([t["actual_opt_steps"] for t in trains])), 2),
            "mean_active_wall_sec": round(float(np.mean([t["active_wall_sec"] for t in trains])), 2),
            "mean_tagger_time_sec": round(float(np.mean([t["tagger_time_sec"] for t in trains])), 2),
            "mean_tagger_overhead_pct": round(float(np.mean([t["tagger_overhead_pct"] for t in trains])), 2),
            "amortized_offline_tagger_sec_per_run": round(args.tagger_fit_sec / len(seeds), 2) if a != "uniform" else 0.0,
            "mean_peak_vram_gb": round(float(np.mean([t["peak_vram_gb"] for t in trains])), 3),
            "mean_weight_std_neg": round(float(np.mean([t["mean_weight_std_neg"] for t in trains])), 5),
            "mean_grad_norm_pre_clip_ep1": round(float(np.mean([t["mean_grad_norm_pre_clip_ep1"] for t in trains])), 5),
            "mean_grad_norm_pre_clip_ep2": round(float(np.mean([t["mean_grad_norm_pre_clip_ep2"] for t in trains])), 5),
            "mean_frac_grad_clipped": round(float(np.mean([t["frac_grad_clipped"] for t in trains])), 5),
            "mean_step1_grad_norm_ep1": round(float(np.mean([t["step1_diag"]["grad_norm_pre_clip_ep1"] for t in trains])), 5),
            "mean_step1_grad_norm_ep2": round(float(np.mean([t["step1_diag"]["grad_norm_pre_clip_ep2"] for t in trains])), 5),
            "mean_approx_kl_epoch2_onpolicy": round(float(np.mean([t["mean_approx_kl_epoch2"] for t in trains])), 6),
            "mean_clip_frac_epoch2": round(float(np.mean([t["mean_clip_frac_epoch2"] for t in trains])), 5),
            "mean_probe_step1_kl_k3": round(float(np.mean([t["shared_probe_kl"]["after_active_step1"]["kl_k3"] for t in trains])), 6),
            "mean_probe_mid_kl_k3": round(float(np.mean([t["shared_probe_kl"]["midpoint"]["kl_k3"] for t in trains])), 6),
            "mean_probe_final_kl_k3": round(float(np.mean([t["shared_probe_kl"]["final"]["kl_k3"] for t in trains])), 6),
            "mean_probe_final_abs_delta_lp": round(float(np.mean([t["shared_probe_kl"]["final"]["mean_abs_delta_lp"] for t in trains])), 6),
            "per_domain": per_domain,
            "per_seed_acc_pct": {str(s): round(100.0 * runs[a][s]["test_eval"]["all_fact_acc"], 2) for s in seeds},
        }

    contrasts = {
        "asymmetric_minus_circular": compute_contrast("asymmetric_reread", "circular_shift_reread", runs, preds, seeds),
        "asymmetric_minus_uniform": compute_contrast("asymmetric_reread", "uniform", runs, preds, seeds),
        "circular_minus_uniform": compute_contrast("circular_shift_reread", "uniform", runs, preds, seeds),
    }

    # Pre-registered prospective decision rule (PROTOCOL_LOCKED.json)
    ac = contrasts["asymmetric_minus_circular"]["acc_paired_t_pp"]
    au = contrasts["asymmetric_minus_uniform"]["acc_paired_t_pp"]
    au_rec = contrasts["asymmetric_minus_uniform"]["recall_paired_t_pp"]
    cu = contrasts["circular_minus_uniform"]["acc_paired_t_pp"]

    ac_lo, ac_hi = ac["ci95"]
    au_lo, au_hi = au["ci95"]
    cu_lo, _cu_hi = cu["ci95"]
    rec_lo = au_rec["ci95"][0]

    equiv_met = (au_lo > 0.0) and (cu_lo > 0.0) and (ac_lo > -EQUIV_BOUND_PP) and (ac_hi < EQUIV_BOUND_PP)

    if ac_lo > 0.0 and au["mean"] >= 3.0 and au_lo > 0.0 and rec_lo > -1.0:
        verdict = "FULL_CLAIM_SUPPORTED"
    elif equiv_met:
        verdict = "NONUNIFORM_WEIGHTING_EQUIVALENT"
    elif ac_lo > 0.0:
        verdict = "LOCALIZATION_ONLY_SUBTHRESHOLD"
    elif au_hi < 3.0 and ac_lo <= 0.0:
        verdict = "NULL_OR_NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"

    summary = {
        "study": "stage1_ext_prospective_24seed_3arm",
        "test_panel": {"split": "rl_test", "seed": args.test_seed, "n_items": 400, "n_entries": 4},
        "equivalence_bound_pp": EQUIV_BOUND_PP,
        "integrity": integrity,
        "arm_summary": arm_summary,
        "contrasts": contrasts,
        "verdict": verdict,
    }

    out_path = out_dir / "stage1_ext_final_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
