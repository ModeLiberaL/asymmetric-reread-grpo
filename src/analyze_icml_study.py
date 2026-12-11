#!/usr/bin/env python3
"""Universal independent verification & exact statistical inference engine for all ICML studies
(`toollog` 4-arm/6-arm and `real_fc` 4-arm, across any seed list and any backbone).

Independently re-verifies EVERY raw prediction text in `preds_*.jsonl` against the deterministic
verifier (`parse_and_verify` or `parse_and_verify_fc`) with zero-discrepancy assertion, computes
exact paired-t 95% CIs (exact `t.ppf(0.975, df)`), exact DP sign-flip p-values on integer counts,
document-clustered bootstrap 95% CIs, Holm-Bonferroni adjusted p-values across contrasts,
distractor-copy counts (for `toollog`), and full mechanistic KL / grad-norm / compute tables.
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
from c01_real_fc import load_real_fc_splits, parse_and_verify_fc


def doc_bootstrap_ci(item_diffs: list[float], n_boot: int = 4000, seed: int = 2026) -> list[float]:
    arr = np.asarray(item_diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(ordered):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 8)
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--benchmark", choices=["toollog", "real_fc"], required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--n-entries", type=int, default=4)
    ap.add_argument("--test-seed", type=int, default=503)
    ap.add_argument("--fc-cache", default="")
    ap.add_argument("--tagger-fit-sec", type=float, default=0.0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.benchmark == "toollog":
        items = generate_split_items("rl_test", n=400, seed=args.test_seed, n_entries=args.n_entries)
        verify_fn = parse_and_verify
    else:
        splits = load_real_fc_splits(seed=2026, cache_path=(args.fc_cache or None), allow_legacy_cache=True)
        items = splits["rl_test"][:400]
        verify_fn = parse_and_verify_fc

    item_by_id = {it["id"]: it for it in items}
    expected_ids = [it["id"] for it in items]
    n_items = len(items)

    runs: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in args.arms}
    preds: dict[str, dict[int, list[dict[str, Any]]]] = {a: {} for a in args.arms}
    distractor_hits: dict[str, dict[int, int]] = {a: {} for a in args.arms}
    missing: list[str] = []
    mismatches = 0
    total_rows = 0
    hook_anomalies: list[str] = []

    for s in args.seeds:
        for a in args.arms:
            rf = out_dir / f"run_{a}_seed{s}.json"
            pf = out_dir / f"preds_{a}_seed{s}.jsonl"
            if not rf.exists() or not pf.exists():
                missing.append(f"{a}_seed{s}")
                continue
            r_obj = json.loads(rf.read_text(encoding="utf-8"))
            runs[a][s] = r_obj
            rows = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(rows) == n_items, f"{pf}: expected {n_items}, got {len(rows)}"
            assert [row["prompt_id"] for row in rows] == expected_ids, f"ID mismatch in {pf}"

            dh = 0
            for row in rows:
                total_rows += 1
                ver = verify_fn(row["text"], item_by_id[row["prompt_id"]])
                if (
                    ver["r"] != row["r"]
                    or ver["parse_fail"] != row["parse_fail"]
                    or ver["commission"] != row["commission"]
                    or ver["pure_omission"] != row["pure_omission"]
                    or abs(ver["req_fact_recall"] - row["req_fact_recall"]) > 1e-5
                ):
                    mismatches += 1
                if any(sp.get("category") == "distractor_copy" for sp in ver.get("asserted_spans", [])):
                    dh += 1
            preds[a][s] = rows
            distractor_hits[a][s] = dh

            hooks = r_obj["train"].get("emb_hooks_before_init_end", [])
            if len(hooks) == 3 and hooks[1] != hooks[2]:
                hook_anomalies.append(f"{a}_seed{s}:hooks={hooks}")

    if missing:
        print(json.dumps({"status": "INCOMPLETE", "missing": missing, "n_missing": len(missing)}, indent=2))
        sys.exit(2)
    assert mismatches == 0, f"CRITICAL: {mismatches} raw-prediction verification mismatches!"

    arm_summary: dict[str, Any] = {}
    for a in args.arms:
        evals = [runs[a][s]["test_eval"] for s in args.seeds]
        trains = [runs[a][s]["train"] for s in args.seeds]
        accs = [100.0 * e["all_fact_acc"] for e in evals]
        dom_names = sorted(evals[0]["per_domain"].keys())
        arm_summary[a] = {
            "n_seeds": len(args.seeds),
            "all_fact_acc_pct_mean": round(float(np.mean(accs)), 4),
            "all_fact_acc_pct_std": round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else 0.0,
            "all_fact_acc_pct_median": round(float(np.median(accs)), 4),
            "req_fact_recall_pct_mean": round(100.0 * float(np.mean([e["req_fact_recall"] for e in evals])), 4),
            "commission_pct_mean": round(100.0 * float(np.mean([e["commission_rate"] for e in evals])), 4),
            "comm_or_pf_pct_mean": round(100.0 * float(np.mean([e["commission_rate"] + e["parse_fail_rate"] for e in evals])), 4),
            "pure_omission_pct_mean": round(100.0 * float(np.mean([e["pure_omission_rate"] for e in evals])), 4),
            "parse_fail_pct_mean": round(100.0 * float(np.mean([e["parse_fail_rate"] for e in evals])), 4),
            "distractor_copy_pct_mean": round(100.0 * float(np.mean([distractor_hits[a][s] / n_items for s in args.seeds])), 4),
            "mean_len_tokens": round(float(np.mean([e["mean_len_tokens"] for e in evals])), 2),
            "truncation_pct_mean": round(100.0 * float(np.mean([e["truncation_rate"] for e in evals])), 4),
            "mean_rollout_steps": round(float(np.mean([t["rollout_steps"] for t in trains])), 2),
            "mean_actual_opt_steps": round(float(np.mean([t["actual_opt_steps"] for t in trains])), 2),
            "mean_active_wall_sec": round(float(np.mean([t["active_wall_sec"] for t in trains])), 2),
            "mean_tagger_overhead_pct": round(float(np.mean([t["tagger_overhead_pct"] for t in trains])), 2),
            "amortized_offline_tagger_sec_per_run": round(args.tagger_fit_sec / len(args.seeds), 2) if a in {"asymmetric_reread", "circular_shift_reread", "symmetric_reread", "reread_shaping", "reread_shaping_bounded"} else 0.0,
            "mean_peak_vram_gb": round(float(np.mean([t["peak_vram_gb"] for t in trains])), 3),
            "mean_weight_std_neg": round(float(np.mean([t["mean_weight_std_neg"] for t in trains])), 5),
            "mean_grad_norm_ep1": round(float(np.mean([t["mean_grad_norm_pre_clip_ep1"] for t in trains])), 5),
            "mean_approx_kl_ep2": round(float(np.mean([t["mean_approx_kl_epoch2"] for t in trains])), 6),
            "mean_ref_kl_train": round(float(np.mean([t.get("mean_ref_kl_train", 0.0) for t in trains])), 6),
            "mean_probe_final_kl_k3": round(float(np.mean([t["shared_probe_kl"].get("final", {}).get("kl_k3", 0.0) for t in trains])), 6),
            "n_domain_collapses_lt50": sum(
                1 for e in evals for dm in e["per_domain"].values() if dm["all_fact_acc"] < 0.50
            ),
            "per_domain_acc_pct": {
                d: round(100.0 * float(np.mean([e["per_domain"][d]["all_fact_acc"] for e in evals])), 3)
                for d in dom_names
            },
            "per_seed_acc_pct": {str(s): round(100.0 * runs[a][s]["test_eval"]["all_fact_acc"], 2) for s in args.seeds},
        }

    # Pairwise contrasts: asymmetric_reread minus every other arm (plus circular - uniform if present)
    contrasts: dict[str, Any] = {}
    pairs: list[tuple[str, str]] = []
    if "asymmetric_reread" in args.arms:
        for b in args.arms:
            if b != "asymmetric_reread":
                pairs.append(("asymmetric_reread", b))
    if "circular_shift_reread" in args.arms and "uniform" in args.arms:
        pairs.append(("circular_shift_reread", "uniform"))
    if "value_span_only" in args.arms and "uniform" in args.arms:
        pairs.append(("value_span_only", "uniform"))

    for a, b in pairs:
        acc_int = [int(sum(x["r"] for x in preds[a][s]) - sum(x["r"] for x in preds[b][s])) for s in args.seeds]
        acc_pp = [100.0 * d / n_items for d in acc_int]
        comm_int = [int(sum(1 for x in preds[a][s] if x["commission"]) - sum(1 for x in preds[b][s] if x["commission"])) for s in args.seeds]
        comm_pp = [100.0 * d / n_items for d in comm_int]
        cp_int = [int(sum(1 for x in preds[a][s] if (x["commission"] or x["parse_fail"])) - sum(1 for x in preds[b][s] if (x["commission"] or x["parse_fail"]))) for s in args.seeds]
        cp_pp = [100.0 * d / n_items for d in cp_int]
        pom_int = [int(sum(1 for x in preds[a][s] if x["pure_omission"]) - sum(1 for x in preds[b][s] if x["pure_omission"])) for s in args.seeds]
        pom_pp = [100.0 * d / n_items for d in pom_int]
        pf_int = [int(sum(1 for x in preds[a][s] if x["parse_fail"]) - sum(1 for x in preds[b][s] if x["parse_fail"])) for s in args.seeds]
        pf_pp = [100.0 * d / n_items for d in pf_int]
        rec_pp = [100.0 * (runs[a][s]["test_eval"]["req_fact_recall"] - runs[b][s]["test_eval"]["req_fact_recall"]) for s in args.seeds]
        dist_int = [distractor_hits[a][s] - distractor_hits[b][s] for s in args.seeds]
        dist_pp = [100.0 * d / n_items for d in dist_int]
        per_item_diff_pp = [
            100.0 * float(np.mean([preds[a][s][i]["r"] - preds[b][s][i]["r"] for s in args.seeds]))
            for i in range(n_items)
        ]
        contrasts[f"{a}_minus_{b}"] = {
            "acc_paired_t_pp": paired_t_ci95(acc_pp, exact_int_diffs=acc_int),
            "acc_doc_bootstrap_ci95_pp": doc_bootstrap_ci(per_item_diff_pp),
            "commission_paired_t_pp": paired_t_ci95(comm_pp, exact_int_diffs=comm_int),
            "comm_or_pf_paired_t_pp": paired_t_ci95(cp_pp, exact_int_diffs=cp_int),
            "pure_omission_paired_t_pp": paired_t_ci95(pom_pp, exact_int_diffs=pom_int),
            "parse_fail_paired_t_pp": paired_t_ci95(pf_pp, exact_int_diffs=pf_int),
            "recall_paired_t_pp": paired_t_ci95(rec_pp),
            "distractor_copy_paired_t_pp": paired_t_ci95(dist_pp, exact_int_diffs=dist_int),
        }

    # Holm-Bonferroni adjustment across all asymmetric_reread_minus_* primary contrasts
    asym_acc_ps = {k: v["acc_paired_t_pp"]["sign_p"] for k, v in contrasts.items() if k.startswith("asymmetric_reread_minus_")}
    asym_comm_ps = {k: v["commission_paired_t_pp"]["sign_p"] for k, v in contrasts.items() if k.startswith("asymmetric_reread_minus_")}

    out = {
        "benchmark": args.benchmark,
        "out_dir": str(out_dir),
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "arms": args.arms,
        "integrity": {
            "total_runs": len(args.seeds) * len(args.arms),
            "total_predictions_reverified": total_rows,
            "reverification_mismatches": mismatches,
            "hook_anomalies": hook_anomalies,
        },
        "arm_summary": arm_summary,
        "contrasts": contrasts,
        "holm_adjusted_sign_p": {
            "all_fact_acc": holm_adjust(asym_acc_ps),
            "commission": holm_adjust(asym_comm_ps),
        },
    }
    out_p = Path(args.out_json) if args.out_json else (out_dir / "icml_analysis_summary.json")
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
