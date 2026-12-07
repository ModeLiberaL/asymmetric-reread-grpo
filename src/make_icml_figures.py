#!/usr/bin/env python3
"""Generate all publication-grade vector figures (PDF + 300 DPI PNG) for the ICML manuscript
strictly from verified experimental JSON artifacts.

Figures:
  1. `fig1_method_weights`: Real mixed-failure rollout token-level weight profile comparing
     Uniform, Asymmetric-Reread, Circular-Shift, and Value-Span-Only across syntax, supported
     value, and distractor-copy error tokens.
  2. `fig2_causal_attribution`: Six-arm equal-wall-clock causal attribution study (Block B):
     accuracy & commission bar/error comparison + paired-seed 95% Student-t CI forest plot
     with Holm-Bonferroni adjusted exact sign-flip p-values.
  3. `fig3_mechanistic_dynamics`: Mechanistic verification across the 24-seed unregularized
     diagnostic study (Stage 1-Ext) and KL-regularized Block B: weight-variance confound
     refutation (weight std vs ep1 gradient norm), probe KL & collapse control, and
     unconditional error decomposition (commission, distractor-copy, pure omission, parse fail).
  4. `fig4_generalization_realworld`: Cross-scale & cross-family generalization (Qwen2.5-1.5B,
     Qwen2.5-3B, Llama-3.2-3B), real-world unseen-API function calling, and non-circular
     zero-shot RAGTruth faithfulness under LettuceDetect and MiniCheck.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    "asymmetric_reread": "#0072B2",     # strong blue (ours)
    "uniform": "#666666",               # neutral slate gray
    "circular_shift_reread": "#D55E00", # vermilion
    "value_span_only": "#E69F00",       # amber/orange
    "symmetric_reread": "#CC79A7",      # muted magenta
    "string_mismatch": "#009E73",       # bluish green
    "base": "#999999",
}

ARM_LABELS = {
    "asymmetric_reread": "ARG (Ours)",
    "uniform": "Uniform",
    "circular_shift_reread": "Circular-Shift",
    "value_span_only": "Value-Span-Only",
    "symmetric_reread": "Symmetric-Reread",
    "string_mismatch": "StringMismatch",
    "base": "Base",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[Fig] Saved {FIG_DIR / stem}.pdf & .png")


def make_fig1(example_path: Path) -> None:
    if not example_path.exists():
        print(f"[Fig1] Skipping (missing {example_path})")
        return
    ex = json.loads(example_path.read_text(encoding="utf-8"))
    toks = [t.replace("\n", "\\n") for t in ex["tokens"]]
    T = len(toks)
    x = np.arange(T)
    w_asym = np.array(ex["w_asym"])
    w_circ = np.array(ex["w_circ"])
    w_val = np.array(ex["w_val_only"])
    full_lab = np.array(ex["full_labels"])
    kv_mask = np.array(ex["known_val_mask"], dtype=bool)
    sup_val_mask = kv_mask & (full_lab == 0)
    err_mask = (full_lab == 1)

    fig, axes = plt.subplots(3, 1, figsize=(7.4, 4.45), sharex=True, gridspec_kw={"hspace": 0.38})
    panels = [
        (axes[0], w_asym, PALETTE["asymmetric_reread"], r"ARG (Ours): $w_t = 1 + p_t - \bar{p}$"),
        (axes[1], w_val, PALETTE["value_span_only"], r"Value-Span-Only: $w_t = 1 + \mathbb{I}[t \in V] - \rho_V$ ($\Delta_{w|V} = 0$)"),
        (axes[2], w_circ, PALETTE["circular_shift_reread"], r"Circular-Shift: $w'_t = w_{1+((t-1+k)\,\mathrm{mod}\,T)}$ (exact same histogram)"),
    ]

    for ax, w, col, title in panels:
        # Shade token categories in background
        for j in range(T):
            if err_mask[j]:
                ax.axvspan(j - 0.5, j + 0.5, color="#FDE2E1", alpha=0.85, zorder=0)
            elif sup_val_mask[j]:
                ax.axvspan(j - 0.5, j + 0.5, color="#E4F4EA", alpha=0.75, zorder=0)
        ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0, zorder=1, label="Uniform ($w_t = 1$)")
        ax.bar(x, w, width=0.72, color=col, alpha=0.88, edgecolor="none", zorder=2)
        ax.set_ylim(0.0, 2.28)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_ylabel("Weight $w_t$")
        ax.set_title(title, loc="left", pad=4, fontsize=9.0)

        # Annotate within-value gap right on each panel
        gap_v = float(w[err_mask].mean() - w[sup_val_mask].mean()) if (err_mask.any() and sup_val_mask.any()) else 0.0
        ax.text(
            0.992, 0.94, rf"$\Delta_{{w|V}} = {gap_v:+.2f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
        )

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(toks, rotation=58, ha="right", fontsize=6.4)
    axes[2].set_xlim(-0.7, T - 0.3)

    p_err = mpatches.Patch(color="#FDE2E1", label="Unsupported distractor-copy span ($E_i$)")
    p_sup = mpatches.Patch(color="#E4F4EA", label="Supported value spans ($V_i \\setminus E_i$)")
    p_syn = mpatches.Patch(facecolor="white", edgecolor="#CCCCCC", label="Keys / syntax ($[T_i] \\setminus V_i$)")
    fig.legend(handles=[p_err, p_sup, p_syn], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    save_fig(fig, "fig1_method_weights")


def make_fig2(block_b_path: Path) -> None:
    if not block_b_path.exists():
        print(f"[Fig2] Skipping (missing {block_b_path})")
        return
    data = json.loads(block_b_path.read_text(encoding="utf-8"))
    arms_order = [
        a for a in (
            "asymmetric_reread", "uniform", "circular_shift_reread",
            "value_span_only", "symmetric_reread", "string_mismatch"
        )
        if a in data["arm_summary"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.15, 1.05], "wspace": 0.56})

    # Left panel: Grouped bars for Accuracy & Commission
    idx = np.arange(len(arms_order))
    accs = [data["arm_summary"][a]["all_fact_acc_pct_mean"] for a in arms_order]
    comms = [data["arm_summary"][a]["commission_pct_mean"] for a in arms_order]
    cols = [PALETTE[a] for a in arms_order]
    labels = [ARM_LABELS[a] for a in arms_order]

    w = 0.36
    b1 = ax1.bar(idx - w / 2, accs, width=w, color=cols, alpha=0.92, edgecolor="black", linewidth=0.5, label="All-Fact Acc (%) ↑")
    b2 = ax1.bar(idx + w / 2, comms, width=w, color=cols, alpha=0.38, edgecolor="black", linewidth=0.5, hatch="///", label="Commission (%) ↓")
    for bar, v in zip(b1, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    for bar, v in zip(b2, comms):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylim(0, max(accs) + 21.0)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Six-Arm Attribution (Equal Wall-Clock)", loc="left", pad=6)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)

    # Right panel: Paired-seed 95% Student-t CI forest plot (ARG minus each control)
    ctrls = [a for a in arms_order if a != "asymmetric_reread"]
    y = np.arange(len(ctrls))[::-1]
    holm_comm = data.get("holm_adjusted_sign_p", {}).get("commission", {})

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    max_hi = 0.0
    min_lo = 0.0
    for yi, ctrl in zip(y, ctrls):
        ckey = f"asymmetric_reread_minus_{ctrl}"
        c = data["contrasts"][ckey]
        am = c["acc_paired_t_pp"]["mean"]
        alo, ahi = c["acc_paired_t_pp"]["ci95"]
        cm = c["commission_paired_t_pp"]["mean"]
        clo, chi = c["commission_paired_t_pp"]["ci95"]
        max_hi = max(max_hi, ahi, chi)
        min_lo = min(min_lo, alo, clo)
        ax2.errorbar(am, yi + 0.14, xerr=[[am - alo], [ahi - am]], fmt="o", color=PALETTE["asymmetric_reread"],
                     capsize=3, markersize=4.5, lw=1.4, label="Δ Acc (pp) ↑" if yi == y[0] else None)
        ax2.errorbar(cm, yi - 0.14, xerr=[[cm - clo], [chi - cm]], fmt="s", color=PALETTE["circular_shift_reread"],
                     capsize=3, markersize=4.2, lw=1.4, label="Δ Comm (pp) ↓" if yi == y[0] else None)
        p_c = holm_comm.get(ckey, c["commission_paired_t_pp"]["sign_p"])
        p_str = f"p={p_c:.3f}" if p_c >= 0.001 else "p<.001"
        ax2.text(max(ahi, chi) + 1.0, yi, p_str, va="center", ha="left", fontsize=6.6, color="#222222")

    ax2.set_yticks(y)
    ax2.set_yticklabels([f"vs {ARM_LABELS[c]}" for c in ctrls])
    ax2.set_ylim(-0.65, len(ctrls) - 0.05)
    ax2.set_xlim(min_lo - 3.5, max_hi + 10.5)
    ax2.set_xlabel("Paired Difference (pp, 95% Student-t CI)")
    ax2.set_title("(b) ARG − Control Contrasts (Holm p on Comm)", loc="left", pad=6)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)

    save_fig(fig, "fig2_causal_attribution")


def make_fig3(stage1_ext_path: Path, block_b_path: Path) -> None:
    if not stage1_ext_path.exists():
        print(f"[Fig3] Skipping (missing {stage1_ext_path})")
        return
    s1 = json.loads(stage1_ext_path.read_text(encoding="utf-8"))
    b_data = json.loads(block_b_path.read_text(encoding="utf-8")) if block_b_path.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.75), gridspec_kw={"wspace": 0.62})

    # (a) Weight-variance confound falsification from 24-seed Stage 1-Ext
    ax = axes[0]
    a3 = ["uniform", "circular_shift_reread", "asymmetric_reread"]
    x = np.arange(3)
    wstd = [s1["arm_summary"][a]["mean_weight_std_neg"] for a in a3]
    gnorm = [s1["arm_summary"][a]["mean_grad_norm_pre_clip_ep1"] * 100.0 for a in a3]  # x10^-2
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    b_std = ax.bar(x - 0.18, wstd, width=0.33, color="#B8C4CC", edgecolor="black", lw=0.5, label="Weight Std")
    b_gn = ax_r.bar(x + 0.18, gnorm, width=0.33, color=[PALETTE[a] for a in a3], edgecolor="black", lw=0.5, label="Grad Norm")
    ax.set_xticks(x)
    ax.set_xticklabels(["Unif", "Circ", "ARG"])
    ax.set_ylabel("Neg. Weight Std")
    ax_r.set_ylabel(r"Ep1 Grad Norm ($\times 10^{-2}$)")
    ax.set_ylim(0, 0.45)
    ax_r.set_ylim(0, 14.5)
    ax.set_title("(a) Weight Variance vs. Grad", loc="left", fontsize=8.8)
    ax_r.text(2 + 0.18, gnorm[2] + 0.35, "24/24↑", ha="center", fontsize=6.8, fontweight="bold", color=PALETTE["asymmetric_reread"])
    h1 = mpatches.Patch(facecolor="#B8C4CC", edgecolor="black", lw=0.5, label="Weight Std")
    h2 = mpatches.Patch(facecolor=PALETTE["asymmetric_reread"], edgecolor="black", lw=0.5, label="Ep1 Grad Norm")
    ax.legend(handles=[h1, h2], loc="upper left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.9)

    # (b) Unregularized (Stage 1-Ext, beta=0) vs KL-regularized (Block B) variance & collapses
    ax = axes[1]
    if b_data is not None:
        arms_cmp = ["uniform", "circular_shift_reread", "asymmetric_reread"]
        x = np.arange(3)
        sd_unreg = [s1["arm_summary"][a]["all_fact_acc_pct_std"] for a in arms_cmp]
        sd_kl = [b_data["arm_summary"][a]["all_fact_acc_pct_std"] for a in arms_cmp]
        ax.bar(x - 0.18, sd_unreg, width=0.34, color="#CCCCCC", edgecolor="black", lw=0.5, label=r"$\beta=0$ (T4)")
        ax.bar(x + 0.18, sd_kl, width=0.34, color=[PALETTE[a] for a in arms_cmp], edgecolor="black", lw=0.5, label=r"KL + Gated (L4)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Unif", "Circ", "ARG"])
        ax.set_ylim(0, max(sd_unreg + sd_kl) * 1.28)
        ax.set_ylabel("Cross-Seed Acc SD (pp) ↓")
        ax.set_title("(b) Stability & KL Control", loc="left", fontsize=8.8)
        ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.9)
    else:
        kls = [s1["arm_summary"][a]["mean_probe_final_kl_k3"] for a in a3]
        ax.bar(np.arange(3), kls, color=[PALETTE[a] for a in a3], edgecolor="black", lw=0.5)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(["Unif", "Circ", "ARG"])
        ax.set_ylim(0, max(kls) * 1.22)
        ax.set_ylabel("Final Probe KL ($k_3$)")
        ax.set_title("(b) Shared-Probe Policy Shift", loc="left", fontsize=8.8)

    # (c) Error decomposition on primary study (Block B if available, else Stage 1-Ext)
    ax = axes[2]
    src = b_data if b_data is not None else s1
    arms_e = [a for a in ("uniform", "circular_shift_reread", "value_span_only", "asymmetric_reread") if a in src["arm_summary"]]
    x = np.arange(len(arms_e))
    comm = np.array([src["arm_summary"][a]["commission_pct_mean"] for a in arms_e])
    pom = np.array([src["arm_summary"][a]["pure_omission_pct_mean"] for a in arms_e])
    pf = np.array([src["arm_summary"][a]["parse_fail_pct_mean"] for a in arms_e])
    ax.bar(x, comm, width=0.54, color="#D55E00", alpha=0.85, label="Commission")
    ax.bar(x, pom, width=0.54, bottom=comm, color="#56B4E9", alpha=0.88, label="Pure Omission")
    ax.bar(x, pf, width=0.54, bottom=comm + pom, color="#444444", alpha=0.85, label="Parse Fail")
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a].replace(" (Ours)", "").replace("-Only", "") for a in arms_e], rotation=18, ha="right", fontsize=7.0)
    ax.set_ylim(0, float(np.max(comm + pom + pf)) * 1.38)
    ax.set_ylabel("Total Error Rate (%) ↓")
    ax.set_title("(c) Error Decomposition", loc="left", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92)

    save_fig(fig, "fig3_mechanistic_dynamics")


def make_fig4(block_b: Path, qwen3b: Path, llama3b: Path, real_fc: Path, ragtruth: Path) -> None:
    if not (qwen3b.exists() or llama3b.exists() or real_fc.exists() or ragtruth.exists()):
        print("[Fig4] Skipping (no Block C/D summaries present yet)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), gridspec_kw={"wspace": 0.42})

    # (a) Cross-scale & Cross-family commission reduction across 3 backbones
    ax = axes[0]
    backbones = [
        ("Qwen2.5\n1.5B", block_b),
        ("Qwen2.5\n3B", qwen3b),
        ("Llama-3.2\n3B", llama3b),
    ]
    arms4 = ["uniform", "circular_shift_reread", "value_span_only", "asymmetric_reread"]
    present = [(lbl, json.loads(p.read_text(encoding="utf-8"))) for lbl, p in backbones if p.exists()]
    if present:
        x = np.arange(len(present))
        w = 0.19
        max_v = 0.0
        for i, a in enumerate(arms4):
            vals = [d["arm_summary"][a]["commission_pct_mean"] for _, d in present if a in d["arm_summary"]]
            if len(vals) == len(present):
                max_v = max(max_v, max(vals))
                ax.bar(x + (i - 1.5) * w, vals, width=w, color=PALETTE[a], edgecolor="black", lw=0.4, label=ARM_LABELS[a])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in present], fontsize=7.4)
        ax.set_ylim(0, max_v * 1.38)
        ax.set_ylabel("Commission Rate (%) ↓")
        ax.set_title("(a) Cross-Scale & Family", loc="left", fontsize=8.8)
        ax.legend(loc="upper center", ncol=2, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)

    # (b) Real-world unseen-API function calling (`real_fc`)
    ax = axes[1]
    if real_fc.exists():
        d = json.loads(real_fc.read_text(encoding="utf-8"))
        arms_fc = [a for a in arms4 if a in d["arm_summary"]]
        x = np.arange(len(arms_fc))
        recs = [d["arm_summary"][a]["req_fact_recall_pct_mean"] for a in arms_fc]
        valids = [100.0 - d["arm_summary"][a]["parse_fail_pct_mean"] for a in arms_fc]
        b1 = ax.bar(x - 0.18, valids, width=0.34, color=[PALETTE[a] for a in arms_fc], alpha=0.88, edgecolor="black", lw=0.45, label="Valid JSON (%) ↑")
        b2 = ax.bar(x + 0.18, recs, width=0.34, color=[PALETTE[a] for a in arms_fc], alpha=0.38, edgecolor="black", lw=0.45, hatch="///", label="Arg Recall (%) ↑")
        for bar, v in zip(b1, valids):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0)
        for bar, v in zip(b2, recs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a].replace(" (Ours)", "").replace("-Only", "") for a in arms_fc], rotation=18, ha="right", fontsize=6.8)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylim(0, 120)
        ax.set_ylabel("Percentage (%) ↑")
        ax.set_title("(b) Real Unseen-API FC", loc="left", fontsize=8.8)
        ax.legend(loc="upper center", ncol=2, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95)

    # (c) Zero-shot RAGTruth faithfulness (LettuceDetect & MiniCheck on real_fc checkpoints + Base)
    ax = axes[2]
    if ragtruth.exists():
        rd = json.loads(ragtruth.read_text(encoding="utf-8"))
        agg: dict[str, list[dict[str, float]]] = {}
        for k, v in rd["summary"].items():
            if k == "base":
                agg.setdefault("base", []).append(v)
            elif k.startswith("realfc_"):
                arm_k = k[len("realfc_"):].split("_seed")[0]
                agg.setdefault(arm_k, []).append(v)
        order_r = [a for a in ("base", "uniform", "circular_shift_reread", "value_span_only", "asymmetric_reread") if a in agg]
        x = np.arange(len(order_r))
        ld_halluc = [float(np.mean([v["ld_halluc_rate_pct"] for v in agg[a]])) for a in order_r]
        mc_sup = [float(np.mean([v["mc_all_supported_pct"] for v in agg[a]])) for a in order_r]
        ax.bar(x - 0.18, ld_halluc, width=0.34, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.45, label="LD Halluc (%) ↓")
        ax.bar(x + 0.18, mc_sup, width=0.34, color="#0072B2", alpha=0.85, edgecolor="black", lw=0.45, label="MC All-Sup (%) ↑")
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS.get(a, a).replace(" (Ours)", "").replace("-Only", "") for a in order_r], rotation=22, ha="right", fontsize=6.6)
        ax.set_ylim(0, max(ld_halluc + mc_sup) * 1.35)
        ax.set_ylabel("Rate (%)")
        ax.set_title("(c) Zero-Shot RAGTruth", loc="left", fontsize=8.8)
        ax.legend(loc="upper center", ncol=2, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)

    save_fig(fig, "fig4_generalization_realworld")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-example", default=str(ROOT / "runs" / "icml_block_b" / "fig1_real_example.json"))
    ap.add_argument("--stage1-ext", default=str(ROOT / "runs" / "stage1_ext" / "stage1_ext_final_summary.json"))
    ap.add_argument("--block-b", default=str(ROOT / "runs" / "icml_block_b" / "icml_analysis_summary.json"))
    ap.add_argument("--qwen3b", default=str(ROOT / "runs" / "icml_block_c_qwen3b" / "icml_analysis_summary.json"))
    ap.add_argument("--llama3b", default=str(ROOT / "runs" / "icml_block_c_llama3b" / "icml_analysis_summary.json"))
    ap.add_argument("--real-fc", default=str(ROOT / "runs" / "icml_block_d_realfc" / "icml_analysis_summary.json"))
    ap.add_argument("--ragtruth", default=str(ROOT / "runs" / "icml_block_d_ragtruth" / "ragtruth_results.json"))
    args = ap.parse_args()

    configure_style()
    make_fig1(Path(args.fig1_example))
    make_fig2(Path(args.block_b))
    make_fig3(Path(args.stage1_ext), Path(args.block_b))
    make_fig4(Path(args.block_b), Path(args.qwen3b), Path(args.llama3b), Path(args.real_fc), Path(args.ragtruth))


if __name__ == "__main__":
    main()
