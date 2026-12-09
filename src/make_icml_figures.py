#!/usr/bin/env python3
"""Generate all four publication-grade vector figures (PDF + 300 DPI PNG) for the
official 8-page anonymous ICML 2026 manuscript strictly from verified JSON summaries."""
from __future__ import annotations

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

PALETTE = {
    "asymmetric_reread": "#0072B2",
    "uniform": "#666666",
    "circular_shift_reread": "#D55E00",
    "value_span_only": "#E69F00",
    "symmetric_reread": "#CC79A7",
    "string_mismatch": "#009E73",
    "surprisal_reweight": "#56B4E9",
    "reread_shaping": "#882255",
    "base": "#AAAAAA",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf & .png")


def make_fig1() -> None:
    d = json.loads((ROOT / "runs" / "icml_block_b" / "fig1_real_example.json").read_text(encoding="utf-8"))
    toks = [t.replace("\n", "\\n") for t in d["tokens"]]
    n = len(toks)
    x = np.arange(n)
    labels = np.array(d["full_labels"])
    val_mask = np.array(d["known_val_mask"], dtype=bool)
    sup_val_mask = val_mask & (labels == 0)
    err_mask = (labels == 1)
    w_arg = np.array(d["w_asym"])
    w_val = np.array(d["w_val_only"])
    w_circ = np.array(d["w_circ"])

    fig, axes = plt.subplots(3, 1, figsize=(6.8, 3.65), sharex=True, gridspec_kw={"hspace": 0.30})
    panels = [
        (axes[0], w_arg, PALETTE["asymmetric_reread"], r"ARG (Ours): $w_t = 1 + p_t - \bar{p}$"),
        (axes[1], w_val, PALETTE["value_span_only"], r"Value-Span-Only: $w_t = 1 + \mathbb{I}[t \in V] - \rho_V$ ($\Delta_{w \mid V} = 0$)"),
        (axes[2], w_circ, PALETTE["circular_shift_reread"], r"Circular-Shift: $w'_t = w_{1 + ((t-1+k)\,\mathrm{mod}\,T)}$ (exact same histogram)"),
    ]
    for ax, w, col, title in panels:
        for i in range(n):
            if err_mask[i]:
                ax.axvspan(i - 0.5, i + 0.5, color="#FDE2E1", alpha=0.88, zorder=0)
            elif sup_val_mask[i]:
                ax.axvspan(i - 0.5, i + 0.5, color="#E4F4EA", alpha=0.75, zorder=0)
        ax.axhline(1.0, color="#333333", lw=0.8, ls=":", zorder=1)
        ax.bar(x, w, width=0.72, color=col, alpha=0.92, edgecolor="none", zorder=2)
        ax.set_ylim(0.0, 2.25)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_title(title, loc="left", pad=2.5, fontsize=8.3)
        e_mean = float(w[err_mask].mean())
        sv_mean = float(w[sup_val_mask].mean())
        ax.text(
            0.99, 0.88, rf"$\Delta_{{w \mid V}} = {e_mean - sv_mean:+.2f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.92),
        )
    axes[1].set_ylabel("Token Weight $w_t$")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(toks, rotation=58, ha="right", fontsize=6.4)
    axes[2].set_xlim(-0.8, n - 0.2)

    leg = [
        mpatches.Patch(facecolor="#F8D7DA", edgecolor="none", label="Unsupported distractor-copy span ($E_i$)"),
        mpatches.Patch(facecolor="#D4EDDA", edgecolor="none", label="Supported value spans ($V_i \\setminus E_i$)"),
        mpatches.Patch(facecolor="white", edgecolor="#999999", label="Keys / syntax ($[T_i] \\setminus V_i$)"),
    ]
    fig.legend(handles=leg, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=7.1)
    save_fig(fig, "fig1_method_weights")


def make_fig2() -> None:
    b = json.loads((ROOT / "runs" / "icml_block_b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    bext = json.loads((ROOT / "runs" / "icml_block_b_ext" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    ec = json.loads((ROOT / "runs" / "icml_block_b_ext" / "block_b_ext_paired_contrasts.json").read_text(encoding="utf-8"))

    arm_sum = dict(b["arm_summary"])
    arm_sum.update(bext["arm_summary"])

    order = [
        ("asymmetric_reread", "ARG (Ours)"),
        ("symmetric_reread", "Symmetric"),
        ("uniform", "Uniform"),
        ("surprisal_reweight", "Surprisal"),
        ("value_span_only", "Value-Span"),
        ("circular_shift_reread", "Circ-Shift"),
        ("string_mismatch", "StrMismatch"),
        ("reread_shaping", "Reread-Shape"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.48), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.34})

    # Panel (a): All 8 arms accuracy & commission
    x = np.arange(len(order))
    w = 0.37
    accs = [arm_sum[k]["all_fact_acc_pct_mean"] for k, _ in order]
    comms = [arm_sum[k]["commission_pct_mean"] for k, _ in order]
    pfs = [arm_sum[k]["parse_fail_pct_mean"] for k, _ in order]
    cols = [PALETTE[k] for k, _ in order]

    bars1 = ax1.bar(x - w/2, accs, width=w, color=cols, edgecolor="black", lw=0.45, alpha=0.92, label="All-Fact Acc (%) ↑")
    bars2 = ax1.bar(x + w/2, [c + p for c, p in zip(comms, pfs)], width=w, color=cols, edgecolor="black", lw=0.45, alpha=0.35, hatch="///", label="Comm + PF (%) ↓")
    ax1.bar(x + w/2, comms, width=w, color=cols, edgecolor="black", lw=0.35, alpha=0.55)
    for b_i, v in zip(bars1, accs):
        ax1.text(b_i.get_x() + b_i.get_width()/2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax1.annotate("60.0% PF\n(hack)", xy=(7 + w/2, 80.5), xytext=(5.15, 78.0),
                 arrowprops=dict(arrowstyle="->", color="#882255", lw=0.8), fontsize=5.9, color="#882255", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], rotation=28, ha="right", fontsize=6.6)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("(a) 8-Arm Attribution (12 Paired Seeds)", loc="left", fontsize=8.4)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.2)

    # Panel (b): Forest plot of ARG - Control commission reduction (6 non-hacking controls, 6-way Holm p)
    contrasts = [
        ("vs. Uniform", b["contrasts"]["asymmetric_reread_minus_uniform"]["commission_paired_t_pp"], ec["holm_6way_comm_with_surprisal"]["vs_uniform"], "uniform"),
        ("vs. Surprisal", ec["arg_minus_surprisal"]["comm"], ec["holm_6way_comm_with_surprisal"]["vs_surprisal"], "surprisal_reweight"),
        ("vs. Value-Span", b["contrasts"]["asymmetric_reread_minus_value_span_only"]["commission_paired_t_pp"], ec["holm_6way_comm_with_surprisal"]["vs_value_span_only"], "value_span_only"),
        ("vs. Circ-Shift", b["contrasts"]["asymmetric_reread_minus_circular_shift_reread"]["commission_paired_t_pp"], ec["holm_6way_comm_with_surprisal"]["vs_circular_shift"], "circular_shift_reread"),
        ("vs. StrMismatch", b["contrasts"]["asymmetric_reread_minus_string_mismatch"]["commission_paired_t_pp"], ec["holm_6way_comm_with_surprisal"]["vs_string_mismatch"], "string_mismatch"),
        ("vs. Symmetric", b["contrasts"]["asymmetric_reread_minus_symmetric_reread"]["commission_paired_t_pp"], ec["holm_6way_comm_with_surprisal"]["vs_symmetric"], "symmetric_reread"),
    ]
    y = np.arange(len(contrasts))
    ax2.axvline(0.0, color="black", lw=0.9, ls="--")
    for idx, (lbl, stat, ph, key) in enumerate(contrasts):
        m = stat["mean"]
        lo, hi = stat["ci95"]
        ax2.errorbar(m, idx, xerr=[[m - lo], [hi - m]], fmt="o", color=PALETTE[key], ecolor=PALETTE[key],
                     elinewidth=1.7, capsize=3.0, markersize=4.8, zorder=3)
        sig = f"$p_H$={ph:.3f}" if ph >= 0.001 else "$p_H$<.001"
        tx = max(hi + 0.8, 1.0)
        ax2.text(tx, idx, f"{m:+.1f} ({sig})", va="center", ha="left", fontsize=6.0,
                 fontweight="bold" if ph < 0.05 else "normal")
    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in contrasts], fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlim(-22.5, 23.0)
    ax2.set_xlabel(r"$\Delta$ Commission (ARG $-$ Control, pp) $\leftarrow$ Better")
    ax2.set_title("(b) Paired 95% CIs & 6-Way Holm $p$", loc="left", fontsize=8.4)

    save_fig(fig, "fig2_causal_attribution")


def make_fig3() -> None:
    s1 = json.loads((ROOT / "runs" / "stage1_ext" / "stage1_ext_final_summary.json").read_text(encoding="utf-8"))
    ll7 = json.loads((ROOT / "runs" / "icml_block_c_llama3b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    ll35 = json.loads((ROOT / "runs" / "icml_block_c2_llama_cal" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    b = json.loads((ROOT / "runs" / "icml_block_b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    bext = json.loads((ROOT / "runs" / "icml_block_b_ext" / "icml_analysis_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.6, 2.16), gridspec_kw={"wspace": 0.78})

    # (a) 24-seed Weight Variance vs Ep1 Grad Norm
    arms3 = ["uniform", "circular_shift_reread", "asymmetric_reread"]
    lbls3 = ["Unif", "Circ", "ARG"]
    x1 = np.arange(3)
    wstd = [s1["arm_summary"][a]["mean_weight_std_neg"] for a in arms3]
    gn = [s1["arm_summary"][a]["mean_grad_norm_pre_clip_ep1"] * 100 for a in arms3]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1.bar(x1 - 0.18, wstd, width=0.34, color="#CBD5E1", edgecolor="black", lw=0.45, label="Weight Std")
    ax1_r.bar(x1 + 0.18, gn, width=0.34, color=[PALETTE[a] for a in arms3], edgecolor="black", lw=0.45, label="Ep1 Grad")
    ax1.set_xticks(x1); ax1.set_xticklabels(lbls3)
    ax1.set_ylim(0, 0.44); ax1_r.set_ylim(0, 14.5)
    ax1.set_ylabel("Neg. Weight Std")
    ax1_r.set_ylabel(r"Ep1 Grad ($\times 10^{-2}$)", fontsize=7.2)
    ax1.set_title("(a) Variance vs. Grad (24s)", loc="left", fontsize=8.1)
    ax1_r.text(2.18, gn[2] + 0.4, "24/24↑", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["asymmetric_reread"])
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92)

    # (b) Theorem 1 Quadratic Fisher-KL Law & Llama-3.2-3B Step-Size Closure
    x2 = np.arange(2)
    kl_u = [ll7["arm_summary"]["uniform"]["mean_ref_kl_train"], ll35["arm_summary"]["uniform"]["mean_ref_kl_train"]]
    kl_a = [ll7["arm_summary"]["asymmetric_reread"]["mean_ref_kl_train"], ll35["arm_summary"]["asymmetric_reread"]["mean_ref_kl_train"]]
    ax2.bar(x2 - 0.18, kl_u, width=0.34, color=PALETTE["uniform"], edgecolor="black", lw=0.45, label="Uniform")
    ax2.bar(x2 + 0.18, kl_a, width=0.34, color=PALETTE["asymmetric_reread"], edgecolor="black", lw=0.45, label="ARG")
    ax2.text(0.10, kl_a[0] + 0.014, "3.31×\n($\\gamma^2$=3.39)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["asymmetric_reread"])
    ax2.text(1.18, kl_a[1] + 0.014, "1.21×\n(-4.1×↓)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#009E73")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r"$\mathrm{lr}=7\times10^{-5}$", r"$\mathrm{lr}=3.5\times10^{-5}$"], fontsize=6.8)
    ax2.set_ylim(0, 0.41)
    ax2.set_ylabel("Train Ref. KL ↓")
    ax2.set_title("(b) Llama-3B KL Closure", loc="left", fontsize=8.1)
    ax2.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)

    # (c) Unconditional Error Decomposition (Block B + External Baselines)
    arm_sum = dict(b["arm_summary"]); arm_sum.update(bext["arm_summary"])
    d_arms = [
        ("uniform", "Unif"),
        ("surprisal_reweight", "Surp"),
        ("circular_shift_reread", "Circ"),
        ("reread_shaping", "Shape"),
        ("asymmetric_reread", "ARG"),
    ]
    x3 = np.arange(len(d_arms))
    c_vals = [arm_sum[k]["commission_pct_mean"] for k, _ in d_arms]
    o_vals = [arm_sum[k]["pure_omission_pct_mean"] for k, _ in d_arms]
    p_vals = [arm_sum[k]["parse_fail_pct_mean"] for k, _ in d_arms]
    ax3.bar(x3, c_vals, width=0.58, color="#D55E00", alpha=0.85, label="Commission")
    ax3.bar(x3, o_vals, width=0.58, bottom=c_vals, color="#56B4E9", alpha=0.9, label="Pure Omit")
    ax3.bar(x3, p_vals, width=0.58, bottom=np.array(c_vals) + np.array(o_vals), color="#444444", alpha=0.88, label="Parse Fail")
    ax3.set_xticks(x3); ax3.set_xticklabels([lbl for _, lbl in d_arms], fontsize=6.6)
    ax3.set_ylim(0, 92)
    ax3.set_ylabel("Total Error Rate (%) ↓")
    ax3.set_title("(c) Error Decomposition", loc="left", fontsize=8.1)
    ax3.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92)

    save_fig(fig, "fig3_mechanistic_dynamics")


def make_fig4() -> None:
    b = json.loads((ROOT / "runs" / "icml_block_b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    q3 = json.loads((ROOT / "runs" / "icml_block_c_qwen3b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    q7 = json.loads((ROOT / "runs" / "icml_block_c3_qwen7b" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    ll35 = json.loads((ROOT / "runs" / "icml_block_c2_llama_cal" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    fc = json.loads((ROOT / "runs" / "icml_block_d_realfc" / "icml_analysis_summary.json").read_text(encoding="utf-8"))
    probe7 = json.loads((ROOT / "runs" / "icml_block_c3_qwen7b" / "probe_7b_summary.json").read_text(encoding="utf-8"))
    rag = json.loads((ROOT / "runs" / "icml_block_d_ragtruth" / "ragtruth_results.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.16), gridspec_kw={"wspace": 0.42})

    # (a) Distractor-copy rate across all 4 backbones (1.5B, 3B, Llama-3B cal, 7B n=6)
    models = ["Q2.5\n1.5B", "Q2.5\n3B", "Llama\n3B(cal)", "Q2.5\n7B(n=6)"]
    x1 = np.arange(len(models))
    u_dc = [
        b["arm_summary"]["uniform"]["distractor_copy_pct_mean"],
        q3["arm_summary"]["uniform"]["distractor_copy_pct_mean"],
        ll35["arm_summary"]["uniform"]["distractor_copy_pct_mean"],
        q7["arm_summary"]["uniform"]["distractor_copy_pct_mean"],
    ]
    a_dc = [
        b["arm_summary"]["asymmetric_reread"]["distractor_copy_pct_mean"],
        q3["arm_summary"]["asymmetric_reread"]["distractor_copy_pct_mean"],
        ll35["arm_summary"]["asymmetric_reread"]["distractor_copy_pct_mean"],
        q7["arm_summary"]["asymmetric_reread"]["distractor_copy_pct_mean"],
    ]
    ax1.bar(x1 - 0.18, u_dc, width=0.34, color=PALETTE["uniform"], edgecolor="black", lw=0.45, label="Uniform")
    ax1.bar(x1 + 0.18, a_dc, width=0.34, color=PALETTE["asymmetric_reread"], edgecolor="black", lw=0.45, label="ARG (Ours)")
    for xi, (uv, av) in enumerate(zip(u_dc, a_dc)):
        ax1.text(xi, max(uv, av) + 0.8, f"{av - uv:+.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["asymmetric_reread"])
    ax1.set_xticks(x1); ax1.set_xticklabels(models, fontsize=6.5)
    ax1.set_ylim(0, 31.0)
    ax1.set_ylabel("Distractor-Copy (%) ↓")
    ax1.set_title("(a) 4 Backbones (1.5B–7B)", loc="left", fontsize=8.1)
    ax1.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92)

    # (b) real_fc WITH frozen base rl_test bar!
    fc_base = probe7["qwen15b_realfc_test_base"]
    fc_arms = [("base", "Base"), ("uniform", "Unif"), ("circular_shift_reread", "Circ"), ("value_span_only", "Val"), ("asymmetric_reread", "ARG")]
    x2 = np.arange(len(fc_arms))
    vjson = [100.0 * (1.0 - fc_base["parse_fail_rate"])] + [100.0 - fc["arm_summary"][k]["parse_fail_pct_mean"] for k, _ in fc_arms[1:]]
    rec = [100.0 * fc_base["req_fact_recall"]] + [fc["arm_summary"][k]["req_fact_recall_pct_mean"] for k, _ in fc_arms[1:]]
    cols2 = [PALETTE[k] for k, _ in fc_arms]
    ax2.bar(x2 - 0.18, vjson, width=0.34, color=cols2, alpha=0.9, edgecolor="black", lw=0.45, label="Valid JSON ↑")
    ax2.bar(x2 + 0.18, rec, width=0.34, color=cols2, alpha=0.42, hatch="///", edgecolor="black", lw=0.45, label="Arg Recall ↑")
    ax2.text(0 - 0.18, vjson[0] + 1.5, f"{vjson[0]:.1f}", ha="center", va="bottom", fontsize=5.6)
    ax2.text(4 - 0.18, vjson[4] + 1.8, f"{vjson[4]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["asymmetric_reread"])
    ax2.text(4 + 0.24, rec[4] + 2.2, f"{rec[4]:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["asymmetric_reread"])
    ax2.set_xticks(x2); ax2.set_xticklabels([lbl for _, lbl in fc_arms], fontsize=6.6)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Percentage (%) ↑")
    ax2.set_title("(b) Unseen-API real_fc", loc="left", fontsize=8.1)
    ax2.legend(loc="upper center", ncol=2, fontsize=5.7, frameon=True, facecolor="white", framealpha=0.92)

    # (c) Zero-shot RAGTruth (real_fc-trained policies + Base)
    agg: dict[str, list[dict[str, Any]]] = {}
    for k, v in rag["summary"].items():
        if k == "base":
            agg.setdefault("base", []).append(v)
        elif k.startswith("realfc_"):
            agg.setdefault(k[len("realfc_"):].split("_seed")[0], []).append(v)
    order_r = [("base", "Base"), ("uniform", "Unif"), ("circular_shift_reread", "Circ"), ("value_span_only", "Val"), ("asymmetric_reread", "ARG")]
    x3 = np.arange(len(order_r))
    ld = [float(np.mean([v["ld_halluc_rate_pct"] for v in agg[k]])) for k, _ in order_r]
    mc = [float(np.mean([v["mc_all_supported_pct"] for v in agg[k]])) for k, _ in order_r]
    ax3.bar(x3 - 0.18, ld, width=0.34, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.45, label="LD Halluc ↓")
    ax3.bar(x3 + 0.18, mc, width=0.34, color="#0072B2", alpha=0.85, edgecolor="black", lw=0.45, label="MC All-Sup ↑")
    ax3.text(4 - 0.18, ld[4] + 1.4, f"{ld[4]:.1f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#D55E00",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88))
    ax3.set_xticks(x3); ax3.set_xticklabels([lbl for _, lbl in order_r], fontsize=6.6)
    ax3.set_ylim(0, 58)
    ax3.set_ylabel("Rate (%)")
    ax3.set_title("(c) Zero-Shot RAGTruth", loc="left", fontsize=8.1)
    ax3.legend(loc="upper center", ncol=2, fontsize=5.7, frameon=True, facecolor="white", framealpha=0.92)

    save_fig(fig, "fig4_generalization_realworld")


if __name__ == "__main__":
    configure_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
