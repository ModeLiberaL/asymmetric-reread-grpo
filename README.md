# Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, theoretical verification scripts, and verified experimental summaries for **Asymmetric-Reread-GRPO (ARG)** — a parameter-free token-level credit redistribution rule for grounded reinforcement learning with verifiable rewards (RLVR).

**Author:** Jinyuan Zhang (Hubei University) · `jinyuanzhang@stu.hubu.edu.cn`

---

## Method Overview

In grounded generation tasks (tool-log reporting, function calling, retrieval-grounded summarization), failed RLVR rollouts frequently contain *mixed content*: a single unsupported value or distractor-row copy invalidates an otherwise accurate response. Standard GRPO/Dr.GRPO broadcasts one scalar negative advantage uniformly across every token, penalizing supported facts and valid syntax alongside the error span.

**Asymmetric-Reread-GRPO (ARG)** redistributes the existing sequence-level advantage under an online access model consuming binary validity, scalar reward, and frozen tagger scores, adding zero trainable RL parameters, zero generated verifier tokens, and zero human span labels:

1. **Frozen single-pass reread span tagger:** A frozen LM backbone (same model or a smaller shared-tokenizer backbone, e.g., `Qwen2.5-1.5B` supervising `Qwen2.5-7B`) with a linear token head scores the concatenated single forward pass $[x \,\|\, y_i \,\|\, \texttt{"\textbackslash nReread:\textbackslash n"} \,\|\, y_i]$ aligned 1-to-1 with raw completion token IDs, producing per-token unsupported probabilities $p_{it} \in [0, 1]$. Offline fitting uses deterministic corruptions and verifier alignment on a source-disjoint `tagger_fit` split.
2. **Outcome and syntax-validity gating:** Positives ($A_i > 0$), homogeneous groups ($A_i = 0$), and parse failures ($\mathsf{valid}(y_i) = 0$) receive strictly uniform weights $w_{it} \equiv 1$ and bypass the tagger.
3. **Parameter-free centered credit:** On syntactically valid mixed-group failures ($A_i < 0$),
   $$w_{it} = 1 + p_{it} - \bar{p}_i, \qquad \bar{p}_i = \frac{1}{T_i}\sum_{s=1}^{T_i} p_{is}, \qquad a_{it} = A_i w_{it}.$$
   This guarantees exact sequence-credit conservation ($\sum_t a_{it} = T_i A_i$), strict tight bounds $w_{it} \in [1/T_i, 2 - 1/T_i] \subset (0, 2)$, flat-score invariance ($p_{it} \equiv c \Rightarrow w_{it} \equiv 1$), exact weight-gap identities against controls, an exact epoch-1 surrogate gradient decomposition, conditional circular-shift bias-variance bounds, and the local second-order Fisher-KL step-size ratio.

---

## Key Verified Results

Across **316 isolated RLVR runs** yielding **121,824 verifier-replayed structured predictions** (zero verification mismatches, equal GPU wall-clock budgets billing synchronized online tagging time) plus **6,000 external detector-scored `RAGTruth` responses**:

| Study | Backbone / Benchmark | ARG (Ours) | Uniform Dr.GRPO | Circular-Shift | Value-Span-Only | Online Tag Overhead |
|---|---|---:|---:|---:|---:|---:|
| **Block B (Preregistered 6-Arm, 12 seeds)** | `Qwen2.5-1.5B` / `toollog` ($n{=}4$) | **75.29%** acc / **18.83%** comm | 67.88% / 27.42% | 66.98% / 29.94% | 67.44% / 29.60% | 1.39% |
| **Stage 1-Ext ($\beta{=}0$, ungated, 24 seeds)** | `Qwen2.5-1.5B` / `toollog` ($n{=}4$) | **76.34%** acc / **18.55%** comm | 73.35% / 21.99% | 72.90% / 23.48% | — | 2.46% |
| **Block C1 (Scale-Up, 8 seeds)** | `Qwen2.5-3B` / `toollog` ($n{=}4$) | **63.28%** acc / **30.84%** comm | 63.06% / 32.94% | 58.91% / 36.81% | 59.91% / 35.56% | 1.37% |
| **Block C3 (7B + 1.5B Tag, 6 seeds)** | `Qwen2.5-7B` / `toollog` ($n{=}6$) | 81.04% acc / **5.00%** distr | **83.50%** / 5.38% | 80.88% / 5.58% | 82.38% / 5.04% | **0.36%** |
| **Block C2 ($\mathrm{lr}{=}7{\times}10^{-5}$, 8 seeds)** | `Llama-3.2-3B` / `toollog` ($n{=}4$) | 75.47% acc / 22.56% comm | **77.97%** / **20.84%** | 75.09% / 23.22% | 73.56% / 24.88% | 2.30% |
| **Block C2-Cal ($\mathrm{lr}{=}3.5{\times}10^{-5}$, 8 seeds)** | `Llama-3.2-3B` / `toollog` ($n{=}4$) | **71.56%** acc / **24.75%** comm / **17.19%** distr | 71.19% / 25.41% / 20.16% | — | — | 2.32% |
| **Block D1 (Schema-omitted `real_fc`, 8 seeds)** | `Qwen2.5-1.5B` / `real_fc` (Base 4.67%) | **6.91%** perm acc / **32.82%** rec / 66.63% comm | 6.23% / 30.01% / **61.96%** | 6.08% / 30.88% / 65.17% | 6.66% / 30.46% / 63.13% | **0.22%** |

- **Preregistered 6-arm Block B + Cross-block 2-arm Block B-Ext (96 L4 runs, 38,400 predictions):** Against `Uniform`, ARG raises accuracy by $+7.42$ pp ($[+2.42, +12.42]$, 9/12 seeds, $p_{\mathrm{H}}^{(5)} = 0.0391$) and reduces unconditional commission on **12/12 paired seeds** by $-8.58$ pp ($[-12.59, -4.58]$, $p_{\mathrm{H}}^{(5)} = 0.0024$; 6-way $p_{\mathrm{H}}^{(6)} = 0.0029$) with `0/48` seed-by-domain collapses ($<50\%$, vs. `6/48` on `Uniform`), while reducing commission against `Circular-Shift` ($-11.10$ pp, $p_{\mathrm{H}}^{(5)} = 0.0039$), `Value-Span-Only` ($-10.77$ pp, $p_{\mathrm{H}}^{(5)} = 0.0137$), `StringMismatch` ($-13.31$ pp, $p_{\mathrm{H}}^{(5)} = 0.0132$), and cross-block `Surprisal-Reweight` ($-9.13$ pp, $p_{\mathrm{H}}^{(6)} = 0.0303$; acc $+7.50$ pp $[-0.22, +15.22]$, $p = 0.0586$). Under the tested `Reread-Shaping` rule ($r'_i = r_i - \bar{p}_i$ on valid failures), reward inversion triggers `60.04%` parse failures (`19.40%` acc; `ARG − Shaping` $+55.90$ pp acc, $-59.46$ pp `Comm or PF`). Relative to `Symmetric-Reread`, accuracy ($+3.19$ pp, $p = 0.367$) and commission ($-2.60$ pp, $6/12$ lower, $p_{\mathrm{H}}^{(5)} = 0.420$) are inconclusive while ARG lowers cross-seed SD by $44.6\%$ (`7.04` vs. `12.70` pp), avoids collapses (`0/48` vs. `7/48`), and cuts tagging time $2.25\times$ (`1.39%` vs. `3.13%`).
- **Cross-size feasibility (`Qwen2.5-7B` + frozen `1.5B` tagger, Block C3):** Fits on a single 24 GiB L4 (`19.54 GiB` vs. `16.66 GiB`, $+2.88$ GiB) at `0.36%` active tagging time; paired accuracy/commission contrasts against `Uniform` are inconclusive (`-2.46 pp [-8.03, +3.11]` acc, `-0.38 pp [-1.01, +0.26]` distractor copy) under near-ceiling reward and `1.5B n=4 -> 7B n=6` tagger transfer (`0.6887` known-val AUROC).
- **`Llama-3.2-3B` across two learning rates (Blocks C2 & C2-Cal):** Paired contrasts against `Uniform` cross zero at both rates (`-2.50 pp [-9.66, +4.66]` at `7e-5`; `+0.38 pp [-6.44, +7.19]` at `3.5e-5` across separately executed blocks with distinct heads/probes and Transformers `5.24.0` vs. `5.24.1`).
- **Audited `real_fc` note (Block D1):** All 1,436 cached prompts in `runs/icml_block_a2/real_fc_splits.json` contained an empty `<tools>` block due to a regex matching a template tag, and the permissive verifier accepted bare JSON objects (`4,927/8,224` bare objects passed parsing, incl. `418` successes; under the strict `<tool_call>...</tool_call>` wrapper, valid format is `14.30%` ARG, `10.21%` Uniform, `19.70%` Circular-Shift, `9.34%` Value-Span-Only, with strict exact accuracy `1.46%`, `1.07%`, `1.95%`, `1.07%`). The schema extraction bug is fixed in `src/c01_real_fc.py` (`REAL_FC_SCHEMA_VERSION = "v2_nonempty_tools"`); pass `--allow-legacy-cache` only when inspecting archived Block D1 outputs.
- **Zero-shot `RAGTruth` (Block D2, 6,000 external detector-scored responses):** Zero heuristic refusal flags (`93.8–96.2` vs. `95.8` base words; `1,868/6,000` truncated before EOS; `459/6,000` exceeded MiniCheck's 8-fragment cap), with `real_fc`-ARG achieving `36.67%` `LettuceDetect` (`5.83%` on `Summary`; `-2.08 pp [-5.14, +0.83]` vs. base) and `toollog`-`Value-Span-Only` leading `MiniCheck` checked-fragment support (`43.47%`).

---

## Repository Structure

```text
.
├── runs/                          # Locked protocols and verified summary JSONs (316 runs)
│   ├── stage1_ext/                # 24-seed unregularized diagnostic summary
│   ├── icml_block_a1/             # L4 calibration pilot + 1.5B Gate 0 prep
│   ├── icml_block_a2/             # 3B / Llama / real_fc Gate 0 preps & splits
│   ├── icml_block_b/              # 6-arm 12-seed main attribution summary
│   ├── icml_block_b_ext/          # Cross-block external baselines (Surprisal-Reweight, Reread-Shaping)
│   ├── icml_block_c_qwen3b/       # Qwen2.5-3B scale-up summary
│   ├── icml_block_c_llama3b/      # Llama-3.2-3B cross-family summary (lr=7e-5)
│   ├── icml_block_c2_llama_cal/   # Llama-3.2-3B low-LR summary (lr=3.5e-5)
│   ├── icml_block_c3_qwen7b/      # Qwen2.5-7B + cross-size 1.5B tagger & frozen base probes
│   ├── icml_block_d_realfc/       # Archived schema-omitted real_fc summary
│   └── icml_block_d_ragtruth/     # Zero-shot RAGTruth dual-detector results
└── src/
    ├── c01_core.py                # Frozen reread tagger + Dr.GRPO / ARG / baseline trainers
    ├── c01_benchmark.py           # Four-way disjoint grounded tool-log suite (n=4, 6)
    ├── c01_real_fc.py             # Function-name-disjoint Hermes/Glaive benchmark (v2 schema-verified)
    ├── run_icml_arm.py            # Single isolated (arm, seed) RLVR runner (prep / run subcommands)
    ├── run_icml_shard.py          # Cyclic order-balanced multi-seed launcher
    ├── run_single_ext.py          # 24-seed diagnostic single-run entrypoint
    ├── run_stage1_ext_shard.py    # 24-seed diagnostic shard runner
    ├── run_gate0.py               # Pre-RL Gate 0 tagger calibration & diagnostics
    ├── eval_ragtruth_zeroshot.py  # External LettuceDetect + MiniCheck evaluation
    ├── analyze_icml_study.py      # Exact DP sign-flip & Holm-Bonferroni analysis
    ├── analyze_stage1_ext.py      # 24-seed diagnostic verification & analysis
    ├── dump_fig1_example.py       # Extract real mixed-failure rollout for Fig. 1
    ├── make_icml_figures.py       # Regenerate all 4 vector figures into figures/
    ├── tagger_delta.py            # Compact rank-16 tagger delta serialization
    └── verify_theory.py           # Numerical verification of Propositions 1-3 & Theorem 1
```

---

## Quick Verification (CPU-Only, ~5 Seconds)

Verify all theoretical identities and scope counterexamples (Propositions 1–3 and Theorem 1), test the `real_fc` verifier, and regenerate all four figures from the verified JSON summaries:

```bash
pip install numpy scipy matplotlib
python src/verify_theory.py
python src/c01_real_fc.py
python src/make_icml_figures.py
```

---

## Running RLVR Training & Evaluation (GPU)

Install full dependencies (`pip install -r requirements.txt`), then run Gate 0 tagger fitting (`prep`) and an isolated `(arm, seed)` training run (`run`):

```bash
# 1. Fit and freeze the single-pass reread tagger on source-disjoint tagger_fit (Gate 0)
python src/run_icml_arm.py prep \
  --benchmark toollog \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --tagger-ckpt runs/repro_1.5b/tagger \
  --probe-file runs/repro_1.5b/probe.json \
  --out-report runs/repro_1.5b/prep.json

# 2. Run one isolated RLVR arm
#    (asymmetric_reread | uniform | circular_shift_reread | value_span_only |
#     symmetric_reread | string_mismatch | surprisal_reweight | reread_shaping)
python src/run_icml_arm.py run \
  --study-name repro_1.5b \
  --benchmark toollog \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --tagger-ckpt runs/repro_1.5b/tagger \
  --probe-file runs/repro_1.5b/probe.json \
  --out-dir runs/repro_1.5b \
  --arm asymmetric_reread \
  --seed 30 \
  --wall-budget-sec 270 \
  --kl-beta 0.015 \
  --prompts-per-step 8 \
  --lr 7e-5 \
  --test-seed 503

# 3. Cross-size tagging example (Qwen2.5-7B policy supervised by frozen Qwen2.5-1.5B tagger on n=6)
python src/run_icml_arm.py run \
  --study-name repro_7b \
  --benchmark toollog \
  --model-id Qwen/Qwen2.5-7B-Instruct \
  --n-entries 6 \
  --tagger-ckpt runs/repro_1.5b/tagger \
  --probe-file runs/repro_7b/probe.json \
  --out-dir runs/repro_7b \
  --arm asymmetric_reread \
  --seed 70 \
  --wall-budget-sec 270 \
  --kl-beta 0.015 \
  --prompts-per-step 6 \
  --lr 3e-5 \
  --test-seed 503

# 4. Run paired statistical analysis across completed seeds
python src/analyze_icml_study.py --run-dir runs/repro_1.5b --benchmark toollog --test-seed 503
```

For fresh schema-grounded function calling, pass `--benchmark real_fc` (`src/c01_real_fc.py` builds `v2_nonempty_tools` connected-component splits from `NousResearch/hermes-function-calling-v1` with non-empty verified tool schemas). For zero-shot `RAGTruth` evaluation, run `src/eval_ragtruth_zeroshot.py`.

---

## Citation

```bibtex
@article{zhang2026arg,
  title={Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR},
  author={Zhang, Jinyuan},
  journal={arXiv preprint},
  year={2026}
}
```
