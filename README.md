# Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, theoretical verification scripts, and verified experimental summaries for **Asymmetric-Reread-GRPO (ARG)** — a zero-hyperparameter token-level credit assignment rule for grounded reinforcement learning with verifiable rewards (RLVR).

**Author:** Jinyuan Zhang (Hubei University) · `jinyuanzhang@stu.hubu.edu.cn`

---

## Method Overview

In grounded generation tasks (tool-log reporting, multi-argument API function calling, retrieval-augmented summarization), most RLVR failures are *mixed*: a single unsupported value or distractor-row copy invalidates an otherwise accurate multi-fact response. Standard GRPO/Dr.GRPO broadcasts the scalar negative advantage uniformly across every token, penalizing correctly grounded facts and syntax alongside the error span.

**Asymmetric-Reread-GRPO (ARG)** redistributes the existing sequence-level advantage with zero additional trainable parameters, zero generated verifier tokens, and zero tuning hyperparameters:

1. **Frozen single-pass reread span tagger:** A separate frozen LM backbone with a linear token head scores the concatenated single forward pass $[x \,\|\, y_i \,\|\, \texttt{"\textbackslash nReread:\textbackslash n"} \,\|\, y_i]$ aligned 1-to-1 with raw completion token IDs, producing per-token unsupported probabilities $p_{it} \in [0, 1]$.
2. **Outcome and syntax-validity gating:** Successful rollouts ($A_i > 0$), homogeneous groups ($A_i = 0$), and syntax/parse failures ($\mathsf{valid}(y_i) = 0$) receive strictly uniform weights $w_{it} \equiv 1$ and bypass the tagger.
3. **Zero-hyperparameter centered credit:** On syntactically valid mixed-group failures ($A_i < 0$),
   $$w_{it} = 1 + p_{it} - \bar{p}_i, \qquad \bar{p}_i = \frac{1}{T_i}\sum_{s=1}^{T_i} p_{is}, \qquad a_{it} = A_i w_{it}.$$
   This guarantees exact sequence-credit conservation ($\sum_t a_{it} = T_i A_i$), strict bounds $w_{it} \in [1/T_i, 2 - 1/T_i] \subset (0, 2)$, and smooth reduction to uniform Dr.GRPO on flat profiles ($p_{it} \equiv c \Rightarrow w_{it} \equiv 1$).

---

## Key Verified Results

Across **252 isolated RLVR runs** and **102,224 independently verified predictions** (zero verification mismatches, equal GPU wall-clock budgets billing every millisecond of online tagging):

| Study | Backbone / Benchmark | ARG (Ours) | Uniform Dr.GRPO | Circular-Shift | Value-Span-Only | Online Tag Overhead |
|---|---|---:|---:|---:|---:|---:|
| **Block B (6-Arm Main, 12 seeds)** | `Qwen2.5-1.5B` / `toollog` | **75.29%** acc / **18.83%** comm | 67.88% / 27.42% | 66.98% / 29.94% | 67.44% / 29.60% | 1.39% |
| **Stage 1-Ext ($\beta{=}0$, 24 seeds)** | `Qwen2.5-1.5B` / `toollog` | **76.34%** acc / **18.55%** comm | 73.35% / 21.99% | 72.90% / 23.48% | — | 2.46% |
| **Block C1 (Scale-Up, 8 seeds)** | `Qwen2.5-3B` / `toollog` | **63.28%** acc / **30.84%** comm | 63.06% / 32.94% | 58.91% / 36.81% | 59.91% / 35.56% | 1.37% |
| **Block C2 (Cross-Family, 8 seeds)** | `Llama-3.2-3B` / `toollog` | 75.47% acc / 22.56% comm | **77.97%** / **20.84%** | 75.09% / 23.22% | 73.56% / 24.88% | 2.30% |
| **Block D1 (Unseen APIs, 8 seeds)** | `Qwen2.5-1.5B` / `real_fc` | **6.91%** acc / **32.82%** rec / **76.65%** valid JSON | 6.23% / 30.01% / 70.57% | 6.08% / 30.88% / 73.30% | 6.66% / 30.46% / 72.67% | 0.22% |

- In **Block B**, ARG reduces commission on **12/12 paired seeds** vs. `Uniform` ($-8.58$ pp, $p_{\mathrm{Holm}} = 0.0024$) and beats `Circular-Shift` ($-11.10$ pp, $p_{\mathrm{Holm}} = 0.0039$), `Value-Span-Only` ($-10.77$ pp, $p_{\mathrm{Holm}} = 0.0137$), and `StringMismatch` ($-13.31$ pp, $p_{\mathrm{Holm}} = 0.0132$) with zero domain collapses, while cutting cross-seed SD by 45% and tagging cost by $2.25\times$ relative to `Symmetric-Reread`.
- On **Block D2** (zero-shot `RAGTruth`, 6,000 responses scored by external `LettuceDetect` and `MiniCheck`), all policies maintain 0.00% refusal and full response length, with `real_fc`-ARG achieving the lowest overall `LettuceDetect` hallucination rate (`36.67%` vs. `38.75%` base; `5.83%` on `Summary`).

---

## Repository Structure

```text
.
├── runs/                          # Locked protocols and verified summary JSONs
│   ├── stage1_ext/                # 24-seed unregularized diagnostic summary
│   ├── icml_block_a1/             # L4 calibration pilot + 1.5B Gate 0 prep
│   ├── icml_block_a2/             # 3B / Llama / real_fc Gate 0 preps & splits
│   ├── icml_block_b/              # 6-arm 12-seed main attribution summary
│   ├── icml_block_c_qwen3b/       # Qwen2.5-3B scale-up summary
│   ├── icml_block_c_llama3b/      # Llama-3.2-3B cross-family summary
│   ├── icml_block_d_realfc/       # Unseen-API real function calling summary
│   └── icml_block_d_ragtruth/     # Zero-shot RAGTruth dual-detector results
└── src/
    ├── c01_core.py                # Frozen reread tagger + Dr.GRPO / ARG trainer
    ├── c01_benchmark.py           # Four-way disjoint grounded tool-log suite
    ├── c01_real_fc.py             # Function-name-disjoint Hermes/Glaive benchmark
    ├── run_icml_arm.py            # Single isolated (arm, seed) RLVR runner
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
    └── verify_theory.py           # Automated verification of Prop. 1, Thm. 1, Prop. 2
```

---

## Quick Verification (CPU-Only, ~5 Seconds)

Verify all theoretical identities and regenerate all four figures from the verified JSON summaries:

```bash
pip install numpy scipy matplotlib
python src/verify_theory.py
python src/make_icml_figures.py
```

---

## Running RLVR Training & Evaluation (GPU)

Install full dependencies (`pip install -r requirements.txt`), then run Gate 0 tagger fitting and an isolated `(arm, seed)` training run:

```bash
# 1. Fit and freeze the single-pass reread tagger on source-disjoint tagger_fit (Gate 0)
python src/run_icml_arm.py \
  --mode prep \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --benchmark toollog \
  --out_dir runs/repro_1.5b

# 2. Run one isolated RLVR arm (asymmetric_reread | uniform | circular_shift_reread | value_span_only | symmetric_reread | string_mismatch)
python src/run_icml_arm.py \
  --mode train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --benchmark toollog \
  --arm asymmetric_reread \
  --seed 30 \
  --budget_sec 270 \
  --kl_beta 0.015 \
  --batch_prompts 8 \
  --lr 7e-5 \
  --eval_seed 503 \
  --out_dir runs/repro_1.5b

# 3. Run paired statistical analysis across completed seeds
python src/analyze_icml_study.py --run_dir runs/repro_1.5b --benchmark toollog --eval_seed 503
```

For real-world unseen-API function calling, pass `--benchmark real_fc` (splits are constructed deterministically via connected components of API names from `NousResearch/hermes-function-calling-v1`). For zero-shot `RAGTruth` evaluation, run `src/eval_ragtruth_zeroshot.py`.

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
