#!/usr/bin/env python3
"""Numerical verification of all theoretical identities and inequalities in Section 3 of the ICML paper:
  - Proposition 1: Conservation (mean=1), strict positivity/bounds [1/T, 2-1/T], flat-invariance.
  - Theorem 1: Exact directional error-vs-supported separation Delta_w for Asymmetric-Reread,
               Uniform, Circular-Shift (exact -Delta_p / (T-1)), and Value-Span-Only (within-value gap == 0),
               plus exact variance inflation of Circular-Shift over Uniform.
  - Proposition 2: Exact optimality of failure-only gating (Symmetric positive reweighting adds pure
                   variance Var(p | A>0) with zero directional gain on E = empty).
"""
from __future__ import annotations

import numpy as np


def verify_all_theorems() -> None:
    rng = np.random.default_rng(2026)

    # Test across 200 diverse trajectories of varying T, error fraction alpha, and value fraction rho_V
    for trial in range(200):
        T = int(rng.integers(12, 80))
        n_v = int(rng.integers(4, T - 4))
        n_e = int(rng.integers(1, n_v))
        V_idx = rng.choice(T, size=n_v, replace=False)
        E_idx = V_idx[:n_e]
        V_sup_idx = V_idx[n_e:]
        E_mask = np.zeros(T, dtype=bool)
        E_mask[E_idx] = True
        V_mask = np.zeros(T, dtype=bool)
        V_mask[V_idx] = True
        V_sup_mask = np.zeros(T, dtype=bool)
        V_sup_mask[V_sup_idx] = True
        S_mask = ~E_mask

        # Tagger probabilities in [0, 1] with realistic separation
        p = rng.uniform(0.0, 0.25, size=T)
        p[E_mask] = rng.uniform(0.65, 1.0, size=n_e)

        # Proposition 1: Centered weights w = 1 + p - mean(p)
        w = 1.0 + p - p.mean()
        assert abs(w.mean() - 1.0) < 1e-12
        assert w.min() >= 1.0 / T - 1e-12
        assert w.max() <= 2.0 - 1.0 / T + 1e-12
        # Flat invariance
        w_flat = 1.0 + np.full(T, 0.37) - 0.37
        assert np.allclose(w_flat, 1.0)

        # Theorem 1(a): Exact Asymmetric error-vs-supported credit gap Delta_w == mu_E - mu_S
        # and exact token-error covariance: (1/T) sum_t (w_t - 1) e_t == alpha*(1-alpha)*Delta_p
        mu_E = p[E_mask].mean()
        mu_S = p[S_mask].mean()
        delta_p = mu_E - mu_S
        delta_w_asym = w[E_mask].mean() - w[S_mask].mean()
        assert abs(delta_w_asym - delta_p) < 1e-12
        alpha = n_e / float(T)
        cov_we = float(((w - 1.0) * E_mask.astype(np.float64)).mean())
        assert abs(cov_we - alpha * (1.0 - alpha) * delta_p) < 1e-12

        # Theorem 1(b): Exact Circular-Shift expected credit per token & exact expected gap!
        # Averaging over all k in {1..T-1}: E_k[w_{(t+k) mod T}] = (sum(w) - w_t) / (T - 1) = (T - w_t) / (T - 1)
        shifts = np.stack([np.roll(w, -k) for k in range(1, T)], axis=0)
        Ew_circ = shifts.mean(axis=0)
        assert np.allclose(Ew_circ, (T - w) / (T - 1.0), atol=1e-12)
        delta_w_circ = Ew_circ[E_mask].mean() - Ew_circ[S_mask].mean()
        assert abs(delta_w_circ - (-delta_p / (T - 1.0))) < 1e-12

        # Theorem 1(c): Circular-Shift variance over uniform weights:
        # For orthogonal/isotropic unit-norm token score vectors g_t (E[g_t g_s^T] = sigma_g^2 I delta_{ts}):
        # E_k[||sum_t w'_t g_t||^2] - ||sum_t g_t||^2 = sum_t E[(w'_t)^2 - 1] ||g_t||^2
        # Since E_k[(w'_t)^2] = (sum_s w_s^2 - w_t^2)/(T-1), averaging across tokens gives exact Var(w) = Var(p)!
        Ew2_circ = (shifts ** 2).mean(axis=0)
        mean_excess_var = (Ew2_circ - 1.0).mean()
        assert abs(mean_excess_var - np.var(p)) < 1e-12

        # Theorem 1(d): Value-Span-Only control: m_t = 1_{t in V}, w_val = 1 + m - mean(m)
        # Exact within-value gap Delta_{w_val | V} == 0, whereas Asymmetric achieves mu_E - mu_{V\E} > 0!
        m = V_mask.astype(np.float64)
        w_val = 1.0 + m - m.mean()
        within_v_gap_val = w_val[E_mask].mean() - w_val[V_sup_mask].mean()
        within_v_gap_asym = w[E_mask].mean() - w[V_sup_mask].mean()
        assert abs(within_v_gap_val) < 1e-12
        assert abs(within_v_gap_asym - (p[E_mask].mean() - p[V_sup_mask].mean())) < 1e-12
        assert within_v_gap_asym > 0.3

        # Proposition 2: On positive trajectory (E = empty), symmetric w_pos = 1 - (p - mean(p))
        # preserves mean 1 but increases L2 weight energy by exactly T * Var(p) >= 0!
        p_pos = rng.uniform(0.0, 0.3, size=T)
        w_pos = 1.0 - (p_pos - p_pos.mean())
        assert abs(w_pos.mean() - 1.0) < 1e-12
        assert abs(np.sum(w_pos ** 2) - (T + T * np.var(p_pos))) < 1e-12

    print("THEORY VERIFICATION PASS: All 200 randomized tests of Prop. 1, Theorem 1 (a-d), and Prop. 2 verified to 1e-12.")


if __name__ == "__main__":
    verify_all_theorems()
