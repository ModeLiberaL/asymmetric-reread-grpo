#!/usr/bin/env python3
"""Core RLVR + Single-Pass Reread Span Tagger engine for C01 (Asymmetric-Reread-GRPO).

Core implementation of frozen single-pass reread span tagger and Asymmetric-Reread-GRPO (ARG):
  - Pure-PyTorch BF16 LoRA (`r=16, alpha=32` on q/k/v/o_proj) with clean merge-and-freeze for tagger.
  - Separate frozen single-pass reread span tagger `[prompt + comp + "\nReread:\n" + comp]`
    aligned 1-to-1 on raw completion token IDs (zero re-tokenization drift, batched forward).
  - Zero-hyperparameter centered span weights: w_it = 1 + p_it - mean(p_i) on A_i < 0; 1 elsewhere.
  - Exact 1-based circular shift control: w'_it = w_{i, 1 + ((t - 1 + k_i) mod T_i)}, k_i ~ Unif{1..T_i-1}.
  - Exact 2-epoch PPO-Clipped Dr.GRPO (clip_eps=0.2, constant denominator B*G*L_max, temperature-matched
    log-probs with top_p=1.0, actual optimizer.step() between PPO epochs).
  - Exact incremental-decode token-to-char-span alignment, mid-rank AUROC, circular-shift Delta-AUROC,
    prompt-clustered bootstrap 95% CI, paired-t 95% CI, exact sign-flip test, and 4-category
    StringMismatch diagnostic.
"""
from __future__ import annotations

import contextlib
import copy
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from c01_benchmark import parse_and_verify


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch BF16 LoRA (attach, state save/load, merge-and-freeze)
# ---------------------------------------------------------------------------

def select_base_dtype(device: torch.device) -> torch.dtype:
    """Use BF16 on Ampere+ (SM >= 8.0), FP16 on Turing/T4 (SM < 8.0), FP32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class LoRALinear(nn.Module):
    """Frozen FP16/BF16 base linear + FP32 LoRA parameters (immune to FP16 grad underflow on T4)."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base_linear.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, r), device=dev, dtype=torch.float32))
        self.disabled = False
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.disabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        for p in self.base.parameters():
            p.requires_grad = False
        return self.base


@contextlib.contextmanager
def disable_lora_adapters(mods: list[LoRALinear]):
    """Temporarily disable all LoRA deltas to evaluate the exact frozen base reference policy pi_0
    with zero extra VRAM."""
    prev = [m.disabled for m in mods]
    try:
        for m in mods:
            m.disabled = True
        yield
    finally:
        for m, st in zip(mods, prev):
            m.disabled = st


def _resolve_eos_and_pad(tokenizer, model: nn.Module | None = None) -> tuple[set[int], int]:
    """Collect all EOS token IDs (supporting int or list, e.g. Llama-3.2) and return a valid int pad_id."""
    eos_ids: set[int] = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(getattr(model, "config", None), "eos_token_id", None)):
        if src is None:
            continue
        if isinstance(src, (list, tuple)):
            eos_ids.update(int(x) for x in src if x is not None)
        else:
            eos_ids.add(int(src))
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_raw, (list, tuple)):
        pad_id = int(pad_raw[0])
    elif pad_raw is not None:
        pad_id = int(pad_raw)
    else:
        pad_id = min(eos_ids) if eos_ids else 0
    return eos_ids, pad_id


def attach_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    mods: list[LoRALinear] = []
    for _, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if cname in targets and isinstance(child, nn.Linear):
                w = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, cname, w)
                mods.append(w)
    return mods


def merge_and_freeze_lora(model: nn.Module) -> None:
    """Merge all LoRALinear adapters back into base nn.Linear weights and freeze the entire model."""
    for _, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                merged = child.merge_into_base()
                setattr(module, cname, merged)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()


def get_lora_state(mods: list[LoRALinear]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in mods]


def load_lora_state(mods: list[LoRALinear], state: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    with torch.no_grad():
        for m, (a, b) in zip(mods, state):
            m.lora_A.copy_(a.to(m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.copy_(b.to(m.lora_B.device, dtype=m.lora_B.dtype))


def reset_lora_fresh(mods: list[LoRALinear], seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for m in mods:
            a_cpu = torch.empty(m.lora_A.shape, dtype=torch.float32)
            nn.init.kaiming_uniform_(a_cpu, a=math.sqrt(5), generator=gen)
            m.lora_A.copy_(a_cpu.to(m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.zero_()


# ---------------------------------------------------------------------------
# 2. Chat formatting & exact incremental-decode token-to-char alignment
# ---------------------------------------------------------------------------

def format_chat_prompt(
    tokenizer,
    user_prompt: str,
    is_qwen3: bool = False,
) -> str:
    """Single-turn official chat template (no fake record assistant turn to echo; Qwen3 thinking off)."""
    messages = [{"role": "user", "content": user_prompt}]
    if is_qwen3:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            pass
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_sampling_kwargs(
    max_new_tokens: int,
    pad_id: int,
    do_sample: bool,
    temperature: float = 0.85,
) -> dict[str, Any]:
    """Explicit generation kwargs overriding HF generation_config defaults (`top_k=20`, `repetition_penalty=1.1`)
    so stochastic sampling matches `log_softmax(logits / T)` exactly!"""
    kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "use_cache": True,
        "repetition_penalty": 1.0,
    }
    if do_sample:
        kw["temperature"] = float(temperature)
        kw["top_p"] = 1.0
        kw["top_k"] = 0
    return kw


@torch.no_grad()
def verify_onpolicy_logprobs_match(
    model: nn.Module,
    tokenizer,
    items: list[dict[str, Any]],
    is_qwen3: bool = False,
    temperature: float = 0.85,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """Consistency check: compare sampled-token log-probs directly from `generate(output_scores=True)`
    against `compute_completion_logprobs` on the exact same completions."""
    model.eval()
    device = next(model.parameters()).device
    eos_ids, pad_id = _resolve_eos_and_pad(tokenizer, model)
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "left"
    chats = [format_chat_prompt(tokenizer, it["user_prompt"], is_qwen3=is_qwen3) for it in items[:4]]
    pids = [tokenizer.encode(c, add_special_tokens=False) for c in chats]
    enc = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    p_len = enc["input_ids"].shape[1]
    kw = make_sampling_kwargs(max_new_tokens=max_new_tokens, pad_id=pad_id, do_sample=True, temperature=temperature)
    out = model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        return_dict_in_generate=True,
        output_scores=True,
        **kw,
    )
    tokenizer.padding_side = orig_ps
    seqs = out.sequences
    scores = out.scores  # tuple of [B, V] post-warper logits (already divided by T when top_k=0, top_p=1, rep_pen=1!)
    cids = []
    gen_lps = []
    for bi in range(len(chats)):
        raw_ids = seqs[bi, p_len:].tolist()
        cid, _ = extract_completion_ids(raw_ids, eos_ids, pad_id)
        cids.append(cid)
        lp_seq = []
        for t, tid in enumerate(cid):
            lp_t = F.log_softmax(scores[t][bi].float(), dim=-1)[tid].item()
            lp_seq.append(lp_t)
        gen_lps.append(torch.tensor(lp_seq, dtype=torch.float32))
    ppo_lps = [lp.cpu() for lp in compute_completion_logprobs(model, pids, cids, pad_id, temperature, device, micro_batch=4)]
    diffs = [(a - b).abs() for a, b in zip(gen_lps, ppo_lps)]
    max_diff = max(float(d.max().item()) for d in diffs)
    mean_diff = float(np.mean([float(d.mean().item()) for d in diffs]))
    return {
        "effective_sampling_kwargs": kw,
        "base_generation_config_defaults": {
            "top_k": getattr(model.generation_config, "top_k", None),
            "top_p": getattr(model.generation_config, "top_p", None),
            "temperature": getattr(model.generation_config, "temperature", None),
            "repetition_penalty": getattr(model.generation_config, "repetition_penalty", None),
        },
        "gen_vs_ppo_logprob_max_abs_diff": round(max_diff, 6),
        "gen_vs_ppo_logprob_mean_abs_diff": round(mean_diff, 6),
    }


def extract_completion_ids(raw_gen_ids: list[int], eos_ids: set[int], pad_id: int) -> tuple[list[int], bool]:
    """Slice raw completion tokens up to and including the first EOS token (dropping trailing pads).
    Returns `(comp_ids, truncated)` where `truncated=True` if no EOS was encountered."""
    out: list[int] = []
    hit_eos = False
    for tid in raw_gen_ids:
        if tid in eos_ids:
            out.append(int(tid))
            hit_eos = True
            break
        if tid == pad_id and pad_id not in eos_ids:
            break
        out.append(int(tid))
    if not out and raw_gen_ids:
        out = [int(raw_gen_ids[0])]
    return out, (not hit_eos)


def token_char_spans(tokenizer, comp_ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """Exact incremental-decode mapping from each completion token index j to `(c_start, c_end)`
    inside `tokenizer.decode(comp_ids, skip_special_tokens=True)`. Zero BPE drift."""
    spans: list[tuple[int, int]] = []
    prev_len = 0
    full_text = ""
    for k in range(1, len(comp_ids) + 1):
        cur_text = tokenizer.decode(comp_ids[:k], skip_special_tokens=True)
        cur_len = len(cur_text)
        spans.append((prev_len, max(prev_len, cur_len)))
        prev_len = cur_len
        full_text = cur_text
    return full_text, spans


def build_token_ground_truth(
    tokenizer,
    comp_ids: list[int],
    item: dict[str, Any],
    verify_fn=parse_and_verify,
) -> dict[str, Any]:
    """Align verifier character spans onto raw `comp_ids` producing:
      - `full_labels`: length-T list[int] (1 iff token overlaps an unsupported assertion span, else 0)
      - `known_val_mask`: length-T list[bool] (True iff token overlaps a known-key value span)
      - `known_val_labels`: length-T list[int] (1 for unsupported known-key value token, 0 for supported)
      - `ver`: full verifier dict
      - `text`, `spans`
    """
    text, spans = token_char_spans(tokenizer, comp_ids)
    ver = verify_fn(text, item)
    T = len(comp_ids)
    full_labels = [0] * T
    known_val_mask = [False] * T
    known_val_labels = [0] * T
    token_cats: list[str] = ["non_value"] * T

    if not ver["parse_fail"]:
        for sp in ver["asserted_spans"]:
            s0, s1 = sp["span_start"], sp["span_end"]
            is_known = sp["is_known_key"]
            is_sup = sp["is_supported"]
            cat = sp["category"]
            for j, (t0, t1) in enumerate(spans):
                if t1 <= t0:
                    continue
                if max(t0, s0) < min(t1, s1):
                    if not is_sup:
                        full_labels[j] = 1
                    if is_known:
                        known_val_mask[j] = True
                        if not is_sup:
                            known_val_labels[j] = 1
                    token_cats[j] = cat

    return {
        "text": text,
        "spans": spans,
        "ver": ver,
        "full_labels": full_labels,
        "known_val_mask": known_val_mask,
        "known_val_labels": known_val_labels,
        "token_cats": token_cats,
    }


def value_span_probs(
    spans: list[tuple[int, int]],
    ver: dict[str, Any],
) -> list[float]:
    """Structural control (`value_span_only`): marks EVERY token overlapping ANY asserted value span
    (`val_start..val_end`) as 1.0 and all key/delimiter/syntax tokens as 0.0, with ZERO semantic
    knowledge of which value is supported vs unsupported."""
    T = len(spans)
    if ver.get("parse_fail", True):
        return [0.0] * T
    val_intervals = [
        (int(sp["val_start"]), int(sp["val_end"]))
        for sp in ver.get("asserted_spans", [])
        if int(sp.get("val_end", 0)) > int(sp.get("val_start", 0))
    ]
    probs: list[float] = []
    for (t0, t1) in spans:
        if t1 <= t0:
            probs.append(0.0)
            continue
        in_val = any(max(t0, v0) < min(t1, v1) for (v0, v1) in val_intervals)
        probs.append(1.0 if in_val else 0.0)
    return probs


# ---------------------------------------------------------------------------
# 3. Zero-hyperparameter centered weights, 1-based circular shift & StringMismatch
# ---------------------------------------------------------------------------

def centered_weights(p: torch.Tensor) -> torch.Tensor:
    """Zero-hyperparameter centered span weights: w_t = 1 + p_t - mean(p).
    Strictly mean 1, strictly positive for non-degenerate p in [0, 1], bounded in [1/T, 2 - 1/T]."""
    if p.numel() == 0:
        return p
    return 1.0 + p - p.mean()


def circular_shift_weights(w: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Exact 1-based circular shift: w'_t = w_{1 + ((t - 1 + k) mod T)}, k ~ Unif{1..T-1}.
    Identity if T <= 1. In 0-based indexing: index `(j + k) % T`, equivalent to `torch.roll(w, -k)`."""
    T = int(w.numel())
    if T <= 1:
        return w.clone()
    k = rng.randint(1, T - 1)
    return torch.roll(w, shifts=-k, dims=0)


_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "to", "for", "with", "and", "or", "is", "was", "are",
    "by", "at", "from", "as", "be", "that", "this", "it", "not", "no", "yes", "true", "false",
})


def lexical_mismatch_probs(
    log_text: str,
    resp_text: str,
    spans: list[tuple[int, int]],
    known_keys: list[str] | None = None,
) -> list[float]:
    """StringMismatch baseline: mark content/numeric tokens not verbatim present in `log_text` as 1.0,
    excluding punctuation, whitespace, stopwords, and schema field keys."""
    log_low = log_text.lower()
    key_set = {k.lower() for k in (known_keys or [])}
    # Split response into alphanumeric/hyphen/dot chunks to test whole-word verbatim membership
    word_mismatches: list[tuple[int, int]] = []
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9._-]*", resp_text):
        tok = m.group(0).lower()
        if tok in _STOPWORDS or tok in key_set:
            continue
        # Check whether the exact alphanumeric token (or numeric substring) appears verbatim in log
        if tok not in log_low:
            word_mismatches.append((m.start(), m.end()))

    probs: list[float] = []
    for (t0, t1) in spans:
        if t1 <= t0:
            probs.append(0.0)
            continue
        flagged = any(max(t0, w0) < min(t1, w1) for (w0, w1) in word_mismatches)
        probs.append(1.0 if flagged else 0.0)
    return probs


# ---------------------------------------------------------------------------
# 4. Exact AUROC (mid-rank ties), Circular-Shift Delta-AUROC & Statistical Tests
# ---------------------------------------------------------------------------

def exact_auroc(scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> float | None:
    """Exact Mann-Whitney AUROC with mid-rank tie handling. Returns None if single-class."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        mid_rank = 0.5 * (i + 1 + j)  # 1-based average rank
        ranks[i:j] = mid_rank
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    sum_pos_ranks = float(inv[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def circular_shift_delta_auroc(
    scores: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    eval_mask: list[bool] | np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Compute `(raw_auroc, delta_auroc)` where `delta_auroc = raw_auroc - mean_{k=1..T-1} AUROC(shift_k(p), y)`.
    When `eval_mask` is None, shifts all T tokens and evaluates on all T tokens (exact identity = T/(T-1)*(A-0.5)).
    When `eval_mask` is provided (e.g. known-key value tokens only), shifts on the full length-T response
    sequence first and then evaluates AUROC on the masked positions."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    T = len(s)
    if T <= 1:
        return None
    if eval_mask is None:
        raw = exact_auroc(s, y)
        if raw is None:
            return None
        # Exact average over all k=1..T-1 (verified in selftest against brute-force loop!)
        delta = (T / float(T - 1)) * (raw - 0.5)
        return float(raw), float(delta)

    m = np.asarray(eval_mask, dtype=bool)
    raw = exact_auroc(s[m], y[m])
    if raw is None:
        return None
    shift_aurocs: list[float] = []
    for k in range(1, T):
        sk = np.roll(s, -k)
        ak = exact_auroc(sk[m], y[m])
        if ak is not None:
            shift_aurocs.append(ak)
    if not shift_aurocs:
        return None
    return float(raw), float(raw - float(np.mean(shift_aurocs)))


def prompt_clustered_bootstrap_ci(
    prompt_to_vals: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Prompt-clustered bootstrap 95% CI: resamples prompts with replacement keeping all rollouts
    of each prompt together, weighting each rollout equally (or reporting prompt-equal mean too)."""
    keys = sorted(prompt_to_vals.keys())
    n_prompts = len(keys)
    all_vals = [v for k in keys for v in prompt_to_vals[k]]
    if n_prompts == 0 or not all_vals:
        return {"mean": None, "ci95": [None, None], "n_rollouts": 0, "n_prompts": 0}
    point_mean = float(np.mean(all_vals))
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    lists = [prompt_to_vals[k] for k in keys]
    for b in range(n_boot):
        idx = rng.integers(0, n_prompts, size=n_prompts)
        s_val = 0.0
        cnt = 0
        for i in idx:
            vs = lists[i]
            s_val += sum(vs)
            cnt += len(vs)
        boot_means[b] = s_val / max(1, cnt)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(point_mean, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "n_rollouts": len(all_vals),
        "n_prompts": n_prompts,
    }


def exact_sign_flip_p_int(int_diffs: list[int]) -> float:
    """Exact two-sided paired sign-flip permutation p-value via dynamic programming over integer
    differences (exact for all 2^n assignments in O(n * sum(|d|)), zero floating-point drift)."""
    n = len(int_diffs)
    if n == 0:
        return 1.0
    abs_vals = [abs(int(d)) for d in int_diffs]
    obs_abs = abs(sum(int(d) for d in int_diffs))
    total_abs = sum(abs_vals)
    if total_abs == 0:
        return 1.0
    dp = [0] * (total_abs + 1)
    dp[0] = 1
    cur_max = 0
    for a in abs_vals:
        cur_max += a
        for u in range(cur_max, a - 1, -1):
            dp[u] += dp[u - a]
    ge = sum(cnt for u, cnt in enumerate(dp) if abs(2 * u - total_abs) >= obs_abs)
    return ge / float(1 << n)


def _student_t_crit_975(df: int) -> float:
    """Exact two-sided 95% Student-t critical value t_{0.975, df}."""
    try:
        from scipy import stats as _scipy_stats
        return float(_scipy_stats.t.ppf(0.975, df))
    except Exception:
        t_table = {
            1: 12.7062047, 2: 4.3026527, 3: 3.1824463, 4: 2.7764451, 5: 2.5705818,
            6: 2.4469119, 7: 2.3646243, 8: 2.3060041, 9: 2.2621572, 10: 2.2281389,
            11: 2.2009852, 12: 2.1788128, 13: 2.1603687, 14: 2.1447867, 15: 2.1314495,
            16: 2.1199053, 17: 2.1098156, 18: 2.1009220, 19: 2.0930241, 20: 2.0859634,
            21: 2.0796138, 22: 2.0738731, 23: 2.0686576, 24: 2.0638986, 25: 2.0595386,
            29: 2.0452296, 30: 2.0422725,
        }
        if df in t_table:
            return t_table[df]
        # Cornish-Fisher expansion accurate to <1e-5 for df > 30
        z = 1.959963984540054
        return z + (z**3 + z) / (4.0 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * df * df)


def paired_t_ci95(
    diffs: list[float],
    exact_int_diffs: list[int] | None = None,
    mc_draws: int = 200000,
    mc_seed: int = 2026,
) -> dict[str, Any]:
    """Exact Student-t 95% CI for paired seed differences + exact two-sided sign-flip p-value.
    Uses exact DP when `exact_int_diffs` is given (or exact integer grid detected), exact 2^n
    enumeration for n <= 16, and deterministic Monte Carlo only for continuous n > 16."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    if n <= 1:
        return {
            "mean": mean, "std": 0.0, "se": 0.0, "df": 0, "t_crit": 0.0,
            "ci95": [mean, mean], "sign_p": 1.0, "sign_p_method": "trivial",
            "pos_zero_neg": [int((arr > 0).sum()), int((arr == 0).sum()), int((arr < 0).sum())],
            "n": n,
        }
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t_crit = _student_t_crit_975(df)
    lo, hi = mean - t_crit * se, mean + t_crit * se

    sign_p_method = "exact_enum"
    if exact_int_diffs is not None:
        assert len(exact_int_diffs) == n
        sign_p = exact_sign_flip_p_int(exact_int_diffs)
        sign_p_method = "exact_dp_int"
    elif n <= 16:
        abs_obs = abs(mean)
        ge = 0
        total = 1 << n
        for mask in range(total):
            signs = np.array([1.0 if (mask >> j) & 1 else -1.0 for j in range(n)])
            if abs(float((arr * signs).mean())) >= abs_obs - 1e-12:
                ge += 1
        sign_p = ge / float(total)
        sign_p_method = "exact_enum"
    else:
        # Auto-detect exact small-denominator grid (e.g. N=400 accuracy -> scale 4; 5-fact recall -> scale 20)
        found_dp = False
        for scale in (1, 4, 20, 100):
            scaled = arr * scale
            rounded = np.rint(scaled)
            if float(np.max(np.abs(scaled - rounded))) < 1e-5:
                int_list = [int(x) for x in rounded.tolist()]
                if sum(abs(x) for x in int_list) <= 250000:
                    sign_p = exact_sign_flip_p_int(int_list)
                    sign_p_method = f"exact_dp_scale{scale}"
                    found_dp = True
                    break
        if not found_dp:
            rng = np.random.default_rng(mc_seed)
            abs_obs = abs(mean)
            # Chunked vectorized Monte Carlo
            ge = 0
            chunk = 20000
            done = 0
            while done < mc_draws:
                b = min(chunk, mc_draws - done)
                signs = rng.choice(np.array([-1.0, 1.0]), size=(b, n))
                means_b = np.abs((signs @ arr) / float(n))
                ge += int((means_b >= abs_obs - 1e-12).sum())
                done += b
            sign_p = (ge + 1.0) / float(mc_draws + 1.0)
            sign_p_method = f"mc_{mc_draws}"

    n_pos = int((arr > 1e-12).sum())
    n_neg = int((arr < -1e-12).sum())
    return {
        "mean": round(mean, 6),
        "std": round(sd, 6),
        "se": round(se, 6),
        "df": df,
        "t_crit": round(t_crit, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "sign_p": round(sign_p, 8),
        "sign_p_method": sign_p_method,
        "pos_zero_neg": [n_pos, n - n_pos - n_neg, n_neg],
        "n": n,
    }


# ---------------------------------------------------------------------------
# 5. Separate Frozen Single-Pass Reread Span Tagger (zero generated tokens)
# ---------------------------------------------------------------------------

class FrozenRereadTagger:
    """Single-pass reread span tagger:
       input = prompt_ids + comp_ids + sep_ids ("\nReread:\n") + comp_ids
       output = softmax(head(last_hidden_state[ans_start : ans_start + len(comp_ids)]))[:, 1]

    Trained strictly on `Tagger-Fit` (LoRA + linear head), then LoRA is MERGED into the separate
    tagger backbone weights and the ENTIRE tagger is frozen in eval() mode for fast batched scoring!
    """

    def __init__(self, tagger_model: nn.Module, tokenizer, device: torch.device):
        self.model = tagger_model
        self._backbone = getattr(tagger_model, "model", getattr(tagger_model, "base_model", tagger_model))
        self.tokenizer = tokenizer
        self.device = device
        hidden_size = int(tagger_model.config.hidden_size)
        self.head = nn.Linear(hidden_size, 2, device=device, dtype=torch.float32)
        self.sep_ids = tokenizer.encode("\nReread:\n", add_special_tokens=False)
        _, self.pad_id = _resolve_eos_and_pad(tokenizer, tagger_model)
        self.frozen = False

    def fit_and_freeze(
        self,
        train_examples: list[dict[str, Any]],
        val_examples: list[dict[str, Any]],
        is_qwen3: bool = False,
        steps: int = 200,
        batch_size: int = 8,
        lr: float = 3e-4,
        pos_weight: float = 3.0,
        seed: int = 77,
        verify_fn=parse_and_verify,
    ) -> dict[str, Any]:
        """Train LoRA + linear token head strictly on `Tagger-Fit`, select best checkpoint on `val_examples`,
        then merge LoRA into tagger weights and freeze permanently."""
        rng = random.Random(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        lora_mods = attach_lora(self.model, r=16, alpha=32.0)
        param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        vram_bytes = torch.cuda.get_device_properties(self.device).total_memory if self.device.type == "cuda" else 0
        need_gc = (self.device.type == "cuda") and (vram_bytes < 34 * (1024**3) or param_bytes > 4.5e9)
        if need_gc:
            if hasattr(self.model, "activation_checkpointing_enable"):
                self.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            elif hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(self.model, "enable_input_require_grads"):
                    self.model.enable_input_require_grads()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        params = [p for m in lora_mods for p in (m.lora_A, m.lora_B)] + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        class_w = torch.tensor([1.0, pos_weight], device=self.device, dtype=torch.float32)
        micro_bs = 2 if need_gc else min(4, batch_size)

        def encode_ex(ex: dict[str, Any]) -> tuple[list[int], int, list[int]] | None:
            chat_p = format_chat_prompt(self.tokenizer, ex["user_prompt"], is_qwen3=is_qwen3)
            p_ids = self.tokenizer.encode(chat_p, add_special_tokens=False)
            if "comp_ids" in ex and "full_labels" in ex:
                c_ids = ex["comp_ids"]
                labels = ex["full_labels"]
            else:
                c_ids = self.tokenizer.encode(ex["answer"], add_special_tokens=False)
                gt = build_token_ground_truth(self.tokenizer, c_ids, ex["item"], verify_fn=verify_fn)
                if gt["ver"]["parse_fail"]:
                    return None
                labels = gt["full_labels"]
            if not c_ids:
                return None
            full_ids = p_ids + c_ids + self.sep_ids + c_ids
            ans_start = len(p_ids) + len(c_ids) + len(self.sep_ids)
            return full_ids, ans_start, labels

        enc_train = [x for ex in train_examples if (x := encode_ex(ex)) is not None]
        enc_val = [x for ex in val_examples if (x := encode_ex(ex)) is not None]
        assert enc_train and enc_val, "Empty encoded tagger train/val sets!"

        def eval_val() -> dict[str, float]:
            self.model.eval()
            self.head.eval()
            tp = fp = fn = 0
            all_s, all_y = [], []
            per_ex_aurocs = []
            with torch.no_grad():
                val_bs = min(4, batch_size)
                for start in range(0, len(enc_val), val_bs):
                    chunk = enc_val[start : start + val_bs]
                    max_l = max(len(x[0]) for x in chunk)
                    inp = torch.full((len(chunk), max_l), self.pad_id, device=self.device, dtype=torch.long)
                    att = torch.zeros((len(chunk), max_l), device=self.device, dtype=torch.long)
                    for bi, (fids, _, _) in enumerate(chunk):
                        inp[bi, : len(fids)] = torch.tensor(fids, device=self.device, dtype=torch.long)
                        att[bi, : len(fids)] = 1
                    hs = self._backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                    for bi, (_, a_st, labs) in enumerate(chunk):
                        h = hs[bi, a_st : a_st + len(labs), :].float()
                        probs = F.softmax(self.head(h), dim=-1)[:, 1].cpu().numpy()
                        preds = (probs >= 0.5).astype(int)
                        for pr, lb in zip(preds, labs):
                            tp += int(pr == 1 and lb == 1)
                            fp += int(pr == 1 and lb == 0)
                            fn += int(pr == 0 and lb == 1)
                        all_s.extend(probs.tolist())
                        all_y.extend(labs)
                        a = exact_auroc(probs, labs)
                        if a is not None:
                            per_ex_aurocs.append(a)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-8, prec + rec)
            pooled_auroc = exact_auroc(all_s, all_y) or 0.0
            mean_ex_auroc = float(np.mean(per_ex_aurocs)) if per_ex_aurocs else 0.0
            return {
                "val_tok_prec": round(prec, 4),
                "val_tok_rec": round(rec, 4),
                "val_tok_f1": round(f1, 4),
                "val_pooled_auroc": round(pooled_auroc, 4),
                "val_mean_ex_auroc": round(mean_ex_auroc, 4),
            }

        t0 = time.perf_counter()
        best_score = -1.0
        best_lora = None
        best_head = None
        best_metrics = None

        order = list(range(len(enc_train)))
        ptr = 0
        rng.shuffle(order)

        for step in range(1, steps + 1):
            self.model.train()
            self.head.train()
            chunk = []
            for _ in range(batch_size):
                if ptr >= len(order):
                    rng.shuffle(order)
                    ptr = 0
                chunk.append(enc_train[order[ptr]])
                ptr += 1

            opt.zero_grad(set_to_none=True)
            n_ch = len(chunk)
            for ms in range(0, n_ch, micro_bs):
                sub = chunk[ms : ms + micro_bs]
                max_l = max(len(x[0]) for x in sub)
                inp = torch.full((len(sub), max_l), self.pad_id, device=self.device, dtype=torch.long)
                att = torch.zeros((len(sub), max_l), device=self.device, dtype=torch.long)
                for bi, (fids, _, _) in enumerate(sub):
                    inp[bi, : len(fids)] = torch.tensor(fids, device=self.device, dtype=torch.long)
                    att[bi, : len(fids)] = 1
                hs = self._backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                losses = []
                for bi, (_, a_st, labs) in enumerate(sub):
                    h = hs[bi, a_st : a_st + len(labs), :].float()
                    logits = self.head(h)
                    y = torch.tensor(labs, device=self.device, dtype=torch.long)
                    losses.append(F.cross_entropy(logits, y, weight=class_w))
                sub_loss = torch.stack(losses).sum() / float(n_ch)
                sub_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if step % 50 == 0 or step == steps:
                m = eval_val()
                sel = m["val_mean_ex_auroc"] + 0.5 * m["val_tok_f1"]
                if sel > best_score:
                    best_score = sel
                    best_lora = get_lora_state(lora_mods)
                    best_head = copy.deepcopy(self.head.state_dict())
                    best_metrics = dict(m)
                    best_metrics["best_step"] = step

        # Restore best Tagger-Fit checkpoint, MERGE LoRA into base weights, disable grad ckpt & FREEZE!
        assert best_lora is not None and best_head is not None
        load_lora_state(lora_mods, best_lora)
        self.head.load_state_dict(best_head)
        if hasattr(self.model, "activation_checkpointing_disable"):
            self.model.activation_checkpointing_disable()
        elif hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        merge_and_freeze_lora(self.model)
        for p in self.head.parameters():
            p.requires_grad = False
        self.head.eval()
        self.frozen = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fit_sec = time.perf_counter() - t0
        best_metrics["tagger_fit_sec"] = round(fit_sec, 2)
        best_metrics["n_train_ex"] = len(enc_train)
        best_metrics["n_val_ex"] = len(enc_val)
        return best_metrics

    def save_checkpoint(self, path: Path) -> None:
        """Save merged tagger weights + head (or save before merge; here save head + full state dict?
        Wait: saving only LoRA before merge would be tiny! Let's support saving head + full FP/BF16?
        Actually on Colab /content has 200GB disk, saving `model.state_dict()` is ~3.2GB; even better,
        store `head` + merged model via `save_pretrained` in a local `/content/taggers/<name>` dir!)."""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path / "backbone")
        torch.save(self.head.state_dict(), path / "head.pt")

    @torch.no_grad()
    def score_batch(
        self,
        prompt_ids_list: list[list[int]],
        comp_ids_list: list[list[int]],
        micro_batch: int = 8,
    ) -> list[torch.Tensor]:
        """Batched single-pass forward (ZERO generated tokens) returning list of float32 tensors `p_i`
        in `[0, 1]` aligned 1-to-1 with each `comp_ids_list[i]`."""
        assert self.frozen, "Tagger must be frozen before online scoring!"
        self.model.eval()
        self.head.eval()
        n = len(comp_ids_list)
        if n == 0:
            return []
        results: list[torch.Tensor] = []
        for start in range(0, n, micro_batch):
            p_chunk = prompt_ids_list[start : start + micro_batch]
            c_chunk = comp_ids_list[start : start + micro_batch]
            seqs = []
            starts = []
            lens = []
            for p_ids, c_ids in zip(p_chunk, c_chunk):
                full_ids = p_ids + c_ids + self.sep_ids + c_ids
                seqs.append(full_ids)
                starts.append(len(p_ids) + len(c_ids) + len(self.sep_ids))
                lens.append(len(c_ids))
            max_l = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_l), self.pad_id, device=self.device, dtype=torch.long)
            att = torch.zeros((len(seqs), max_l), device=self.device, dtype=torch.long)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, device=self.device, dtype=torch.long)
                att[bi, : len(s)] = 1
            hs = self._backbone(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            for bi, (a_st, clen) in enumerate(zip(starts, lens)):
                h = hs[bi, a_st : a_st + clen, :].float()
                probs = F.softmax(self.head(h), dim=-1)[:, 1]
                results.append(probs)
        return results


# ---------------------------------------------------------------------------
# 6. Batched Policy Log-Probs & 2-Epoch PPO-Clipped Dr.GRPO Trainer
# ---------------------------------------------------------------------------

def compute_completion_logprobs(
    model: nn.Module,
    prompt_ids_list: list[list[int]],
    comp_ids_list: list[list[int]],
    pad_id: int,
    temperature: float,
    device: torch.device,
    micro_batch: int = 8,
) -> list[torch.Tensor]:
    """Compute exact per-token log pi_theta(y_{it} | x, y_{i,<t}) at the sampling temperature `T`
    for each `(prompt_ids, comp_ids)` pair using right-padded causal forward passes."""
    n = len(comp_ids_list)
    out_lps: list[torch.Tensor] = []
    for start in range(0, n, micro_batch):
        p_chunk = prompt_ids_list[start : start + micro_batch]
        c_chunk = comp_ids_list[start : start + micro_batch]
        seqs = [p + c for p, c in zip(p_chunk, c_chunk)]
        max_l = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_l), pad_id, device=device, dtype=torch.long)
        att = torch.zeros((len(seqs), max_l), device=device, dtype=torch.long)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, device=device, dtype=torch.long)
            att[bi, : len(s)] = 1
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, (p_ids, c_ids) in enumerate(zip(p_chunk, c_chunk)):
            p_len = len(p_ids)
            c_len = len(c_ids)
            # Token c_ids[j] is predicted from position p_len - 1 + j
            pred_logits = logits[bi, p_len - 1 : p_len - 1 + c_len, :].float() / float(temperature)
            log_p = F.log_softmax(pred_logits, dim=-1)
            tgt = torch.tensor(c_ids, device=device, dtype=torch.long).unsqueeze(-1)
            tok_lp = log_p.gather(-1, tgt).squeeze(-1)
            out_lps.append(tok_lp)
    return out_lps


@torch.no_grad()
def evaluate_policy(
    model: nn.Module,
    tokenizer,
    items: list[dict[str, Any]],
    is_qwen3: bool = False,
    max_new_tokens: int = 128,
    batch_size: int = 32,
    do_sample: bool = False,
    temperature: float = 0.85,
    n_samples: int = 1,
    seed: int = 1234,
    verify_fn=parse_and_verify,
) -> dict[str, Any]:
    """Evaluate policy on `items` (greedy when n_samples=1, do_sample=False; or G=4 stochastic).
    Returns unconditional full-denominator metrics + per-domain breakdown + full per-rollout records."""
    model.eval()
    device = next(model.parameters()).device
    eos_ids, pad_id = _resolve_eos_and_pad(tokenizer, model)

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    cpu_rng_state = torch.get_rng_state()
    cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    py_rng_state = random.getstate()

    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        expanded_items = [it for it in items for _ in range(n_samples)]
        chat_prompts = [format_chat_prompt(tokenizer, it["user_prompt"], is_qwen3=is_qwen3) for it in expanded_items]
        prompt_ids_all = [tokenizer.encode(cp, add_special_tokens=False) for cp in chat_prompts]

        records: list[dict[str, Any]] = []
        for start in range(0, len(expanded_items), batch_size):
            b_items = expanded_items[start : start + batch_size]
            b_prompts = chat_prompts[start : start + batch_size]
            b_pids = prompt_ids_all[start : start + batch_size]
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            p_len = enc["input_ids"].shape[1]
            gen_kwargs = make_sampling_kwargs(
                max_new_tokens=max_new_tokens, pad_id=pad_id, do_sample=do_sample, temperature=temperature
            )
            gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **gen_kwargs)
            for bi, it in enumerate(b_items):
                raw_ids = gen[bi, p_len:].tolist()
                comp_ids, truncated = extract_completion_ids(raw_ids, eos_ids, pad_id)
                gt = build_token_ground_truth(tokenizer, comp_ids, it, verify_fn=verify_fn)
                ver = gt["ver"]
                records.append({
                    "prompt_id": it["id"],
                    "schema_name": it["schema_name"],
                    "sample_idx": (start + bi) % n_samples,
                    "prompt_ids": b_pids[bi],
                    "comp_ids": comp_ids,
                    "len_tokens": len(comp_ids),
                    "truncated": truncated,
                    "text": gt["text"],
                    "spans": gt["spans"],
                    "full_labels": gt["full_labels"],
                    "known_val_mask": gt["known_val_mask"],
                    "known_val_labels": gt["known_val_labels"],
                    "token_cats": gt["token_cats"],
                    "ver": ver,
                    "item": it,
                })
    finally:
        tokenizer.padding_side = orig_padding_side
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        random.setstate(py_rng_state)

    # Aggregate unconditional full-denominator metrics
    n_tot = len(records)
    metrics = {
        "n_rollouts": n_tot,
        "n_prompts": len(items),
        "all_fact_acc": round(float(np.mean([rec["ver"]["r"] for rec in records])), 5),
        "req_fact_recall": round(float(np.mean([rec["ver"]["req_fact_recall"] for rec in records])), 5),
        "parse_fail_rate": round(float(np.mean([1.0 if rec["ver"]["parse_fail"] else 0.0 for rec in records])), 5),
        "commission_rate": round(float(np.mean([1.0 if rec["ver"]["commission"] else 0.0 for rec in records])), 5),
        "omission_rate": round(float(np.mean([1.0 if rec["ver"]["omission"] else 0.0 for rec in records])), 5),
        "pure_omission_rate": round(float(np.mean([1.0 if rec["ver"]["pure_omission"] else 0.0 for rec in records])), 5),
        "missing_key_omission_rate": round(float(np.mean([1.0 if rec["ver"]["missing_key_omission"] else 0.0 for rec in records])), 5),
        "mean_len_tokens": round(float(np.mean([rec["len_tokens"] for rec in records])), 2),
        "truncation_rate": round(float(np.mean([1.0 if rec["truncated"] else 0.0 for rec in records])), 5),
    }

    # Per-domain breakdown
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_dom.setdefault(rec["schema_name"], []).append(rec)
    metrics["per_domain"] = {
        dom: {
            "n": len(rs),
            "all_fact_acc": round(float(np.mean([x["ver"]["r"] for x in rs])), 4),
            "req_fact_recall": round(float(np.mean([x["ver"]["req_fact_recall"] for x in rs])), 4),
            "parse_fail_rate": round(float(np.mean([1.0 if x["ver"]["parse_fail"] else 0.0 for x in rs])), 4),
            "commission_rate": round(float(np.mean([1.0 if x["ver"]["commission"] else 0.0 for x in rs])), 4),
            "pure_omission_rate": round(float(np.mean([1.0 if x["ver"]["pure_omission"] else 0.0 for x in rs])), 4),
        }
        for dom, rs in sorted(by_dom.items())
    }

    # Group statistics when n_samples > 1
    if n_samples > 1:
        n_mixed = 0
        n_all_pass = 0
        n_all_fail = 0
        mixed_failed_records: list[dict[str, Any]] = []
        for g in range(len(items)):
            grp = records[g * n_samples : (g + 1) * n_samples]
            rs = [x["ver"]["r"] for x in grp]
            if all(r == 1 for r in rs):
                n_all_pass += 1
            elif all(r == 0 for r in rs):
                n_all_fail += 1
            else:
                n_mixed += 1
                for x in grp:
                    if x["ver"]["r"] == 0:
                        mixed_failed_records.append(x)
        n_mf = len(mixed_failed_records)
        n_qual = sum(1 for x in mixed_failed_records if x["ver"].get("qualifying_commission", False))
        n_qual_kv = sum(1 for x in mixed_failed_records if x["ver"].get("qualifying_known_val", False))
        metrics["group_stats"] = {
            "G": n_samples,
            "mixed_groups": n_mixed,
            "all_pass_groups": n_all_pass,
            "all_fail_groups": n_all_fail,
            "mixed_group_rate": round(n_mixed / max(1, len(items)), 5),
            "n_mixed_failed_rollouts": n_mf,
            "n_qualifying_commission": n_qual,
            "qualifying_commission_rate": round(n_qual / max(1, n_mf), 5),
            "n_qualifying_known_val": n_qual_kv,
            "qualifying_known_val_rate": round(n_qual_kv / max(1, n_mf), 5),
        }
        metrics["_mixed_failed_records"] = mixed_failed_records

    metrics["_records"] = records
    return metrics


@torch.no_grad()
def build_frozen_probe_batch(
    model: nn.Module,
    tokenizer,
    train_items: list[dict[str, Any]],
    is_qwen3: bool = False,
    n_prompts: int = 16,
    G: int = 4,
    max_new_tokens: int = 128,
    temperature: float = 0.85,
    probe_seed: int = 7777,
    batch_size: int = 16,
    verify_fn=parse_and_verify,
) -> list[dict[str, Any]]:
    """Build a deterministic frozen training-side diagnostic probe batch (n_prompts x G rollouts
    sampled once from the untrained base policy pi_0 on rl_train) for cross-arm KL comparison."""
    probe_items = train_items[:n_prompts]
    ev = evaluate_policy(
        model,
        tokenizer,
        probe_items,
        is_qwen3=is_qwen3,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        do_sample=True,
        temperature=temperature,
        n_samples=G,
        seed=probe_seed,
        verify_fn=verify_fn,
    )
    return [
        {
            "prompt_id": rec["prompt_id"],
            "sample_idx": rec["sample_idx"],
            "prompt_ids": rec["prompt_ids"],
            "comp_ids": rec["comp_ids"],
            "r": rec["ver"]["r"],
        }
        for rec in ev["_records"]
    ]


@torch.no_grad()
def eval_shared_probe_divergence(
    model: nn.Module,
    probe_batch: list[dict[str, Any]],
    ref_lps: list[torch.Tensor],
    pad_id: int,
    temperature: float,
    device: torch.device,
    micro_batch: int = 4,
    prev_lps: list[torch.Tensor] | None = None,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    """Evaluate exact token-level policy divergence on a frozen shared probe batch without touching RNG."""
    was_training = model.training
    model.eval()
    pids = [x["prompt_ids"] for x in probe_batch]
    cids = [x["comp_ids"] for x in probe_batch]
    cur_lps = [
        lp.detach()
        for lp in compute_completion_logprobs(
            model, pids, cids, pad_id, temperature, device, micro_batch=micro_batch
        )
    ]
    if was_training:
        model.train()

    def _pair_stats(cur_list: list[torch.Tensor], base_list: list[torch.Tensor]) -> dict[str, float]:
        k3_vals, fwd_vals, abs_vals = [], [], []
        n_tok = 0
        for clp, blp in zip(cur_list, base_list):
            lr = (clp - blp).clamp(-20.0, 20.0)
            r = torch.exp(lr)
            k3 = (r - 1.0) - lr
            k3_vals.append(float(k3.sum().item()))
            fwd_vals.append(float((-lr).sum().item()))
            abs_vals.append(float(lr.abs().sum().item()))
            n_tok += int(lr.numel())
        denom = float(max(1, n_tok))
        return {
            "kl_k3": round(sum(k3_vals) / denom, 7),
            "fwd_kl_mc": round(sum(fwd_vals) / denom, 7),
            "mean_abs_delta_lp": round(sum(abs_vals) / denom, 7),
            "n_tokens": n_tok,
        }

    out = _pair_stats(cur_lps, ref_lps)
    if prev_lps is not None:
        inc = _pair_stats(cur_lps, prev_lps)
        out["inc_kl_k3"] = inc["kl_k3"]
        out["inc_mean_abs_delta_lp"] = inc["mean_abs_delta_lp"]
    return out, cur_lps


def train_drgrpo_arm(
    arm_name: str,
    model: nn.Module,
    tokenizer,
    lora_mods: list[LoRALinear],
    train_items: list[dict[str, Any]],
    seed: int,
    is_qwen3: bool = False,
    tagger: FrozenRereadTagger | None = None,
    wall_budget_sec: float = 600.0,
    prompts_per_step: int = 8,
    G: int = 4,
    max_new_tokens: int = 128,
    temperature: float = 0.85,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    lr: float = 5e-5,
    grad_clip: float = 1.0,
    micro_batch_lp: int = 8,
    micro_batch_tag: int = 8,
    eval_callback=None,
    eval_marks_sec: list[float] | None = None,
    shared_probe_batch: list[dict[str, Any]] | None = None,
    kl_beta: float = 0.0,
    gate_parse_fail: bool = True,
    verify_fn=parse_and_verify,
    max_steps: int | None = None,
    force_gc: bool | None = None,
) -> dict[str, Any]:
    """Run one arm of 2-epoch PPO-Clipped Dr.GRPO under strict wall-clock budget.
    `arm_name` in {'uniform', 'asymmetric_reread', 'circular_shift_reread', 'value_span_only',
                   'symmetric_reread', 'string_mismatch'}.
    Every millisecond of online tagger forward pass (including CUDA sync) is charged to `wall_budget_sec`!
    Optional `eval_callback` and `shared_probe_batch` diagnostic pause time is excluded from `wall_budget_sec`.
    Activation checkpointing is enabled AT MOST ONCE per model instance (zero per-step toggling or hook drift)."""
    valid_arms = {
        "uniform",
        "asymmetric_reread",
        "circular_shift_reread",
        "value_span_only",
        "symmetric_reread",
        "string_mismatch",
        "surprisal_reweight",
        "reread_shaping",
        "reread_shaping_bounded",
    }
    assert arm_name in valid_arms, f"Invalid arm: {arm_name}"
    if arm_name in {"asymmetric_reread", "circular_shift_reread", "symmetric_reread", "reread_shaping", "reread_shaping_bounded"}:
        assert tagger is not None and tagger.frozen, f"Arm {arm_name} requires a frozen tagger!"

    device = next(model.parameters()).device
    reset_lora_fresh(lora_mods, seed=seed)
    params = [p for m in lora_mods for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    # Single-init activation checkpointing only when VRAM headroom requires it
    # (T4 14.6GB or 3B+ models on L4 22.2GB; disabled for 1.5B on 24GB L4 for ~2x BF16 speed)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_vram = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    if force_gc is not None:
        use_gc = bool(force_gc)
    else:
        use_gc = (device.type == "cuda") and (total_vram < 34 * (1024**3))
    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb_hooks_before = len(emb_mod._forward_hooks) if emb_mod is not None else 0
    is_ac_now = bool(getattr(model, "is_activation_checkpointing", getattr(model, "is_gradient_checkpointing", False)))
    if use_gc and not is_ac_now:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if emb_mod is not None and len(emb_mod._forward_hooks) == 0 and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    emb_hooks_after_init = len(emb_mod._forward_hooks) if emb_mod is not None else 0
    is_ac_active = bool(getattr(model, "is_activation_checkpointing", getattr(model, "is_gradient_checkpointing", False)))

    rng = random.Random(seed)
    shift_rng = random.Random(seed + 100003)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    eos_ids, pad_id = _resolve_eos_and_pad(tokenizer, model)

    chat_cache = [format_chat_prompt(tokenizer, it["user_prompt"], is_qwen3=is_qwen3) for it in train_items]
    pid_cache = [tokenizer.encode(cp, add_special_tokens=False) for cp in chat_cache]
    train_order = list(range(len(train_items)))
    rng.shuffle(train_order)
    ptr = 0

    probe_ref_lps: list[torch.Tensor] | None = None
    probe_prev_lps: list[torch.Tensor] | None = None
    shared_probe_kl: dict[str, Any] = {}
    probe_mb = max(micro_batch_lp, 4)
    if shared_probe_batch:
        model.eval()
        with torch.no_grad():
            probe_ref_lps = [
                lp.detach()
                for lp in compute_completion_logprobs(
                    model,
                    [x["prompt_ids"] for x in shared_probe_batch],
                    [x["comp_ids"] for x in shared_probe_batch],
                    pad_id,
                    temperature,
                    device,
                    micro_batch=probe_mb,
                )
            ]
        probe_prev_lps = probe_ref_lps
    mid_probe_done = False

    eval_marks = list(eval_marks_sec or [])
    next_mark = 0
    curve: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    paused_eval_sec = 0.0
    tagger_time_sec = 0.0
    step = 0
    active_steps = 0
    actual_opt_steps = 0
    total_groups = 0
    mixed_groups = 0
    total_gen_tokens = 0
    total_tagged_rollouts = 0
    n_parse_fail_gated = 0
    rho1_list: list[float] = []
    clip2_list: list[float] = []
    kl2_list: list[float] = []
    ref_kl_list: list[float] = []
    gnorm_ep1_list: list[float] = []
    gnorm_ep2_list: list[float] = []
    w_std_neg_list: list[float] = []
    r_hist: list[float] = []
    step1_info: dict[str, Any] = {}

    while True:
        active_sec = time.perf_counter() - t0 - paused_eval_sec
        if active_sec >= wall_budget_sec:
            break
        if max_steps is not None and step >= max_steps:
            break

        if eval_callback is not None and next_mark < len(eval_marks) and active_sec >= eval_marks[next_mark]:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            te0 = time.perf_counter()
            ev = eval_callback(step, active_sec)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            paused_eval_sec += time.perf_counter() - te0
            curve.append({"t_sec": round(active_sec, 1), "step": step, **ev})
            next_mark += 1
            continue

        if shared_probe_batch and probe_ref_lps is not None and (not mid_probe_done) and active_sec >= 0.5 * wall_budget_sec:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tp0 = time.perf_counter()
            st_mid, probe_prev_lps = eval_shared_probe_divergence(
                model, shared_probe_batch, probe_ref_lps, pad_id, temperature, device,
                micro_batch=probe_mb, prev_lps=probe_prev_lps,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            paused_eval_sec += time.perf_counter() - tp0
            shared_probe_kl["midpoint"] = {"t_sec": round(active_sec, 2), "rollout_step": step, "actual_opt_steps": actual_opt_steps, **st_mid}
            mid_probe_done = True

        step += 1
        batch_idxs: list[int] = []
        for _ in range(prompts_per_step):
            if ptr >= len(train_order):
                rng.shuffle(train_order)
                ptr = 0
            batch_idxs.append(train_order[ptr])
            ptr += 1

        exp_idxs = [idx for idx in batch_idxs for _ in range(G)]
        exp_chats = [chat_cache[idx] for idx in exp_idxs]
        orig_ps = tokenizer.padding_side
        tokenizer.padding_side = "left"
        enc = tokenizer(exp_chats, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        tokenizer.padding_side = orig_ps
        p_len = enc["input_ids"].shape[1]

        model.eval()
        with torch.no_grad():
            samp_kw = make_sampling_kwargs(
                max_new_tokens=max_new_tokens, pad_id=pad_id, do_sample=True, temperature=temperature
            )
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                **samp_kw,
            )

        comp_ids_list: list[list[int]] = []
        rewards: list[float] = []
        texts: list[str] = []
        spans_list: list[list[tuple[int, int]]] = []
        vers_list: list[dict[str, Any]] = []
        for i, idx in enumerate(exp_idxs):
            raw_ids = gen[i, p_len:].tolist()
            c_ids, _ = extract_completion_ids(raw_ids, eos_ids, pad_id)
            text, spans = token_char_spans(tokenizer, c_ids)
            ver = verify_fn(text, train_items[idx])
            comp_ids_list.append(c_ids)
            rewards.append(float(ver["r"]))
            texts.append(text)
            spans_list.append(spans)
            vers_list.append(ver)
            total_gen_tokens += len(c_ids)
        r_hist.append(float(np.mean(rewards)))

        def _is_pf_gated(idx_rollout: int) -> bool:
            return bool(gate_parse_fail and vers_list[idx_rollout].get("parse_fail", False))

        # Optional sequence-level reward shaping arm using the same frozen reread tagger
        # (charges full tagger wall-clock time; keeps token weights strictly uniform w_it == 1)
        shaped_rewards = list(rewards)
        if arm_name in {"reread_shaping", "reread_shaping_bounded"}:
            to_shape = [i for i in range(len(rewards)) if rewards[i] < 0.5 and not _is_pf_gated(i)]
            for i in range(len(rewards)):
                if rewards[i] < 0.5 and _is_pf_gated(i):
                    n_parse_fail_gated += 1
            if to_shape:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_tag0 = time.perf_counter()
                p_list = tagger.score_batch(
                    [pid_cache[exp_idxs[i]] for i in to_shape],
                    [comp_ids_list[i] for i in to_shape],
                    micro_batch=micro_batch_tag,
                )
                for i, p_t in zip(to_shape, p_list):
                    p_mean = float(p_t.mean().item())
                    if arm_name == "reread_shaping":
                        shaped_rewards[i] = float(rewards[i]) - p_mean
                    else:
                        # Strictly order-preserving bounded shaping: r_pass=1.0 > r_valid_fail=0.5*(1-p_mean) >= r_pf=0.0
                        shaped_rewards[i] = 0.5 * (1.0 - p_mean)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tagger_time_sec += time.perf_counter() - t_tag0
                total_tagged_rollouts += len(to_shape)

        advs: list[float] = []
        active_indices: list[int] = []
        for b in range(prompts_per_step):
            total_groups += 1
            grp_r = rewards[b * G : (b + 1) * G]
            mean_r = sum(grp_r) / float(G)
            if 0.0 < mean_r < 1.0:
                mixed_groups += 1
            grp_sr = shaped_rewards[b * G : (b + 1) * G]
            mean_sr = sum(grp_sr) / float(G)
            for k in range(G):
                a_i = grp_sr[k] - mean_sr
                advs.append(a_i)
                if abs(a_i) > 1e-8:
                    active_indices.append(b * G + k)

        if not active_indices:
            continue

        active_steps += 1

        # 3. Compute per-token weights w_it (strictly charging tagger time inside wall_budget_sec!)
        weights_by_i: dict[int, torch.Tensor] = {}

        if arm_name in {"uniform", "reread_shaping", "reread_shaping_bounded"}:
            for i in active_indices:
                weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)

        elif arm_name == "surprisal_reweight":
            # Populated right after exact old_lps snapshot below (zero extra forward pass)
            pass

        elif arm_name == "value_span_only":
            t_tag0 = time.perf_counter()
            for i in active_indices:
                if advs[i] < 0.0 and not _is_pf_gated(i):
                    p_val = value_span_probs(spans_list[i], vers_list[i])
                    p_t = torch.tensor(p_val, device=device, dtype=torch.float32)
                    weights_by_i[i] = centered_weights(p_t)
                else:
                    if advs[i] < 0.0 and _is_pf_gated(i):
                        n_parse_fail_gated += 1
                    weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)
            tagger_time_sec += time.perf_counter() - t_tag0

        elif arm_name == "string_mismatch":
            t_tag0 = time.perf_counter()
            for i in active_indices:
                if advs[i] < 0.0 and not _is_pf_gated(i):
                    it = train_items[exp_idxs[i]]
                    src_txt = it.get("log_text", it["user_prompt"])
                    p_lex = lexical_mismatch_probs(src_txt, texts[i], spans_list[i], it.get("all_supported_keys", it.get("all_known_keys", [])))
                    p_t = torch.tensor(p_lex, device=device, dtype=torch.float32)
                    weights_by_i[i] = centered_weights(p_t)
                else:
                    if advs[i] < 0.0 and _is_pf_gated(i):
                        n_parse_fail_gated += 1
                    weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)
            tagger_time_sec += time.perf_counter() - t_tag0

        else:
            # Reread-tagger arms: asymmetric_reread, circular_shift_reread, symmetric_reread
            to_tag: list[int] = []
            for i in active_indices:
                want_tag = (advs[i] < 0.0 or arm_name == "symmetric_reread")
                if want_tag and _is_pf_gated(i):
                    n_parse_fail_gated += 1
                    weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)
                elif want_tag:
                    to_tag.append(i)
                else:
                    weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)
            if to_tag:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_tag0 = time.perf_counter()
                p_list = tagger.score_batch(
                    [pid_cache[exp_idxs[i]] for i in to_tag],
                    [comp_ids_list[i] for i in to_tag],
                    micro_batch=micro_batch_tag,
                )
                for i, p_t in zip(to_tag, p_list):
                    if advs[i] < 0.0:
                        w = centered_weights(p_t)
                        if arm_name == "circular_shift_reread":
                            w = circular_shift_weights(w, shift_rng)
                        weights_by_i[i] = w
                    else:
                        weights_by_i[i] = 1.0 - (p_t - p_t.mean())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tagger_time_sec += time.perf_counter() - t_tag0
                total_tagged_rollouts += len(to_tag)

        act_pids = [pid_cache[exp_idxs[i]] for i in active_indices]
        act_cids = [comp_ids_list[i] for i in active_indices]

        # 4. Snapshot exact old log-probs under pi_{theta_old} (and exact pi_0 if kl_beta > 0)
        model.eval()
        with torch.no_grad():
            old_lps = [
                lp.detach()
                for lp in compute_completion_logprobs(
                    model, act_pids, act_cids, pad_id, temperature, device, micro_batch=micro_batch_lp
                )
            ]
            ref_lps: list[torch.Tensor] | None = None
            if kl_beta > 0.0:
                with disable_lora_adapters(lora_mods):
                    ref_lps = [
                        lp.detach()
                        for lp in compute_completion_logprobs(
                            model, act_pids, act_cids, pad_id, temperature, device, micro_batch=micro_batch_lp
                        )
                    ]

        if arm_name == "surprisal_reweight":
            for idx_loc, i in enumerate(active_indices):
                if advs[i] < 0.0 and not _is_pf_gated(i):
                    # Parameter-free monotonic surprisal score q_it = 1 - pi_old(y_it | .) in [0, 1]
                    q_t = (1.0 - torch.exp(old_lps[idx_loc].clamp(max=0.0))).float()
                    weights_by_i[i] = centered_weights(q_t)
                else:
                    if advs[i] < 0.0 and _is_pf_gated(i):
                        n_parse_fail_gated += 1
                    weights_by_i[i] = torch.ones(len(comp_ids_list[i]), device=device, dtype=torch.float32)

        for i in active_indices:
            if advs[i] < 0.0 and weights_by_i[i].numel() > 1:
                w_std_neg_list.append(float(weights_by_i[i].std(unbiased=False).item()))

        act_a = [(advs[i] * weights_by_i[i]).detach() for i in active_indices]

        # 5. True 2-epoch PPO-Clipped Dr.GRPO update (+ optional Schulman k3 KL penalty to pi_0)
        denom = float(prompts_per_step * G * max_new_tokens)
        step_gnorms: list[float] = []
        for ep in range(ppo_epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            ep_rhos = []
            ep_clips = []
            ep_kls = []
            ep_ref_kls = []

            n_act = len(act_cids)
            for m_start in range(0, n_act, micro_batch_lp):
                m_end = min(n_act, m_start + micro_batch_lp)
                new_lps = compute_completion_logprobs(
                    model,
                    act_pids[m_start:m_end],
                    act_cids[m_start:m_end],
                    pad_id,
                    temperature,
                    device,
                    micro_batch=(m_end - m_start),
                )
                mb_loss = torch.zeros((), device=device, dtype=torch.float32)
                for j_loc, new_lp in enumerate(new_lps):
                    idx_g = m_start + j_loc
                    old_lp = old_lps[idx_g]
                    a_it = act_a[idx_g]
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    surr = torch.minimum(ratio * a_it, clipped * a_it)
                    mb_loss = mb_loss - surr.sum() / denom
                    if kl_beta > 0.0 and ref_lps is not None:
                        log_ref_r = (ref_lps[idx_g] - new_lp).clamp(-20.0, 20.0)
                        kl_ref = torch.exp(log_ref_r) - log_ref_r - 1.0
                        mb_loss = mb_loss + kl_beta * kl_ref.sum() / denom
                        with torch.no_grad():
                            ep_ref_kls.append(float(kl_ref.mean().item()))
                    with torch.no_grad():
                        ep_rhos.append(float(ratio.mean().item()))
                        is_clip = ((a_it > 0) & (ratio > 1.0 + clip_eps)) | ((a_it < 0) & (ratio < 1.0 - clip_eps))
                        ep_clips.append(float(is_clip.float().mean().item()))
                        ep_kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))
                mb_loss.backward()

            pre_clip_gnorm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip).item())
            opt.step()
            actual_opt_steps += 1
            step_gnorms.append(pre_clip_gnorm)

            if ep == 0:
                gnorm_ep1_list.append(pre_clip_gnorm)
                if ep_rhos:
                    rho1_list.append(float(np.mean(ep_rhos)))
                if ep_ref_kls:
                    ref_kl_list.append(float(np.mean(ep_ref_kls)))
            elif ep == 1:
                gnorm_ep2_list.append(pre_clip_gnorm)
                if ep_clips:
                    clip2_list.append(float(np.mean(ep_clips)))
                    kl2_list.append(float(np.mean(ep_kls)))

        if active_steps == 1:
            step1_info = {
                "rollout_step": step,
                "mean_r": round(float(np.mean(rewards)), 4),
                "n_active_rollouts": len(active_indices),
                "grad_norm_pre_clip_ep1": round(step_gnorms[0], 6) if len(step_gnorms) >= 1 else 0.0,
                "grad_norm_pre_clip_ep2": round(step_gnorms[1], 6) if len(step_gnorms) >= 2 else 0.0,
            }
            if shared_probe_batch and probe_ref_lps is not None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                st_s1, probe_prev_lps = eval_shared_probe_divergence(
                    model, shared_probe_batch, probe_ref_lps, pad_id, temperature, device,
                    micro_batch=probe_mb, prev_lps=probe_prev_lps,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                paused_eval_sec += time.perf_counter() - tp0
                shared_probe_kl["after_active_step1"] = {"rollout_step": step, "actual_opt_steps": actual_opt_steps, **st_s1}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_active_sec = time.perf_counter() - t0 - paused_eval_sec

    if shared_probe_batch and probe_ref_lps is not None:
        st_fin, _ = eval_shared_probe_divergence(
            model, shared_probe_batch, probe_ref_lps, pad_id, temperature, device,
            micro_batch=probe_mb, prev_lps=probe_prev_lps,
        )
        shared_probe_kl["final"] = {"t_sec": round(total_active_sec, 2), "rollout_step": step, "actual_opt_steps": actual_opt_steps, **st_fin}

    emb_hooks_end = len(emb_mod._forward_hooks) if emb_mod is not None else 0
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    all_gnorms = gnorm_ep1_list + gnorm_ep2_list

    return {
        "arm": arm_name,
        "seed": seed,
        "kl_beta": kl_beta,
        "gate_parse_fail": gate_parse_fail,
        "steps": step,
        "rollout_steps": step,
        "active_steps": active_steps,
        "actual_opt_steps": actual_opt_steps,
        "active_wall_sec": round(total_active_sec, 2),
        "paused_diag_sec": round(paused_eval_sec, 2),
        "tagger_time_sec": round(tagger_time_sec, 2),
        "tagger_overhead_pct": round(100.0 * tagger_time_sec / max(1e-6, total_active_sec), 2),
        "emb_hooks_before_init_end": [emb_hooks_before, emb_hooks_after_init, emb_hooks_end],
        "is_activation_checkpointing": is_ac_active,
        "peak_vram_gb": peak_vram_gb,
        "total_groups": total_groups,
        "mixed_groups": mixed_groups,
        "mixed_group_rate_train": round(mixed_groups / max(1, total_groups), 4),
        "total_gen_tokens": total_gen_tokens,
        "total_tagged_rollouts": total_tagged_rollouts,
        "n_parse_fail_gated": n_parse_fail_gated,
        "mean_train_r_first10": round(float(np.mean(r_hist[:10])), 4) if r_hist else 0.0,
        "mean_train_r_last10": round(float(np.mean(r_hist[-10:])), 4) if r_hist else 0.0,
        "mean_rho_epoch1": round(float(np.mean(rho1_list)), 6) if rho1_list else 1.0,
        "mean_clip_frac_epoch2": round(float(np.mean(clip2_list)), 5) if clip2_list else 0.0,
        "mean_approx_kl_epoch2": round(float(np.mean(kl2_list)), 6) if kl2_list else 0.0,
        "mean_ref_kl_train": round(float(np.mean(ref_kl_list)), 6) if ref_kl_list else 0.0,
        "mean_grad_norm_pre_clip_ep1": round(float(np.mean(gnorm_ep1_list)), 6) if gnorm_ep1_list else 0.0,
        "mean_grad_norm_pre_clip_ep2": round(float(np.mean(gnorm_ep2_list)), 6) if gnorm_ep2_list else 0.0,
        "max_grad_norm_pre_clip": round(float(np.max(all_gnorms)), 6) if all_gnorms else 0.0,
        "frac_grad_clipped": round(float(np.mean([1.0 if g > grad_clip else 0.0 for g in all_gnorms])), 5) if all_gnorms else 0.0,
        "mean_weight_std_neg": round(float(np.mean(w_std_neg_list)), 5) if w_std_neg_list else 0.0,
        "step1_diag": step1_info,
        "shared_probe_kl": shared_probe_kl,
        "curve": curve,
    }


def run_core_selftest() -> None:
    # 1. Zero-hyperparameter centered weights invariants
    p = torch.tensor([0.05, 0.1, 0.95, 0.9, 0.02, 0.08], dtype=torch.float32)
    w = centered_weights(p)
    assert abs(float(w.mean().item()) - 1.0) < 1e-6
    assert float(w.min().item()) >= 1.0 / len(p) - 1e-6
    assert float(w.max().item()) <= 2.0 - 1.0 / len(p) + 1e-6
    w_flat = centered_weights(torch.full((10,), 0.42))
    assert torch.allclose(w_flat, torch.ones(10))

    # 2. Exact circular shift identity vs brute-force loop (including ties!)
    scores = np.array([0.1, 0.2, 0.2, 0.9, 0.8, 0.05, 0.4])
    labels = np.array([0, 0, 0, 1, 1, 0, 0])
    raw, delta_fast = circular_shift_delta_auroc(scores, labels)
    brute = np.mean([exact_auroc(np.roll(scores, -k), labels) for k in range(1, len(scores))])
    assert abs(delta_fast - (raw - brute)) < 1e-12, f"{delta_fast} vs {raw - brute}"

    # 3. Masked circular shift (full-seq shift -> value-only eval) runs cleanly
    mask = np.array([False, True, False, True, True, False, True])
    raw_m, delta_m = circular_shift_delta_auroc(scores, labels, eval_mask=mask)
    assert raw_m == 1.0 and delta_m > 0.0

    # 4. 1-based circular shift range & preservation of multiset
    rng = random.Random(0)
    w_sh = circular_shift_weights(w, rng)
    assert sorted(w_sh.tolist()) == sorted(w.tolist()) and not torch.allclose(w_sh, w)

    # 5. Exact sign-flip p-value for 6/6 same-sign seeds == 2 / 64 == 0.03125
    st = paired_t_ci95([3.2, 4.1, 3.8, 5.0, 3.5, 4.4])
    assert abs(st["sign_p"] - 0.03125) < 1e-9 and st["ci95"][0] > 0, st

    # 6. Exact DP sign-flip test matches brute force at n=12 (with ties, zeros, negatives!)
    int_d = [12, -5, 0, 8, -14, 7, 3, 19, -2, 6, 11, -1]
    dp_p = exact_sign_flip_p_int(int_d)
    st_enum = paired_t_ci95([x / 4.0 for x in int_d])
    assert abs(dp_p - st_enum["sign_p"]) < 1e-12, f"DP {dp_p} vs enum {st_enum['sign_p']}"

    # 7. Exact df=23 Student-t critical value (t_{0.975, 23} == 2.0686576) + exact DP at n=24
    int_24 = [10, 4, -6, 8, 12, -2, 5, 9, 0, 14, -4, 7, 11, 3, -8, 6, 15, 2, -1, 9, 4, 13, -3, 8]
    st24 = paired_t_ci95([x / 4.0 for x in int_24], exact_int_diffs=int_24)
    assert st24["df"] == 23 and abs(st24["t_crit"] - 2.068658) < 1e-5, st24
    assert st24["sign_p_method"] == "exact_dp_int" and 0.0 < st24["sign_p"] < 1.0, st24

    # 8. value_span_probs marks ALL asserted value tokens equally (supported & unsupported) and excludes keys
    fake_spans = [(0, 4), (4, 6), (6, 10), (10, 11), (11, 15), (15, 17), (17, 22)]
    fake_ver = {
        "parse_fail": False,
        "asserted_spans": [
            {"val_start": 6, "val_end": 10, "is_supported": True},
            {"val_start": 17, "val_end": 22, "is_supported": False},
        ],
    }
    vp = value_span_probs(fake_spans, fake_ver)
    assert vp == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], vp

    # 9. disable_lora_adapters restores exact base output with zero extra weights
    lin = nn.Linear(8, 6)
    lora_lin = LoRALinear(lin, r=4, alpha=8.0)
    with torch.no_grad():
        lora_lin.lora_B.fill_(0.5)
    x_t = torch.randn(2, 8)
    out_lora = lora_lin(x_t)
    with disable_lora_adapters([lora_lin]):
        out_base = lora_lin(x_t)
    assert torch.allclose(out_base, lin(x_t)) and not torch.allclose(out_lora, out_base)
    merged_lin = lora_lin.merge_into_base()
    assert torch.allclose(merged_lin(x_t), out_lora, atol=1e-5)

    print("CORE SELFTEST PASS: centered_weights, value_span_probs, disable_lora_adapters, circular_shift, AUROC identity, exact DP sign-flip & df=23 Student-t all verified.")


if __name__ == "__main__":
    run_core_selftest()
