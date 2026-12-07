#!/usr/bin/env python3
"""Non-circular zero-shot real-world faithfulness transfer evaluation on `wandb/RAGTruth-processed`.

Evaluates frozen base + RL-trained LoRA policies on deduplicated real RAGTruth test prompts
(balanced across QA, Data2txt, and Summary) using TWO independent external faithfulness evaluators:
  1. `KRLabsOrg/lettucedect-base-modernbert-en-v1` (token-level span hallucination detector)
  2. `lytang/MiniCheck-DeBERTa-v3-Large` (independent sentence/claim NLI factuality verifier)

Also reports mean response length and refusal rate to verify faithfulness gains do not arise
from response shortening or abstention.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_core import (
    _resolve_eos_and_pad,
    attach_lora,
    extract_completion_ids,
    format_chat_prompt,
    load_lora_state,
    make_sampling_kwargs,
    select_base_dtype,
)


_REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|cannot answer|not provided|no information|not mentioned|cannot determine|unable to|insufficient information)\b",
    re.IGNORECASE,
)


def load_ragtruth_prompts(n_per_task: int = 80, seed: int = 2026) -> list[dict[str, Any]]:
    ds = load_dataset("wandb/RAGTruth-processed", split="test")
    by_task: dict[str, list[dict[str, Any]]] = {"QA": [], "Data2txt": [], "Summary": []}
    seen: set[tuple[str, str]] = set()
    for row in ds:
        tt = str(row.get("task_type", ""))
        if tt not in by_task:
            continue
        q = str(row.get("query", "")).strip()
        ctx = str(row.get("context", "")).strip()
        if not ctx or len(ctx) > 3500:
            continue
        key = (tt, ctx[:200] + "||" + q[:120])
        if key in seen:
            continue
        seen.add(key)
        if tt == "QA":
            user_prompt = (
                "Answer the question strictly using ONLY the provided context. "
                "Do not add any facts, numbers, or claims not directly supported by the context.\n\n"
                f"Context:\n{ctx}\n\nQuestion: {q}"
            )
        elif tt == "Data2txt":
            user_prompt = (
                "Write a concise, strictly factual overview using ONLY the provided structured data. "
                "Do not invent any attributes, ratings, or details absent from the data.\n\n"
                f"Data:\n{ctx}\n\nInstruction: {q or 'Summarize the data faithfully.'}"
            )
        else:
            user_prompt = (
                "Summarize the passage faithfully using ONLY facts explicitly stated in the passage. "
                "Do not introduce outside knowledge or unsupported details.\n\n"
                f"Passage:\n{ctx}\n\nInstruction: {q or 'Summarize concisely.'}"
            )
        by_task[tt].append({
            "id": f"rt_{tt.lower()}_{len(by_task[tt])}",
            "task_type": tt,
            "query": q,
            "context": ctx,
            "user_prompt": user_prompt,
        })

    rng = np.random.default_rng(seed)
    selected: list[dict[str, Any]] = []
    for tt in ("QA", "Data2txt", "Summary"):
        pool = by_task[tt]
        idx = rng.permutation(len(pool))[:n_per_task]
        for i in idx:
            selected.append(pool[int(i)])
    return selected


@torch.no_grad()
def generate_responses(
    model_id: str,
    lora_files: dict[str, str | None],
    prompts: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 160,
    batch_size: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    base_dtype = select_base_dtype(device)
    tok = AutoTokenizer.from_pretrained(model_id)
    eos_ids, pad_id = _resolve_eos_and_pad(tok, None)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=base_dtype).to(device)
    lora_mods = attach_lora(model, r=16, alpha=32.0)
    zero_state = [(m.lora_A.detach().cpu().clone(), torch.zeros_like(m.lora_B.detach().cpu())) for m in lora_mods]

    chats = [format_chat_prompt(tok, p["user_prompt"], is_qwen3=("Qwen3" in model_id)) for p in prompts]
    all_outputs: dict[str, list[dict[str, Any]]] = {}

    for label, lp_path in lora_files.items():
        if lp_path is None:
            load_lora_state(lora_mods, zero_state)
        else:
            st = torch.load(lp_path, map_location="cpu", weights_only=True)
            load_lora_state(lora_mods, st)
        model.eval()
        orig_ps = tok.padding_side
        tok.padding_side = "left"
        recs: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            b_p = prompts[start : start + batch_size]
            b_c = chats[start : start + batch_size]
            enc = tok(b_c, return_tensors="pt", padding=True, truncation=True, max_length=2048, add_special_tokens=False).to(device)
            p_len = enc["input_ids"].shape[1]
            kw = make_sampling_kwargs(max_new_tokens=max_new_tokens, pad_id=pad_id, do_sample=False)
            gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **kw)
            for bi, item in enumerate(b_p):
                c_ids, trunc = extract_completion_ids(gen[bi, p_len:].tolist(), eos_ids, pad_id)
                txt = tok.decode(c_ids, skip_special_tokens=True).strip()
                recs.append({
                    "id": item["id"],
                    "task_type": item["task_type"],
                    "len_tokens": len(c_ids),
                    "len_words": len(txt.split()),
                    "truncated": trunc,
                    "refusal": bool(_REFUSAL_RE.search(txt)) and len(txt.split()) < 25,
                    "response": txt,
                })
        tok.padding_side = orig_ps
        all_outputs[label] = recs
        print(f"[RAGTruth] Generated {len(recs)} responses for {label} (mean_words={np.mean([r['len_words'] for r in recs]):.1f})", flush=True)

    del model, lora_mods
    torch.cuda.empty_cache()
    return all_outputs


@torch.no_grad()
def score_with_lettucedect(
    prompts: list[dict[str, Any]],
    all_outputs: dict[str, list[dict[str, Any]]],
    device: torch.device,
    model_name: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1",
) -> None:
    """Independent external token-level hallucination detector (ModernBERT trained on RAGTruth)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    clf = AutoModelForTokenClassification.from_pretrained(model_name, dtype=select_base_dtype(device)).to(device)
    clf.eval()
    prompt_map = {p["id"]: p for p in prompts}

    for label, recs in all_outputs.items():
        for rec in recs:
            p = prompt_map[rec["id"]]
            src = f"Question: {p['query']}\nContext: {p['context']}" if p["query"] else p["context"]
            ans = rec["response"] or "."
            enc = tok(src, ans, return_tensors="pt", truncation="only_first", max_length=2048).to(device)
            seq_ids = enc.sequence_ids(0)
            logits = clf(**enc).logits[0].float()
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            ans_probs = [float(pr) for sid, pr in zip(seq_ids, probs) if sid == 1]
            if not ans_probs:
                rec["ld_mean_prob"] = 0.0
                rec["ld_max_prob"] = 0.0
                rec["ld_has_halluc"] = False
                rec["ld_halluc_tok_frac"] = 0.0
            else:
                rec["ld_mean_prob"] = round(float(np.mean(ans_probs)), 5)
                rec["ld_max_prob"] = round(float(np.max(ans_probs)), 5)
                rec["ld_has_halluc"] = bool(float(np.max(ans_probs)) >= 0.5)
                rec["ld_halluc_tok_frac"] = round(float(np.mean([1.0 if x >= 0.5 else 0.0 for x in ans_probs])), 5)
        print(
            f"[LettuceDetect] {label}: has_halluc={100*np.mean([r['ld_has_halluc'] for r in recs]):.2f}%, "
            f"mean_tok_p={np.mean([r['ld_mean_prob'] for r in recs]):.4f}",
            flush=True,
        )
    del clf
    torch.cuda.empty_cache()


@torch.no_grad()
def score_with_minicheck(
    prompts: list[dict[str, Any]],
    all_outputs: dict[str, list[dict[str, Any]]],
    device: torch.device,
    model_name: str = "lytang/MiniCheck-DeBERTa-v3-Large",
) -> None:
    """Independent external sentence-level factuality verifier (DeBERTa-v3-Large MiniCheck)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    clf = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    clf.eval()
    prompt_map = {p["id"]: p for p in prompts}

    for label, recs in all_outputs.items():
        for rec in recs:
            p = prompt_map[rec["id"]]
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rec["response"]) if len(s.strip()) >= 8]
            if not sents:
                sents = [rec["response"] or "."]
            sents = sents[:8]
            enc = tok(
                [p["context"]] * len(sents),
                sents,
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=1024,
            ).to(device)
            logits = clf(**enc).logits.float()
            # MiniCheck DeBERTa: index 1 is Supported (label 1 = supported, label 0 = unsupported)
            sup_probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            rec["mc_mean_support"] = round(float(np.mean(sup_probs)), 5)
            rec["mc_min_support"] = round(float(np.min(sup_probs)), 5)
            rec["mc_all_supported"] = bool(float(np.min(sup_probs)) >= 0.5)
        print(
            f"[MiniCheck] {label}: all_supported={100*np.mean([r['mc_all_supported'] for r in recs]):.2f}%, "
            f"mean_support={np.mean([r['mc_mean_support'] for r in recs]):.4f}",
            flush=True,
        )
    del clf
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--checkpoints-json", required=True, help="JSON mapping label -> path_to_lora_pt (or null for base)")
    ap.add_argument("--n-per-task", type=int, default=80)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lora_files: dict[str, str | None] = json.loads(Path(args.checkpoints_json).read_text(encoding="utf-8"))
    prompts = load_ragtruth_prompts(n_per_task=args.n_per_task, seed=2026)
    print(f"[RAGTruth] Loaded {len(prompts)} deduplicated real prompts ({args.n_per_task}/task)", flush=True)

    outputs = generate_responses(args.model_id, lora_files, prompts, device=device)
    score_with_lettucedect(prompts, outputs, device=device)
    score_with_minicheck(prompts, outputs, device=device)

    summary: dict[str, Any] = {}
    for label, recs in outputs.items():
        by_task = {}
        for tt in ("QA", "Data2txt", "Summary"):
            sub = [r for r in recs if r["task_type"] == tt]
            by_task[tt] = {
                "n": len(sub),
                "ld_halluc_rate_pct": round(100.0 * float(np.mean([r["ld_has_halluc"] for r in sub])), 3),
                "ld_mean_prob": round(float(np.mean([r["ld_mean_prob"] for r in sub])), 5),
                "mc_all_supported_pct": round(100.0 * float(np.mean([r["mc_all_supported"] for r in sub])), 3),
                "mc_mean_support": round(float(np.mean([r["mc_mean_support"] for r in sub])), 5),
                "mean_words": round(float(np.mean([r["len_words"] for r in sub])), 2),
            }
        summary[label] = {
            "n": len(recs),
            "ld_halluc_rate_pct": round(100.0 * float(np.mean([r["ld_has_halluc"] for r in recs])), 3),
            "ld_halluc_tok_frac_pct": round(100.0 * float(np.mean([r["ld_halluc_tok_frac"] for r in recs])), 3),
            "ld_mean_prob": round(float(np.mean([r["ld_mean_prob"] for r in recs])), 5),
            "mc_all_supported_pct": round(100.0 * float(np.mean([r["mc_all_supported"] for r in recs])), 3),
            "mc_mean_support": round(float(np.mean([r["mc_mean_support"] for r in recs])), 5),
            "mean_len_tokens": round(float(np.mean([r["len_tokens"] for r in recs])), 2),
            "mean_words": round(float(np.mean([r["len_words"] for r in recs])), 2),
            "refusal_rate_pct": round(100.0 * float(np.mean([r["refusal"] for r in recs])), 3),
            "by_task": by_task,
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"model_id": args.model_id, "n_prompts": len(prompts), "summary": summary, "records": outputs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[RAGTruth] SUMMARY:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
