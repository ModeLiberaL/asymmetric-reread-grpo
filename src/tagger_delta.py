#!/usr/bin/env python3
"""Compact rank-16 delta exporter/reconstructor for sharing the exact frozen reread tagger
across parallel identical Colab T4 VMs (~17 MB instead of 3.2 GB) with quantitative verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c01_benchmark import generate_split_items
from c01_core import FrozenRereadTagger, build_frozen_probe_batch, select_base_dtype


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def _iter_target_linears(model: nn.Module):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in TARGETS:
            yield name, mod


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_export(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    ckpt_dir = Path(args.tagger_ckpt)
    out_bundle = Path(args.out_bundle)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype)
    tag_model = AutoModelForCausalLM.from_pretrained(ckpt_dir / "backbone", dtype=base_dtype)

    base_map = dict(_iter_target_linears(base_model))
    tag_map = dict(_iter_target_linears(tag_model))
    assert set(base_map.keys()) == set(tag_map.keys())

    # Verify non-target parameters are bit-identical
    tag_sd = tag_model.state_dict()
    for k, v in base_model.state_dict().items():
        if any(f".{t}.weight" in k for t in TARGETS):
            continue
        assert torch.equal(v, tag_sd[k]), f"Unexpected non-target diff in {k}"

    deltas = {}
    max_weight_err = 0.0
    for name in sorted(base_map.keys()):
        w_base = base_map[name].weight.data.float()
        w_tag = tag_map[name].weight.data.float()
        diff = w_tag - w_base
        u, s, vh = torch.linalg.svd(diff, full_matrices=False)
        r = min(args.rank, len(s))
        # Fold singular values symmetrically into low-rank factors (FP32 for zero extra rounding)
        sq = torch.sqrt(s[:r])
        u_r = (u[:, :r] * sq.unsqueeze(0)).contiguous()
        vh_r = (sq.unsqueeze(1) * vh[:r, :]).contiguous()
        recon = (w_base + (u_r @ vh_r)).to(base_dtype)
        err = float((recon.float() - w_tag).abs().max().item())
        max_weight_err = max(max_weight_err, err)
        deltas[name] = (u_r.half(), vh_r.half())

    head_sd = torch.load(ckpt_dir / "head.pt", map_location="cpu", weights_only=True)
    bundle = {
        "model_id": args.model_id,
        "rank": args.rank,
        "deltas": deltas,
        "head": head_sd,
    }
    torch.save(bundle, out_bundle)
    size_mb = out_bundle.stat().st_size / (1024**2)

    # Quantitative probability verification on real base-policy rollouts (also saves frozen probe if requested!)
    rl_train = generate_split_items("rl_train", n=600, seed=201, n_entries=4)
    base_model.to(device).eval()
    probe_batch = build_frozen_probe_batch(
        base_model, tok, rl_train, is_qwen3=False, n_prompts=16, G=4,
        max_new_tokens=128, temperature=0.85, probe_seed=7777, batch_size=16,
    )
    if args.out_probe:
        p_out = Path(args.out_probe)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(probe_batch, ensure_ascii=False), encoding="utf-8")

    # Apply reconstructed delta onto base_model on GPU and compare against original tag_model!
    with torch.no_grad():
        for name, mod in _iter_target_linears(base_model):
            u_h, vh_h = deltas[name]
            d = (u_h.to(device=device, dtype=torch.float32) @ vh_h.to(device=device, dtype=torch.float32))
            mod.weight.data.add_(d.to(mod.weight.dtype))
    recon_tagger = FrozenRereadTagger(base_model, tok, device)
    recon_tagger.head.load_state_dict({k: v.to(device) for k, v in head_sd.items()})
    recon_tagger.head.eval()
    recon_tagger.frozen = True

    pids = [x["prompt_ids"] for x in probe_batch]
    cids = [x["comp_ids"] for x in probe_batch]
    p_recon = [t.cpu() for t in recon_tagger.score_batch(pids, cids, micro_batch=4)]
    del recon_tagger, base_model
    torch.cuda.empty_cache()

    tag_model.to(device).eval()
    orig_tagger = FrozenRereadTagger(tag_model, tok, device)
    orig_tagger.head.load_state_dict({k: v.to(device) for k, v in head_sd.items()})
    orig_tagger.head.eval()
    orig_tagger.frozen = True
    p_orig = [t.cpu() for t in orig_tagger.score_batch(pids, cids, micro_batch=4)]

    diffs = [(a - b).abs() for a, b in zip(p_orig, p_recon)]
    max_p_diff = max(float(d.max().item()) for d in diffs)
    mean_p_diff = sum(float(d.sum().item()) for d in diffs) / max(1, sum(int(d.numel()) for d in diffs))
    orig_mean_p = sum(float(t.sum().item()) for t in p_orig) / max(1, sum(int(t.numel()) for t in p_orig))

    info = {
        "bundle_path": str(out_bundle),
        "bundle_size_mb": round(size_mb, 2),
        "bundle_sha256": file_sha256(out_bundle),
        "rank": args.rank,
        "max_weight_err": round(max_weight_err, 6),
        "probe_rollouts": len(probe_batch),
        "orig_probe_mean_p": round(orig_mean_p, 6),
        "max_prob_abs_diff": round(max_p_diff, 6),
        "mean_prob_abs_diff": round(mean_p_diff, 6),
    }
    print("EXPORT_VERIFY:", json.dumps(info, indent=2), flush=True)
    assert max_p_diff < 5e-3 and mean_p_diff < 5e-4, f"Reconstruction drift too large: {info}"


def cmd_reconstruct(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dtype = select_base_dtype(device)
    bundle_path = Path(args.bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    model_id = bundle["model_id"]
    deltas = bundle["deltas"]
    head_sd = bundle["head"]

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=base_dtype)
    with torch.no_grad():
        for name, mod in _iter_target_linears(model):
            u_h, vh_h = deltas[name]
            d = u_h.float() @ vh_h.float()
            mod.weight.data.add_(d.to(mod.weight.dtype))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.save_pretrained(out_dir / "backbone")
    torch.save(head_sd, out_dir / "head.pt")

    # Quick sanity check on probe batch if provided
    summary = {
        "reconstructed_dir": str(out_dir),
        "bundle_sha256": file_sha256(bundle_path),
        "head_sha256": file_sha256(out_dir / "head.pt"),
    }
    if args.probe_file:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model.to(device)
        tagger = FrozenRereadTagger(model, tok, device)
        tagger.head.load_state_dict({k: v.to(device) for k, v in head_sd.items()})
        tagger.head.eval()
        tagger.frozen = True
        probe = json.loads(Path(args.probe_file).read_text(encoding="utf-8"))
        ps = [t.cpu() for t in tagger.score_batch([x["prompt_ids"] for x in probe], [x["comp_ids"] for x in probe], micro_batch=4)]
        summary["recon_probe_mean_p"] = round(sum(float(t.sum().item()) for t in ps) / max(1, sum(int(t.numel()) for t in ps)), 6)
    print("RECONSTRUCT_OK:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export")
    p_exp.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_exp.add_argument("--tagger-ckpt", required=True)
    p_exp.add_argument("--out-bundle", required=True)
    p_exp.add_argument("--out-probe", default="")
    p_exp.add_argument("--rank", type=int, default=16)

    p_rec = sub.add_parser("reconstruct")
    p_rec.add_argument("--bundle", required=True)
    p_rec.add_argument("--out-dir", required=True)
    p_rec.add_argument("--probe-file", default="")

    args = ap.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    else:
        cmd_reconstruct(args)


if __name__ == "__main__":
    main()
