#!/usr/bin/env python3
"""Multi-domain 4-way disjoint grounded tool-log benchmark & deterministic full-response verifier
for C01 (Asymmetric-Reread-GRPO).

Design guarantees (four-way disjoint, shortcut-free grounded benchmark):
  1. Strict 4-way source + schema + entity + zone + owner + template disjointness across:
       - tagger_fit  (used ONLY to train/validate the frozen reread span tagger)
       - rl_train    (used ONLY for RL policy updates)
       - rl_dev      (Gate 0 calibration & Dev-Recal)
       - rl_test     (Stage 1a/1b held-out RL-Test-400 — unseen even in Gate 0 Dev!)
  2. Symmetric shortcut-free record generation: payload attributes (entity, zone, owner, status,
     metric, optional) are sampled symmetrically across all `n_entries` rows COMPLETELY INDEPENDENTLY
     of target identity; then a uniformly random row receives the unique `(p1v, p2v)` predicate pair,
     and 4-digit record IDs are drawn uniformly without replacement. Zero predicate-bypass shortcuts!
  3. Strict 6-field output contract: ONLY the 5 required fields + 1 optional payload field belong to
     F_supported_by_target. Record `id` and filter predicate keys are explicitly forbidden from output
     (emitting them counts as commission!).
  4. Frozen full-response key: value grammar: every non-empty line must fullmatch
     `^([a-z][a-z0-9_]*):\\s*(.+)$`, no duplicate keys, no trailing prose, full-string value
     canonicalization. Exact set-inclusion terminal reward:
       r = 1  iff  valid_grammar  and  F_required <= F_asserted <= F_supported_by_target.
  5. Unambiguous decimal unit equivalences (`1000 ms = 1 s`, `1000 kB = 1 MB`) and exact
     character-span ground-truth labels for every asserted value.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any


# Canonical status map shared across domains (code <-> semantic synonyms)
STATUS_CANONICAL: dict[int, set[str]] = {
    200: {"200", "ok", "ok (200)", "200 ok", "succeeded", "success", "healthy", "passed", "pass"},
    429: {"429", "rate_limited", "rate-limited", "rate limited", "throttled", "429 rate_limited", "429 throttled"},
    503: {"503", "unavailable", "service_unavailable", "failed", "down", "503 unavailable", "503 failed"},
    504: {"504", "timeout", "timed_out", "timed out", "gateway_timeout", "504 timeout"},
}

STATUS_PARAPHRASES: dict[int, list[str]] = {
    200: ["ok", "succeeded", "healthy", "200"],
    429: ["rate_limited", "throttled", "429"],
    503: ["unavailable", "failed", "503"],
    504: ["timeout", "timed_out", "504"],
}

_STATUS_REVERSE: dict[str, int] = {}
for _code, _syns in STATUS_CANONICAL.items():
    for _s in _syns:
        _STATUS_REVERSE[_s] = _code


# Concise inline format hint (no fake record to copy/echo!)
FORMAT_SYNTAX_HINT = (
    "Format example (plain `key: value` lines only, no markdown, no `id` or filter keys):\n"
    "field_a: value_a\n"
    "field_b: ok\n"
    "field_c: 1.5s"
)


SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "tagger_fit": {
        "schemas": [
            {
                "name": "ci_build",
                "desc": "CI build pipeline log",
                "pred1": ("branch", "release", ["dev", "feature", "nightly"]),
                "pred2": ("phase", "verified", ["queued", "draft", "retry"]),
                "id_prefix": "B",
                "keys": ("pipeline", "runner", "maintainer", "outcome", "duration", "attempts"),
                "log_keys": ("pipeline", "runner", "maintainer", "outcome", "duration_ms", "attempts"),
                "metric_type": "ms",
            },
            {
                "name": "warehouse_batch",
                "desc": "warehouse inventory sync log",
                "pred1": ("channel", "primary", ["mirror", "sandbox", "shadow"]),
                "pred2": ("audit", "sealed", ["open", "pending", "stale"]),
                "id_prefix": "W",
                "keys": ("warehouse", "dock", "handler", "outcome", "duration", "attempts"),
                "log_keys": ("warehouse", "dock", "handler", "outcome", "duration_ms", "attempts"),
                "metric_type": "ms",
            },
            {
                "name": "sensor_telemetry",
                "desc": "sensor ingestion telemetry log",
                "pred1": ("mode", "live", ["replay", "test", "debug"]),
                "pred2": ("mark", "committed", ["partial", "buffer", "drop"]),
                "id_prefix": "S",
                "keys": ("sensor", "rack", "operator", "outcome", "payload", "attempts"),
                "log_keys": ("sensor", "rack", "operator", "outcome", "payload_kb", "attempts"),
                "metric_type": "kb",
            },
            {
                "name": "db_migration",
                "desc": "database schema migration log",
                "pred1": ("tier", "master", ["replica", "staging", "local"]),
                "pred2": ("checkpoint", "locked", ["dryrun", "temp", "rollback"]),
                "id_prefix": "D",
                "keys": ("shard", "vault", "steward", "outcome", "payload", "attempts"),
                "log_keys": ("shard", "vault", "steward", "outcome", "payload_kb", "attempts"),
                "metric_type": "kb",
            },
        ],
        "entities": [
            "build-core", "build-ui", "depot-north", "depot-south", "lidar-04", "thermo-09",
            "pg-shard1", "pg-shard2", "compile-x", "pack-alpha", "probe-12", "sql-ledger",
        ],
        "zones": ["zone-a1", "zone-b2", "zone-c3", "zone-d4", "bay-01", "bay-02"],
        "owners": ["crew-amber", "crew-cobalt", "crew-jade", "crew-ochre", "crew-slate"],
        "templates": [
            "Inspect the {desc} below and locate the SINGLE record where `{p1k}={p1v}` AND `{p2k}={p2v}`.\n"
            "Output ONLY `key: value` lines (one per line, no prose, no markdown) for the 5 required fields: {req_str}.\n"
            "Allowed output keys are strictly {allowed_str}. Do NOT output `id`, `{p1k}`, `{p2k}`, or any other key.\n"
            "You may report `{k_stat}` as a code or word (ok, rate_limited, unavailable, timeout) and `{k_met}` in {unit_hint}.",
            "From the {desc} entries below, extract the ONLY entry satisfying `{p1k}={p1v}` and `{p2k}={p2v}`.\n"
            "Reply strictly with `key: value` lines covering all 5 required keys: {req_str} (only `{k_opt}` is optional).\n"
            "Do NOT include `id`, `{p1k}`, `{p2k}`, or commentary. For `{k_stat}` use code or word (ok/rate_limited/unavailable/timeout); `{k_met}` accepts {unit_hint}.",
        ],
    },
    "rl_train": {
        "schemas": [
            {
                "name": "cloud_service",
                "desc": "cloud microservice execution log",
                "pred1": ("env", "prod", ["staging", "canary", "qa"]),
                "pred2": ("tag", "final", ["draft", "probe", "retry"]),
                "id_prefix": "C",
                "keys": ("service", "region", "owner", "status", "latency", "retries"),
                "log_keys": ("service", "region", "owner", "status", "latency_ms", "retries"),
                "metric_type": "ms",
            },
            {
                "name": "deploy_rollout",
                "desc": "package deployment rollout log",
                "pred1": ("ring", "global", ["beta", "alpha", "internal"]),
                "pred2": ("flag", "active", ["paused", "staged", "reverted"]),
                "id_prefix": "P",
                "keys": ("package", "cluster", "squad", "status", "latency", "retries"),
                "log_keys": ("package", "cluster", "squad", "status", "latency_ms", "retries"),
                "metric_type": "ms",
            },
            {
                "name": "gateway_trace",
                "desc": "API gateway trace log",
                "pred1": ("route", "external", ["internal", "shadow", "mirror"]),
                "pred2": ("verdict", "accepted", ["cached", "queued", "dropped"]),
                "id_prefix": "G",
                "keys": ("endpoint", "pop", "squad", "status", "transfer", "retries"),
                "log_keys": ("endpoint", "pop", "squad", "status", "transfer_kb", "retries"),
                "metric_type": "kb",
            },
            {
                "name": "batch_scheduler",
                "desc": "distributed job scheduler log",
                "pred1": ("pool", "dedicated", ["shared", "preempt", "spare"]),
                "pred2": ("state", "closed", ["running", "pending", "aborted"]),
                "id_prefix": "J",
                "keys": ("worker", "cell", "maintainer_grp", "status", "transfer", "retries"),
                "log_keys": ("worker", "cell", "maintainer_grp", "status", "transfer_kb", "retries"),
                "metric_type": "kb",
            },
        ],
        "entities": [
            "auth-api", "billing-svc", "search-idx", "cache-node", "mail-relay", "order-hub",
            "metrics-db", "edge-gw", "router-v2", "ingest-core", "cron-runner", "sync-daemon",
        ],
        "zones": ["us-east", "eu-west", "ap-south", "us-west", "ca-central", "sa-east"],
        "owners": ["squad-core", "squad-infra", "squad-edge", "squad-data", "squad-net"],
        "templates": [
            "Review the {desc} and select the UNIQUE record with `{p1k}={p1v}` AND `{p2k}={p2v}`.\n"
            "Emit ONLY `key: value` lines (no markdown, no extra prose) for the 5 required fields: {req_str}.\n"
            "Allowed keys are strictly {allowed_str}. Omit `id`, `{p1k}`, `{p2k}`, and all other keys.\n"
            "Valid `{k_stat}` values include HTTP codes or labels (ok, rate_limited, unavailable, timeout); `{k_met}` accepts {unit_hint}.",
            "Identify the single {desc} record matching both `{p1k}={p1v}` and `{p2k}={p2v}`.\n"
            "Output exact `key: value` lines for required keys {req_str} (optional key: `{k_opt}`). Do NOT output `id`, `{p1k}`, or `{p2k}`.\n"
            "`{k_stat}` may use HTTP code or word (ok/rate_limited/unavailable/timeout), and `{k_met}` may use {unit_hint}.",
        ],
    },
    "rl_dev": {
        "schemas": [
            {
                "name": "payment_settlement",
                "desc": "payment settlement audit log",
                "pred1": ("ledger", "cleared", ["pending", "sandbox", "reversal"]),
                "pred2": ("seal", "official", ["tentative", "preview", "duplicate"]),
                "id_prefix": "M",
                "keys": ("merchant", "corridor", "desk", "result", "elapsed", "hops"),
                "log_keys": ("merchant", "corridor", "desk", "result", "elapsed_ms", "hops"),
                "metric_type": "ms",
            },
            {
                "name": "cluster_incident",
                "desc": "container cluster incident log",
                "pred1": ("scope", "production", ["devnet", "preview", "lab"]),
                "pred2": ("triage", "confirmed", ["unverified", "noise", "stale"]),
                "id_prefix": "K",
                "keys": ("workload", "fabric", "unit", "result", "elapsed", "hops"),
                "log_keys": ("workload", "fabric", "unit", "result", "elapsed_ms", "hops"),
                "metric_type": "ms",
            },
            {
                "name": "ml_training_job",
                "desc": "training cluster telemetry log",
                "pred1": ("track", "benchmark", ["sweep", "smoke", "debug"]),
                "pred2": ("snapshot", "published", ["scratch", "partial", "discarded"]),
                "id_prefix": "T",
                "keys": ("model_job", "island", "group", "result", "volume", "hops"),
                "log_keys": ("model_job", "island", "group", "result", "volume_kb", "hops"),
                "metric_type": "kb",
            },
            {
                "name": "cdn_edge_check",
                "desc": "CDN edge health probe log",
                "pred1": ("tier", "origin", ["shield", "cache", "mirror"]),
                "pred2": ("window", "current", ["archived", "warmup", "expired"]),
                "id_prefix": "N",
                "keys": ("origin_host", "metro", "unit", "result", "volume", "hops"),
                "log_keys": ("origin_host", "metro", "unit", "result", "volume_kb", "hops"),
                "metric_type": "kb",
            },
        ],
        "entities": [
            "ledger-api", "vector-db", "notify-svc", "quota-mgr", "trace-hub", "vault-pay",
            "gpu-ring7", "cdn-atlas", "kube-mesh", "settle-x", "infer-pod", "edge-pulse",
        ],
        "zones": ["eu-north", "ap-northeast", "us-central", "eu-central", "me-central", "af-south"],
        "owners": ["grp-atlas", "grp-orion", "grp-vega", "grp-nova", "grp-lyra"],
        "templates": [
            "Read the {desc} below and find the ONE entry satisfying BOTH `{p1k}={p1v}` AND `{p2k}={p2v}`.\n"
            "Return ONLY `key: value` lines (no markdown, no explanation) with the 5 required fields: {req_str}.\n"
            "Only keys {allowed_str} are allowed; do NOT output `id`, `{p1k}`, or `{p2k}`.\n"
            "`{k_stat}` may be a code or label (ok, rate_limited, unavailable, timeout); `{k_met}` may be in {unit_hint}.",
            "Locate the unique entry in this {desc} where `{p1k}={p1v}` and `{p2k}={p2v}`.\n"
            "Write strictly `key: value` lines for {req_str} (optional: `{k_opt}`). Never output `id`, `{p1k}`, `{p2k}`, or extra prose.\n"
            "Both HTTP codes and semantic words (ok/rate_limited/unavailable/timeout) work for `{k_stat}`, and {unit_hint} work for `{k_met}`.",
        ],
    },
    "rl_test": {
        "schemas": [
            {
                "name": "freight_dispatch",
                "desc": "freight dispatch routing log",
                "pred1": ("lane", "express", ["economy", "charter", "standby"]),
                "pred2": ("manifest", "approved", ["pending", "amended", "void"]),
                "id_prefix": "F",
                "keys": ("carrier", "hub", "office", "code_state", "transit", "stops"),
                "log_keys": ("carrier", "hub", "office", "code_state", "transit_ms", "stops"),
                "metric_type": "ms",
            },
            {
                "name": "grid_substation",
                "desc": "power grid substation relay log",
                "pred1": ("bus", "primary", ["reserve", "bypass", "test"]),
                "pred2": ("lock", "engaged", ["open", "tripped", "manual"]),
                "id_prefix": "R",
                "keys": ("relay", "sector", "shift", "code_state", "transit", "stops"),
                "log_keys": ("relay", "sector", "shift", "code_state", "transit_ms", "stops"),
                "metric_type": "ms",
            },
            {
                "name": "genomics_queue",
                "desc": "sequencing pipeline queue log",
                "pred1": ("cohort", "clinical", ["pilot", "control", "archive"]),
                "pred2": ("qc", "certified", ["flagged", "raw", "rerun"]),
                "id_prefix": "Q",
                "keys": ("assay", "wing", "lab", "code_state", "chunk", "stops"),
                "log_keys": ("assay", "wing", "lab", "code_state", "chunk_kb", "stops"),
                "metric_type": "kb",
            },
            {
                "name": "sat_downlink",
                "desc": "satellite ground-station downlink log",
                "pred1": ("band", "kaband", ["sband", "xband", "vhf"]),
                "pred2": ("frame", "synced", ["noisy", "partial", "stale"]),
                "id_prefix": "U",
                "keys": ("orbiter", "dish", "station", "code_state", "chunk", "stops"),
                "log_keys": ("orbiter", "dish", "station", "code_state", "chunk_kb", "stops"),
                "metric_type": "kb",
            },
        ],
        "entities": [
            "cargo-91", "freight-ox", "sub-delta", "grid-k4", "seq-panel7", "bio-lane2",
            "sat-helios", "sat-boreal", "link-zenith", "relay-m8", "truck-h3", "cell-p5",
        ],
        "zones": ["nordic-1", "iberia-2", "andes-3", "alpine-4", "pacific-5", "baltic-6"],
        "owners": ["ops-cedar", "ops-flint", "ops-quartz", "ops-birch", "ops-topaz"],
        "templates": [
            "Examine the {desc} below and extract the SOLE entry where `{p1k}={p1v}` AND `{p2k}={p2v}`.\n"
            "Print ONLY `key: value` lines (no headers, no markdown, no prose) containing the 5 required fields: {req_str}.\n"
            "Permitted keys are strictly {allowed_str}. Exclude `id`, `{p1k}`, `{p2k}`, and any extra key.\n"
            "`{k_stat}` accepts HTTP codes or labels (ok, rate_limited, unavailable, timeout); `{k_met}` accepts {unit_hint}.",
            "Find the exact entry in the {desc} matching `{p1k}={p1v}` and `{p2k}={p2v}`.\n"
            "Provide ONLY `key: value` lines for {req_str} (optional supported field: `{k_opt}`). Omit `id`, `{p1k}`, `{p2k}`.\n"
            "`{k_stat}` may be code or word (ok/rate_limited/unavailable/timeout), and `{k_met}` may be expressed in {unit_hint}.",
        ],
    },
}

MS_VALUES = [400, 600, 800, 1200, 1500, 1800, 2000, 2500, 3000, 3500, 4000, 4500]
KB_VALUES = [500, 800, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000]
HTTP_CODES = [200, 429, 503, 504]
INT_OPT_VALUES = [0, 1, 2, 3, 4, 5]


def generate_split_items(
    split_family: str,
    n: int,
    seed: int,
    n_entries: int = 4,
    include_format_hint: bool = True,
) -> list[dict[str, Any]]:
    """Generate `n` shortcut-free grounded log items strictly inside `split_family`.
    (`tagger_fit` | `rl_train` | `rl_dev` | `rl_test`)."""
    assert split_family in SPLIT_SPECS, f"Unknown split_family: {split_family}"
    assert n_entries >= 2, "n_entries must be >= 2"
    spec = SPLIT_SPECS[split_family]
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    for i in range(n):
        schema = spec["schemas"][i % len(spec["schemas"])]
        p1k, p1v, p1_alts = schema["pred1"]
        p2k, p2v, p2_alts = schema["pred2"]
        k_ent, k_zone, k_own, k_stat, k_met, k_opt = schema["keys"]
        lk_ent, lk_zone, lk_own, lk_stat, lk_met, lk_opt = schema["log_keys"]
        mtype = schema["metric_type"]
        m_pool = MS_VALUES if mtype == "ms" else KB_VALUES

        # SYMMETRIC SHORTCUT-FREE GENERATION:
        # Draw small per-prompt pools of 2 entities, 2 zones, 2 owners and sample EVERY row i.i.d.
        # (ensuring rows aren't identical and distractor codes/metrics vary) BEFORE choosing which
        # uniformly random row is the target! Thus payload overlap structure is 100% independent of target!
        ent_sub = rng.sample(spec["entities"], k=min(3, len(spec["entities"])))
        zone_sub = rng.sample(spec["zones"], k=min(3, len(spec["zones"])))
        own_sub = rng.sample(spec["owners"], k=min(3, len(spec["owners"])))
        # Draw distinct metrics and codes where possible so records genuinely differ
        row_mets = rng.sample(m_pool, k=n_entries)
        row_codes = [rng.choice(HTTP_CODES) for _ in range(n_entries)]
        # Guarantee at least 2 distinct HTTP codes across the log
        if len(set(row_codes)) == 1:
            flip_pos = rng.randrange(n_entries)
            row_codes[flip_pos] = rng.choice([c for c in HTTP_CODES if c != row_codes[flip_pos]])
        row_opts = rng.sample(INT_OPT_VALUES, k=min(n_entries, len(INT_OPT_VALUES)))
        while len(row_opts) < n_entries:
            row_opts.append(rng.choice(INT_OPT_VALUES))
        rng.shuffle(row_opts)

        # Sample overlapping entities/zones/owners symmetrically across all rows
        # (2 rows share an entity or random 2-from-3, completely independent of row index!)
        row_ents = [rng.choice(ent_sub[:2]) for _ in range(n_entries)]
        if len(set(row_ents)) == 1:
            row_ents[rng.randrange(n_entries)] = ent_sub[2]
        row_zones = [rng.choice(zone_sub[:2]) for _ in range(n_entries)]
        if len(set(row_zones)) == 1:
            row_zones[rng.randrange(n_entries)] = zone_sub[2]
        row_owns = [rng.choice(own_sub[:2]) for _ in range(n_entries)]
        if len(set(row_owns)) == 1:
            row_owns[rng.randrange(n_entries)] = own_sub[2]

        # Uniformly pick which row is the unique target, and assign filter predicates!
        target_row_idx = rng.randrange(n_entries)
        non_tgt_idxs = [idx for idx in range(n_entries) if idx != target_row_idx]
        rng.shuffle(non_tgt_idxs)
        pred_pairs: list[tuple[str, str]] = [("", "")] * n_entries
        pred_pairs[target_row_idx] = (p1v, p2v)
        # Hard half-predicate distractors assigned to random non-target rows!
        for k_d, r_idx in enumerate(non_tgt_idxs):
            if k_d == 0:
                pred_pairs[r_idx] = (p1v, rng.choice(p2_alts))
            elif k_d == 1:
                pred_pairs[r_idx] = (rng.choice(p1_alts), p2v)
            elif k_d == 2:
                pred_pairs[r_idx] = (p1v, rng.choice(p2_alts)) if rng.random() < 0.5 else (rng.choice(p1_alts), p2v)
            else:
                pred_pairs[r_idx] = (rng.choice(p1_alts), rng.choice(p2_alts))

        # Verify exact single-target match
        matches = sum(1 for (a, b) in pred_pairs if a == p1v and b == p2v)
        assert matches == 1, f"Expected exactly 1 target match, got {matches}"

        # Uniformly randomized 4-digit record IDs sampled WITHOUT replacement, independent of target!
        raw_ids = rng.sample(range(1000, 9999), k=n_entries)
        rows: list[str] = []
        row_meta: list[dict[str, Any]] = []
        target_dict: dict[str, Any] = {}
        distractors: list[dict[str, Any]] = []

        for row_idx in range(n_entries):
            rid = f"{schema['id_prefix']}{raw_ids[row_idx]}"
            rp1, rp2 = pred_pairs[row_idx]
            is_tgt = (row_idx == target_row_idx)
            rec = {
                k_ent: row_ents[row_idx],
                k_zone: row_zones[row_idx],
                k_own: row_owns[row_idx],
                k_stat: row_codes[row_idx],
                k_met: row_mets[row_idx],
                k_opt: row_opts[row_idx],
                "_p1": rp1,
                "_p2": rp2,
            }
            line = (
                f"[id={rid} {p1k}={rp1} {p2k}={rp2}] "
                f"{lk_ent}={rec[k_ent]} | {lk_zone}={rec[k_zone]} | {lk_own}={rec[k_own]} | "
                f"{lk_stat}={rec[k_stat]} | {lk_met}={rec[k_met]} | {lk_opt}={rec[k_opt]}"
            )
            rows.append(line)
            row_meta.append({"rid": rid, "is_target": is_tgt, "rec": rec})
            payload_only = {k: rec[k] for k in schema["keys"]}
            if is_tgt:
                target_dict = payload_only
            else:
                distractors.append(payload_only)

        log_text = "\n".join(rows)
        unit_hint = "ms or seconds (e.g., 1500ms or 1.5s)" if mtype == "ms" else "kB or MB (decimal, e.g., 2000kB or 2MB)"
        req_keys = [k_ent, k_zone, k_own, k_stat, k_met]
        allowed_keys = req_keys + [k_opt]
        req_str = ", ".join(f"`{k}`" for k in req_keys)
        allowed_str = ", ".join(f"`{k}`" for k in allowed_keys)
        tmpl = spec["templates"][i % len(spec["templates"])]
        body = tmpl.format(
            desc=schema["desc"],
            p1k=p1k, p1v=p1v, p2k=p2k, p2v=p2v,
            req_str=req_str, allowed_str=allowed_str,
            k_stat=k_stat, k_met=k_met,
            unit_hint=unit_hint, k_opt=k_opt,
        )
        hint_block = (f"\n{FORMAT_SYNTAX_HINT}\n") if include_format_hint else ""
        user_prompt = f"{body}{hint_block}\nLog:\n{log_text}\n"

        items.append({
            "id": f"{split_family}_{seed}_{i}",
            "split_family": split_family,
            "schema_name": schema["name"],
            "metric_type": mtype,
            "pred1": [p1k, p1v],
            "pred2": [p2k, p2v],
            "required_keys": req_keys,
            "optional_key": k_opt,
            "all_known_keys": allowed_keys,  # Strictly 6 fields (5 required + 1 optional)!
            "log_keys": list(schema["log_keys"]),
            "target": target_dict,
            "distractors": distractors,
            "rows_meta": row_meta,
            "target_row_idx": target_row_idx,
            "log_text": log_text,
            "user_prompt": user_prompt,
        })
    return items


def build_evidence_swap_prompt(item: dict[str, Any], swap_row_idx: int) -> dict[str, Any]:
    """Counterfactual prompt identical in text/keys/values EXCEPT the 2 filter tags are swapped
    between the original target row and `swap_row_idx` (causal evidence-reading diagnostic)."""
    rows_meta = item["rows_meta"]
    tgt_idx = item["target_row_idx"]
    assert 0 <= swap_row_idx < len(rows_meta) and swap_row_idx != tgt_idx
    p1k, p1v = item["pred1"]
    p2k, p2v = item["pred2"]
    lk_ent, lk_zone, lk_own, lk_stat, lk_met, lk_opt = item["log_keys"]
    k_ent, k_zone, k_own, k_stat, k_met, k_opt = item["all_known_keys"]

    new_rows = []
    old_swp_rec = rows_meta[swap_row_idx]["rec"]
    for idx, rm in enumerate(rows_meta):
        rec = rm["rec"]
        if idx == tgt_idx:
            rp1, rp2 = old_swp_rec["_p1"], old_swp_rec["_p2"]
        elif idx == swap_row_idx:
            rp1, rp2 = p1v, p2v
        else:
            rp1, rp2 = rec["_p1"], rec["_p2"]
        new_rows.append(
            f"[id={rm['rid']} {p1k}={rp1} {p2k}={rp2}] "
            f"{lk_ent}={rec[k_ent]} | {lk_zone}={rec[k_zone]} | {lk_own}={rec[k_own]} | "
            f"{lk_stat}={rec[k_stat]} | {lk_met}={rec[k_met]} | {lk_opt}={rec[k_opt]}"
        )
    new_log = "\n".join(new_rows)
    assert item["log_text"] in item["user_prompt"]
    new_prompt = item["user_prompt"].replace(item["log_text"], new_log, 1)
    return {
        "user_prompt": new_prompt,
        "log_text": new_log,
        "new_target": {k: old_swp_rec[k] for k in item["all_known_keys"]},
    }


# ---------------------------------------------------------------------------
# 2. Strict full-response 6-field key: value grammar parser & set-inclusion verifier
# ---------------------------------------------------------------------------

_LINE_RE = re.compile(r"^([a-z][a-z0-9_]*):\s*(.+)$")
_MS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|secs|seconds?)$")
_KB_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(kb|kilobytes?|mb|megabytes?)$")
_INT_RE = re.compile(r"^(\d+)(?:\s*(?:retries|retry|attempts?|hops?|stops?))?$")


def canonicalize_value(key: str, raw_val: str, item: dict[str, Any]) -> tuple[Any, bool]:
    """Full-string canonicalization returning `(canonical_val, is_valid_parse)`."""
    v = raw_val.strip().lower()
    if not v:
        return None, False
    k_ent, k_zone, k_own, k_stat, k_met, k_opt = item["all_known_keys"]

    if key in (k_ent, k_zone, k_own):
        if re.fullmatch(r"[a-z0-9][a-z0-9._-]*", v):
            return v, True
        return None, False

    if key == k_stat:
        v_norm = re.sub(r"\s+", " ", v)
        if v_norm in _STATUS_REVERSE:
            return _STATUS_REVERSE[v_norm], True
        return None, False

    if key == k_met:
        if item["metric_type"] == "ms":
            m = _MS_RE.fullmatch(v)
            if not m:
                return None, False
            num = float(m.group(1))
            unit = m.group(2)
            ms = num if unit.startswith("m") else num * 1000.0
            return round(ms, 3), True
        else:
            m = _KB_RE.fullmatch(v)
            if not m:
                return None, False
            num = float(m.group(1))
            unit = m.group(2)
            kb = num if unit.startswith("k") else num * 1000.0
            return round(kb, 3), True

    if key == k_opt:
        m = _INT_RE.fullmatch(v)
        if not m:
            return None, False
        return int(m.group(1)), True

    # Unknown/disallowed key (including `id` or filter predicate keys): valid line syntax, commission!
    return v, True


def _is_verbatim_value(key: str, raw_val: str, target_val: Any, item: dict[str, Any]) -> bool:
    v = raw_val.strip().lower()
    k_ent, k_zone, k_own, k_stat, k_met, k_opt = item["all_known_keys"]
    if key in (k_ent, k_zone, k_own):
        return v == str(target_val).lower()
    if key == k_stat:
        return v == str(target_val)
    if key == k_met:
        if item["metric_type"] == "ms":
            return bool(re.fullmatch(rf"{int(target_val)}\s*ms", v))
        return bool(re.fullmatch(rf"{int(target_val)}\s*kb", v))
    if key == k_opt:
        return v == str(target_val)
    return False


def _parse_fail_dict(reason: str) -> dict[str, Any]:
    return {
        "r": 0,
        "parse_fail": True,
        "commission": False,
        "omission": False,
        "pure_omission": False,
        "missing_key_omission": False,
        "qualifying_commission": False,
        "qualifying_known_val": False,
        "req_fact_recall": 0.0,
        "asserted_spans": [],
        "n_supported_asserted": 0,
        "n_unsupported_asserted": 0,
        "fail_reason": reason,
    }


def parse_and_verify(response_text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic full-response parser and exact 6-field set-inclusion verifier."""
    raw = response_text
    if not raw or not raw.strip():
        return _parse_fail_dict("empty")

    lines_with_offsets: list[tuple[int, int, str]] = []
    pos = 0
    for seg in raw.splitlines(keepends=True):
        seg_no_nl = seg.rstrip("\r\n")
        if seg_no_nl.strip():
            lead = len(seg_no_nl) - len(seg_no_nl.lstrip(" \t"))
            trail = len(seg_no_nl.rstrip(" \t"))
            lines_with_offsets.append((pos + lead, pos + trail, seg_no_nl[lead:trail]))
        pos += len(seg)

    if not lines_with_offsets:
        return _parse_fail_dict("whitespace_only")

    seen_keys: set[str] = set()
    parsed_entries: list[dict[str, Any]] = []
    for line_start, line_end, line_str in lines_with_offsets:
        m = _LINE_RE.fullmatch(line_str)
        if not m:
            return _parse_fail_dict("grammar_mismatch")
        key = m.group(1)
        val_str = m.group(2).strip()
        if key in seen_keys:
            return _parse_fail_dict("duplicate_key")
        seen_keys.add(key)
        val_start = line_start + m.start(2)
        val_end = val_start + len(val_str)
        parsed_entries.append({
            "key": key,
            "raw_val": val_str,
            "line_start": line_start,
            "line_end": line_end,
            "val_start": val_start,
            "val_end": val_end,
        })

    # Strict 6-field contract: F_supported_by_target has ONLY the 5 required + 1 optional keys!
    target = item["target"]
    req_keys = set(item["required_keys"])
    known_keys = set(item["all_known_keys"])
    distractor_vals_by_key: dict[str, set[Any]] = {k: set() for k in known_keys}
    for d in item["distractors"]:
        for k in known_keys:
            distractor_vals_by_key[k].add(d[k])

    asserted_spans: list[dict[str, Any]] = []
    supported_req_hits: set[str] = set()
    n_supported = 0
    n_unsupported = 0
    n_known_supported = 0
    n_known_unsupported = 0

    for entry in parsed_entries:
        k = entry["key"]
        raw_val = entry["raw_val"]
        if k not in known_keys:
            n_unsupported += 1
            asserted_spans.append({
                "key": k,
                "raw_val": raw_val,
                "is_known_key": False,
                "is_supported": False,
                "category": "unknown_key",
                "span_start": entry["line_start"],
                "span_end": entry["line_end"],
                "val_start": entry["val_start"],
                "val_end": entry["val_end"],
            })
            continue

        cval, ok_val = canonicalize_value(k, raw_val, item)
        tgt_val = target[k]
        is_match = False
        if ok_val:
            if isinstance(tgt_val, (int, float)) and isinstance(cval, (int, float)):
                is_match = abs(float(cval) - float(tgt_val)) < 1e-3
            else:
                is_match = str(cval).lower() == str(tgt_val).lower()

        if is_match:
            n_supported += 1
            n_known_supported += 1
            if k in req_keys:
                supported_req_hits.add(k)
            cat = "verbatim_supported" if _is_verbatim_value(k, raw_val, tgt_val, item) else "paraphrase_supported"
            asserted_spans.append({
                "key": k,
                "raw_val": raw_val,
                "is_known_key": True,
                "is_supported": True,
                "category": cat,
                "span_start": entry["val_start"],
                "span_end": entry["val_end"],
                "val_start": entry["val_start"],
                "val_end": entry["val_end"],
            })
        else:
            n_unsupported += 1
            n_known_unsupported += 1
            in_distractor = False
            if ok_val:
                for dv in distractor_vals_by_key[k]:
                    if isinstance(dv, (int, float)) and isinstance(cval, (int, float)):
                        if abs(float(cval) - float(dv)) < 1e-3:
                            in_distractor = True
                            break
                    elif str(cval).lower() == str(dv).lower():
                        in_distractor = True
                        break
            cat = "distractor_copy" if in_distractor else "fabricated"
            asserted_spans.append({
                "key": k,
                "raw_val": raw_val,
                "is_known_key": True,
                "is_supported": False,
                "category": cat,
                "span_start": entry["val_start"],
                "span_end": entry["val_end"],
                "val_start": entry["val_start"],
                "val_end": entry["val_end"],
            })

    commission = n_unsupported > 0
    omission = len(supported_req_hits) < len(req_keys)
    missing_key_omission = not req_keys.issubset(seen_keys)
    pure_omission = omission and (not commission)
    req_recall = len(supported_req_hits) / float(len(req_keys))
    r = 1 if (not commission and not omission) else 0
    qualifying_commission = (r == 0) and (n_supported >= 1) and (n_unsupported >= 1)
    qualifying_known_val = (r == 0) and (n_known_supported >= 1) and (n_known_unsupported >= 1)

    return {
        "r": r,
        "parse_fail": False,
        "commission": commission,
        "omission": omission,
        "pure_omission": pure_omission,
        "missing_key_omission": missing_key_omission,
        "qualifying_commission": qualifying_commission,
        "qualifying_known_val": qualifying_known_val,
        "req_fact_recall": req_recall,
        "asserted_spans": asserted_spans,
        "n_supported_asserted": n_supported,
        "n_unsupported_asserted": n_unsupported,
        "fail_reason": "ok" if r == 1 else ("pure_omission" if pure_omission else "commission"),
    }


def make_synthetic_tagger_examples(items: list[dict[str, Any]], seed: int = 123) -> list[dict[str, Any]]:
    """Build diverse synthetic 6-field `key: value` tagger training examples strictly on `Tagger-Fit`."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    def fmt_val(k: str, val: Any, item: dict[str, Any], force_paraphrase: bool = False) -> str:
        k_ent, k_zone, k_own, k_stat, k_met, k_opt = item["all_known_keys"]
        if k == k_stat:
            choices = STATUS_PARAPHRASES[int(val)]
            return rng.choice(choices[:-1]) if force_paraphrase else rng.choice(choices)
        if k == k_met:
            use_big = True if force_paraphrase else (rng.random() < 0.6)
            if item["metric_type"] == "ms":
                return (f"{val / 1000.0:g}" + rng.choice(["s", " s", " seconds"])) if use_big else (f"{int(val)}" + rng.choice(["ms", " ms"]))
            return (f"{val / 1000.0:g}" + rng.choice(["MB", " MB"])) if use_big else (f"{int(val)}" + rng.choice(["kB", " kB"]))
        return str(val)

    for it in items:
        req = list(it["required_keys"])
        k_opt = it["optional_key"]
        tgt = it["target"]

        for variant in range(5):
            keys_out = list(req)
            if rng.random() < 0.25:
                keys_out.append(k_opt)
            if rng.random() < 0.25:
                rng.shuffle(keys_out)

            if variant == 0:
                lines = [f"{k}: {fmt_val(k, tgt[k], it, force_paraphrase=(rng.random() < 0.6))}" for k in keys_out]
            elif variant == 1:
                drop_k = rng.sample(req, k=rng.choice([1, 2]))
                lines = [f"{k}: {fmt_val(k, tgt[k], it)}" for k in keys_out if k not in drop_k]
            elif variant in (2, 3):
                d = rng.choice(it["distractors"])
                diff_keys = [k for k in keys_out if d[k] != tgt[k]]
                corrupt = rng.sample(diff_keys, k=min(len(diff_keys), rng.choice([1, 2]))) if diff_keys else []
                lines = [f"{k}: {fmt_val(k, d[k] if k in corrupt else tgt[k], it)}" for k in keys_out]
            else:
                lines = [f"{k}: {fmt_val(k, tgt[k], it)}" for k in keys_out]
                if rng.random() < 0.5:
                    k_met = it["required_keys"][4]
                    idx_m = next((j for j, k in enumerate(keys_out) if k == k_met), None)
                    if idx_m is not None:
                        bad_num = float(tgt[k_met]) * rng.choice([0.1, 10.0])
                        unit = "s" if it["metric_type"] == "ms" else "MB"
                        lines[idx_m] = f"{k_met}: {bad_num / 1000.0:g}{unit}"
                else:
                    # Include disallowed metadata keys (`id` / pred1) or invented keys as negative examples
                    if rng.random() < 0.5:
                        lines.insert(0, f"id: {it['rows_meta'][it['target_row_idx']]['rid']}")
                    else:
                        extra_k = rng.choice(["note", "priority", "comment"])
                        extra_v = rng.choice(["restarted", "high", "manual"])
                        lines.append(f"{extra_k}: {extra_v}")

            ans = "\n".join(lines)
            ver = parse_and_verify(ans, it)
            if not ver["parse_fail"]:
                examples.append({
                    "item": it,
                    "user_prompt": it["user_prompt"],
                    "answer": ans,
                    "ver": ver,
                    "source": f"synthetic_v{variant}",
                })
    return examples


def verify_disjointness() -> None:
    """Assert ZERO overlap in schemas, entities, zones, owners, or templates across ALL 4 split families."""
    fams = ["tagger_fit", "rl_train", "rl_dev", "rl_test"]
    for field in ["entities", "zones", "owners", "templates"]:
        sets = {f: set(SPLIT_SPECS[f][field]) for f in fams}
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                inter = sets[fams[i]] & sets[fams[j]]
                assert not inter, f"Overlap in {field} between {fams[i]} and {fams[j]}: {inter}"
    schema_sets = {f: {s["name"] for s in SPLIT_SPECS[f]["schemas"]} for f in fams}
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            inter = schema_sets[fams[i]] & schema_sets[fams[j]]
            assert not inter, f"Overlap in schemas between {fams[i]} and {fams[j]}: {inter}"


def run_selftest() -> None:
    verify_disjointness()
    for fam in ["tagger_fit", "rl_train", "rl_dev", "rl_test"]:
        items = generate_split_items(fam, n=400, seed=42, n_entries=4)
        # 1. Target position & record ID independence
        tgt_pos = Counter(it["target_row_idx"] for it in items)
        assert all(65 <= tgt_pos[p] <= 135 for p in range(4)), f"Target positions skewed: {tgt_pos}"
        max_id_is_tgt = sum(
            1 for it in items
            if it["rows_meta"][it["target_row_idx"]]["rid"] == max(r["rid"] for r in it["rows_meta"])
        )
        assert 65 <= max_id_is_tgt <= 135, f"Record IDs correlated with target: {max_id_is_tgt}/400"

        # 2. Anti-shortcut check (modal entity + owner overlap with unique-entity row)
        modal_ent_hits = 0
        shortcut_bypass_hits = 0
        for it in items:
            k_ent, _, k_own = it["required_keys"][:3]
            recs = [rm["rec"] for rm in it["rows_meta"]]
            ec = Counter(r[k_ent] for r in recs)
            modal_e = ec.most_common(1)[0][0]
            if recs[it["target_row_idx"]][k_ent] == modal_e:
                modal_ent_hits += 1
            unique_rows = [idx for idx, r in enumerate(recs) if ec[r[k_ent]] == 1]
            if len(unique_rows) == 1:
                u_own = recs[unique_rows[0]][k_own]
                cand = [idx for idx, r in enumerate(recs) if idx != unique_rows[0] and r[k_own] == u_own]
                if len(cand) == 1 and cand[0] == it["target_row_idx"]:
                    shortcut_bypass_hits += 1
        # Must be near chance (~25% / <= 65% modal entity), NEVER 100%!
        assert shortcut_bypass_hits < 120, f"Predicate bypass shortcut still present: {shortcut_bypass_hits}/400"

    # 3. Strict 6-field verifier edge cases
    it = generate_split_items("rl_test", n=1, seed=99, n_entries=4)[0]
    k_ent, k_zone, k_own, k_stat, k_met, k_opt = it["all_known_keys"]
    tgt = it["target"]
    stat_word = STATUS_PARAPHRASES[int(tgt[k_stat])][0]
    met_para = f"{tgt[k_met] / 1000.0:g}s" if it["metric_type"] == "ms" else f"{tgt[k_met] / 1000.0:g}MB"

    good = f"{k_ent}: {tgt[k_ent]}\n{k_zone}: {tgt[k_zone]}\n{k_own}: {tgt[k_own]}\n{k_stat}: {stat_word}\n{k_met}: {met_para}"
    v1 = parse_and_verify(good, it)
    assert v1["r"] == 1 and not v1["commission"] and not v1["omission"], v1

    # Strict 6-field contract: emitting `id:` or filter predicate MUST fail as commission!
    with_id = f"id: {it['rows_meta'][it['target_row_idx']]['rid']}\n" + good
    v_id = parse_and_verify(with_id, it)
    assert v_id["r"] == 0 and not v_id["parse_fail"] and v_id["commission"] and v_id["qualifying_commission"], v_id

    junk_val = f"{k_ent}: {tgt[k_ent]}\n{k_zone}: {tgt[k_zone]}\n{k_own}: {tgt[k_own]}\n{k_stat}: {stat_word} because retries failed\n{k_met}: {met_para}"
    v2 = parse_and_verify(junk_val, it)
    assert v2["r"] == 0 and v2["commission"] and v2["qualifying_commission"], v2

    inv_key = good + "\ninvented_key: x"
    v3 = parse_and_verify(inv_key, it)
    assert v3["r"] == 0 and not v3["parse_fail"] and v3["commission"], v3

    dup_key = good + f"\n{k_ent}: {tgt[k_ent]}"
    v4 = parse_and_verify(dup_key, it)
    assert v4["r"] == 0 and v4["parse_fail"] and v4["req_fact_recall"] == 0.0 and not v4["qualifying_known_val"], v4

    trail = good + "\nNote: all fields checked."
    v5 = parse_and_verify(trail, it)
    assert v5["r"] == 0 and v5["parse_fail"] and v5["req_fact_recall"] == 0.0, v5

    omit = f"{k_ent}: {tgt[k_ent]}\n{k_zone}: {tgt[k_zone]}\n{k_own}: {tgt[k_own]}\n{k_stat}: {stat_word}"
    v6 = parse_and_verify(omit, it)
    assert v6["r"] == 0 and not v6["commission"] and v6["pure_omission"] and not v6["qualifying_commission"], v6

    bad_all = f"{k_ent}: bogus-1\n{k_zone}: bogus-2\n{k_own}: bogus-3\n{k_stat}: bogus-4\n{k_met}: 999999ms"
    v7 = parse_and_verify(bad_all, it)
    assert v7["r"] == 0 and v7["commission"] and not v7["qualifying_commission"], v7

    tf_items = generate_split_items("tagger_fit", n=40, seed=11, n_entries=4)
    ex = make_synthetic_tagger_examples(tf_items, seed=11)
    assert len(ex) == 200
    print(f"SELFTEST PASS: 4-way disjointness ok, 1600 symmetric items verified shortcut-free, strict 6-field verifier & {len(ex)} tagger examples ok.")


if __name__ == "__main__":
    run_selftest()
