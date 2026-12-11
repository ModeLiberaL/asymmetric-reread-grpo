#!/usr/bin/env python3
"""Real-world verifiable multi-argument Function-Calling RLVR benchmark built from
`NousResearch/hermes-function-calling-v1` (`func_calling_singleturn` + `glaive_func_calling`).

Features:
  - Strictly function-name-disjoint splits (`tagger_fit`, `rl_train`, `rl_dev`, `rl_test`):
    connected components of co-occurring API names are partitioned so NO function name ever
    appears in more than one split.
  - Exact deterministic JSON `<tool_call>` parser and verifier (`parse_and_verify_fc`) with
    exact character-level `val_start..val_end` & `span_start..span_end` spans for every
    asserted function name and argument value.
  - Full unconditional error decomposition (`r`, `parse_fail`, `commission`, `omission`,
    `pure_omission`, `missing_key_omission`, `req_fact_recall`, `qualifying_commission`)
    matching the exact interface of `c01_benchmark.parse_and_verify`.
"""
from __future__ import annotations

import ast
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _canon_val(v: Any) -> Any:
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", round(float(v), 6))
    if isinstance(v, str):
        s = re.sub(r"\s+", " ", v.strip().lower())
        # Allow numeric string matching numeric value
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return ("num", round(float(s), 6))
        return ("str", s)
    if isinstance(v, list):
        return ("list", tuple(_canon_val(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted((str(k).strip().lower(), _canon_val(val)) for k, val in v.items())))
    return ("none", None)


def _extract_calls_from_text(text: str) -> tuple[list[tuple[dict[str, Any], int, int, str]] | None, str]:
    """Parse `<tool_call>{...}</tool_call>` blocks (or single raw JSON call) returning
    `(list of (parsed_obj, block_start, block_end, raw_block), error_reason)`."""
    raw = text.strip()
    if not raw:
        return None, "empty"

    matches = list(_TOOL_CALL_RE.finditer(text))
    blocks: list[tuple[int, int, str]] = []
    if matches:
        # Reject extra non-whitespace chatter outside <tool_call>...</tool_call> tags
        outside = _TOOL_CALL_RE.sub("", text).strip()
        if outside:
            return None, "extra_text_outside_tags"
        for m in matches:
            blocks.append((m.start(1), m.end(1), m.group(1)))
    else:
        # Allow bare JSON object or JSON array of call objects if valid
        if raw.startswith("{") and raw.endswith("}"):
            st = text.find("{")
            en = text.rfind("}") + 1
            blocks.append((st, en, text[st:en]))
        else:
            return None, "missing_tool_call_tags"

    parsed: list[tuple[dict[str, Any], int, int, str]] = []
    for st, en, blk in blocks:
        try:
            obj = json.loads(blk)
        except Exception:
            # Handle occasional single-quoted JSON from datasets cleanly? No, strict valid JSON for policy!
            return None, "invalid_json"
        if not isinstance(obj, dict):
            return None, "non_dict_call"
        if "name" not in obj or not isinstance(obj["name"], str) or not obj["name"].strip():
            return None, "missing_name"
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None, "invalid_arguments_str"
        if not isinstance(args, dict):
            return None, "non_dict_arguments"
        parsed.append(({"name": obj["name"].strip(), "arguments": args}, st, en, blk))

    return parsed, ""


def _find_json_key_value_spans(raw_text: str, block_start: int, blk: str, obj: dict[str, Any]) -> dict[str, tuple[int, int, int, int]]:
    """Locate exact character intervals `(entry_start, entry_end, val_start, val_end)` inside
    `raw_text` for `"name"` and every argument key inside `"arguments"`."""
    spans: dict[str, tuple[int, int, int, int]] = {}
    decoder = json.JSONDecoder()

    def scan_object(sub_start: int, sub_end: int, prefix: str) -> None:
        i = sub_start
        n = sub_end
        while i < n and raw_text[i] != "{":
            i += 1
        if i >= n:
            return
        i += 1  # skip '{'
        while i < n:
            while i < n and raw_text[i] in " \t\r\n,":
                i += 1
            if i >= n or raw_text[i] == "}":
                break
            if raw_text[i] != '"':
                break
            k_start = i
            try:
                key_str, after_k = decoder.raw_decode(raw_text, i)
            except Exception:
                break
            j = after_k
            while j < n and raw_text[j] in " \t\r\n":
                j += 1
            if j >= n or raw_text[j] != ":":
                break
            j += 1
            while j < n and raw_text[j] in " \t\r\n":
                j += 1
            if j >= n:
                break
            v_start = j
            try:
                val_obj, v_end = decoder.raw_decode(raw_text, v_start)
            except Exception:
                break
            full_key = f"{prefix}{key_str}"
            spans[full_key] = (k_start, v_end, v_start, v_end)
            if prefix == "" and key_str == "arguments" and isinstance(val_obj, dict):
                scan_object(v_start, v_end, prefix="arg:")
            i = v_end

    scan_object(block_start, block_start + len(blk), prefix="")
    return spans


def _parse_fail_fc(reason: str) -> dict[str, Any]:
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


def parse_and_verify_fc(response_text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic verifier for multi-argument function calls with exact span alignment."""
    parsed, err = _extract_calls_from_text(response_text)
    if parsed is None:
        return _parse_fail_fc(err)

    gold_calls: list[dict[str, Any]] = item["gold_calls"]
    # Greedy optimal matching of predicted calls to gold calls (by name match + arg overlap)
    used_gold: set[int] = set()
    call_matches: list[int | None] = []
    for pobj, _, _, _ in parsed:
        best_gi = None
        best_score = -1
        for gi, gc in enumerate(gold_calls):
            if gi in used_gold:
                continue
            sc = (100 if pobj["name"].lower() == gc["name"].lower() else 0)
            g_args = {k.lower(): _canon_val(v) for k, v in gc["arguments"].items()}
            for ak, av in pobj["arguments"].items():
                if ak.lower() in g_args and _canon_val(av) == g_args[ak.lower()]:
                    sc += 10
                elif ak.lower() in g_args:
                    sc += 1
            if sc > best_score:
                best_score = sc
                best_gi = gi
        if best_gi is not None and best_score >= 1:
            used_gold.add(best_gi)
            call_matches.append(best_gi)
        else:
            call_matches.append(None)

    asserted_spans: list[dict[str, Any]] = []
    n_supported = 0
    n_unsupported = 0
    n_known_sup = 0
    n_known_unsup = 0
    n_gold_facts = sum(1 + len(gc["arguments"]) for gc in gold_calls)
    n_gold_hits = 0

    for (pobj, st, en, blk), m_gi in zip(parsed, call_matches):
        loc = _find_json_key_value_spans(response_text, st, blk, pobj)
        gc = gold_calls[m_gi] if m_gi is not None else None
        g_args_low = {k.lower(): _canon_val(v) for k, v in (gc["arguments"].items() if gc else [])}

        # Check function name
        name_ok = (gc is not None and pobj["name"].lower() == gc["name"].lower())
        n_es, n_ee, n_vs, n_ve = loc.get("name", (st, en, st, en))
        if name_ok:
            n_supported += 1
            n_known_sup += 1
            n_gold_hits += 1
        else:
            n_unsupported += 1
            n_known_unsup += 1
        asserted_spans.append({
            "key": "name",
            "raw_val": pobj["name"],
            "is_known_key": True,
            "is_supported": name_ok,
            "category": "supported" if name_ok else "wrong_fn_name",
            "span_start": n_vs,
            "span_end": n_ve,
            "val_start": n_vs,
            "val_end": n_ve,
        })

        # Check each argument
        seen_gold_keys: set[str] = set()
        for ak, av in pobj["arguments"].items():
            ak_low = ak.lower()
            es, ee, vs, ve = loc.get(f"arg:{ak}", (st, en, st, en))
            if gc is not None and ak_low in g_args_low:
                is_sup = (_canon_val(av) == g_args_low[ak_low]) and (ak_low not in seen_gold_keys)
                if is_sup:
                    seen_gold_keys.add(ak_low)
                    n_supported += 1
                    n_known_sup += 1
                    n_gold_hits += 1
                else:
                    n_unsupported += 1
                    n_known_unsup += 1
                asserted_spans.append({
                    "key": ak,
                    "raw_val": str(av),
                    "is_known_key": True,
                    "is_supported": is_sup,
                    "category": "supported" if is_sup else "wrong_arg_val",
                    "span_start": vs,
                    "span_end": ve,
                    "val_start": vs,
                    "val_end": ve,
                })
            else:
                # Hallucinated / extra argument key (or extra unmatched tool call)
                n_unsupported += 1
                asserted_spans.append({
                    "key": ak,
                    "raw_val": str(av),
                    "is_known_key": False,
                    "is_supported": False,
                    "category": "extra_arg_key",
                    "span_start": es,
                    "span_end": ee,
                    "val_start": vs,
                    "val_end": ve,
                })

    req_recall = n_gold_hits / float(max(1, n_gold_facts))
    commission = (n_unsupported > 0)
    omission = (n_gold_hits < n_gold_facts)
    # Count missing keys vs wrong values
    n_missing_keys = max(0, n_gold_facts - n_supported - n_known_unsup)
    missing_key_omission = (n_missing_keys > 0)
    pure_omission = (not commission) and omission
    r = 1 if (not commission and not omission) else 0
    qualifying_commission = (r == 0) and (n_supported > 0) and (n_unsupported > 0)
    qualifying_known_val = (r == 0) and (n_known_sup > 0) and (n_known_unsup > 0)

    return {
        "r": r,
        "parse_fail": False,
        "commission": commission,
        "omission": omission,
        "pure_omission": pure_omission,
        "missing_key_omission": missing_key_omission,
        "qualifying_commission": qualifying_commission,
        "qualifying_known_val": qualifying_known_val,
        "req_fact_recall": round(req_recall, 5),
        "asserted_spans": asserted_spans,
        "n_supported_asserted": n_supported,
        "n_unsupported_asserted": n_unsupported,
        "fail_reason": "" if r == 1 else ("commission" if commission else "pure_omission"),
    }


REAL_FC_SCHEMA_VERSION = "v2_nonempty_tools"


def _extract_nonempty_tools_block(sys_msg: str) -> tuple[str, dict[str, set[str]]]:
    """Extract the non-empty `<tools>...</tools>` schema block from a Hermes system prompt,
    skipping empty boilerplate `<tools></tools>` mentions in instructions.

    Returns `(tools_txt, fn_to_arg_keys)` where `fn_to_arg_keys` maps lowercased tool names
    to their declared JSON-schema parameter names.
    """
    candidates = [m.strip() for m in re.findall(r"<tools>(.*?)</tools>", sys_msg, re.DOTALL) if m.strip()]
    if not candidates:
        return "", {}
    tools_txt = max(candidates, key=len)

    parsed_objs: list[Any] = []
    try:
        obj = json.loads(tools_txt)
        parsed_objs = obj if isinstance(obj, list) else [obj]
    except Exception:
        # Handle newline-delimited JSON objects or Python-literal dicts
        for line in tools_txt.splitlines():
            s = line.strip().rstrip(",")
            if not s or not s.startswith("{"):
                continue
            try:
                parsed_objs.append(json.loads(s))
            except Exception:
                try:
                    lit = ast.literal_eval(s)
                    if isinstance(lit, dict):
                        parsed_objs.append(lit)
                except Exception:
                    pass

    fn_to_args: dict[str, set[str]] = {}
    for entry in parsed_objs:
        if not isinstance(entry, dict):
            continue
        fn_obj = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = fn_obj.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        params = fn_obj.get("parameters") if isinstance(fn_obj.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        fn_to_args[name.strip().lower()] = {str(k) for k in props.keys()}
    return tools_txt, fn_to_args


def load_real_fc_splits(
    seed: int = 2026,
    max_prompt_chars: int = 4200,
    min_args: int = 2,
    cache_path: str | Path | None = None,
    allow_legacy_cache: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Load `NousResearch/hermes-function-calling-v1` (`func_calling_singleturn` + `glaive_func_calling`),
    filter to clean verifiable multi-argument calls (`>= min_args` total arguments) with verified non-empty
    tool schemas containing every gold function and argument key, and partition by connected components
    of API function names into strictly disjoint splits:
      `tagger_fit`, `rl_train`, `rl_dev`, `rl_test`."""
    if cache_path is not None and Path(cache_path).exists():
        cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        if cached.get("_schema_version") == REAL_FC_SCHEMA_VERSION:
            return cached
        if allow_legacy_cache:
            return cached
        raise ValueError(
            f"Stale real_fc cache at {cache_path} (expected _schema_version={REAL_FC_SCHEMA_VERSION!r}). "
            "Rebuild with a fresh cache_path or pass allow_legacy_cache=True to inspect archived schema-omitted prompts."
        )

    from datasets import load_dataset

    raw_items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for cfg in ("func_calling_singleturn", "glaive_func_calling"):
        ds = load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train")
        for idx, row in enumerate(ds):
            convs = row.get("conversations", [])
            if len(convs) < 3:
                continue
            sys_msg = ""
            usr_msg = ""
            gpt_msg = ""
            for turn in convs:
                frm = turn.get("from", "")
                val = turn.get("value", "")
                if frm == "system" and not sys_msg:
                    sys_msg = val
                elif frm == "human" and not usr_msg:
                    usr_msg = val
                elif frm == "gpt" and not gpt_msg:
                    gpt_msg = val
            if not (sys_msg and usr_msg and gpt_msg):
                continue
            parsed, err = _extract_calls_from_text(gpt_msg)
            if not parsed or err:
                continue
            gold_calls = [p[0] for p in parsed]
            n_args = sum(len(c["arguments"]) for c in gold_calls)
            if n_args < min_args or n_args > 10 or len(gold_calls) > 3:
                continue

            tools_txt, fn_to_args = _extract_nonempty_tools_block(sys_msg)
            if not tools_txt or not fn_to_args:
                continue
            # Require every gold function name and gold argument key to appear in supplied schemas
            schema_ok = True
            for gc in gold_calls:
                gname = gc["name"].lower()
                if gname not in fn_to_args:
                    schema_ok = False
                    break
                if not set(gc["arguments"].keys()).issubset(fn_to_args[gname]):
                    schema_ok = False
                    break
            if not schema_ok:
                continue

            user_prompt = (
                "You are a function calling assistant. Use ONLY the provided tool schemas and user request.\n"
                "Do not invent or guess any argument values not grounded in the request.\n"
                "Output ONLY one or more tool calls in the exact format:\n"
                "<tool_call>\n{\"name\": \"...\", \"arguments\": {...}}\n</tool_call>\n\n"
                f"<tools>\n{tools_txt}\n</tools>\n\n"
                f"User request: {usr_msg.strip()}"
            )
            if len(user_prompt) > max_prompt_chars:
                continue
            p_key = user_prompt.lower()
            if p_key in seen_prompts:
                continue
            seen_prompts.add(p_key)

            # Build canonical gold response & verify round-trip
            gold_text = "\n".join(
                f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in gold_calls
            )
            fn_names = sorted({c["name"].lower() for c in gold_calls})
            all_keys = sorted({k for c in gold_calls for k in c["arguments"].keys()})
            item = {
                "id": f"fc_{cfg[:4]}_{idx}",
                "schema_name": cfg,
                "fn_names": fn_names,
                "user_prompt": user_prompt,
                "log_text": usr_msg.strip() + "\n" + tools_txt,
                "gold_calls": gold_calls,
                "gold_answer": gold_text,
                "all_known_keys": ["name", "arguments"] + all_keys,
            }
            v_check = parse_and_verify_fc(gold_text, item)
            if v_check["r"] != 1:
                continue
            raw_items.append(item)

    # Connected-component partitioning by function names -> ZERO API overlap across splits!
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for it in raw_items:
        fns = it["fn_names"]
        for fn in fns:
            parent.setdefault(fn, fn)
        for fn in fns[1:]:
            union(fns[0], fn)

    comp_to_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in raw_items:
        comp_to_items[find(it["fn_names"][0])].append(it)

    comps = sorted(comp_to_items.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng = random.Random(seed)
    rng.shuffle(comps)

    # Target proportions: 22% tagger_fit, 48% rl_train, 12% rl_dev, 18% rl_test
    buckets: dict[str, list[dict[str, Any]]] = {"tagger_fit": [], "rl_train": [], "rl_dev": [], "rl_test": []}
    targets = {"tagger_fit": 0.22, "rl_train": 0.48, "rl_dev": 0.12, "rl_test": 0.18}
    total_n = len(raw_items)
    for _, clist in comps:
        # Assign to bucket furthest below its target fraction
        best_b = min(
            buckets.keys(),
            key=lambda b: (len(buckets[b]) / max(1, total_n)) - targets[b],
        )
        buckets[best_b].extend(clist)

    # Verify strict zero function-name overlap across all 4 splits
    split_fns = {k: {fn for it in v for fn in it["fn_names"]} for k, v in buckets.items()}
    names = list(buckets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = split_fns[names[i]] & split_fns[names[j]]
            assert not ov, f"Function overlap between {names[i]} and {names[j]}: {ov}"

    for b in buckets:
        rng.shuffle(buckets[b])

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"_schema_version": REAL_FC_SCHEMA_VERSION, **buckets}
        Path(cache_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    return buckets


def make_fc_tagger_corruptions(items: list[dict[str, Any]], seed: int = 77) -> list[dict[str, Any]]:
    """Build controlled single-argument value/name/extra-key corruptions strictly on `tagger_fit`
    items (plus clean gold examples) to bootstrap the reread span tagger alongside on-policy rollouts."""
    rng = random.Random(seed)
    # Value pool drawn strictly from `tagger_fit` items
    val_pool: list[Any] = []
    fn_pool: list[str] = []
    key_pool: list[str] = []
    for it in items:
        for c in it["gold_calls"]:
            fn_pool.append(c["name"])
            for k, v in c["arguments"].items():
                key_pool.append(k)
                val_pool.append(v)

    examples: list[dict[str, Any]] = []
    for it in items:
        # 1. Clean positive example (all labels = 0)
        examples.append({"user_prompt": it["user_prompt"], "answer": it["gold_answer"], "item": it})

        # 2. Single-argument corrupted value (commission on one value while other args remain correct)
        gcalls = json.loads(json.dumps(it["gold_calls"]))
        ci = rng.randrange(len(gcalls))
        akeys = list(gcalls[ci]["arguments"].keys())
        if akeys:
            bad_k = rng.choice(akeys)
            orig_v = gcalls[ci]["arguments"][bad_k]
            cand_v = rng.choice(val_pool)
            for _ in range(10):
                if _canon_val(cand_v) != _canon_val(orig_v):
                    break
                cand_v = rng.choice(val_pool)
            if isinstance(orig_v, (int, float)) and not isinstance(orig_v, bool):
                cand_v = orig_v + rng.choice([-7, -3, 5, 12])
            gcalls[ci]["arguments"][bad_k] = cand_v
            ans = "\n".join(f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in gcalls)
            if parse_and_verify_fc(ans, it)["commission"]:
                examples.append({"user_prompt": it["user_prompt"], "answer": ans, "item": it})

        # 3. Extra hallucinated argument key OR wrong function name
        gcalls2 = json.loads(json.dumps(it["gold_calls"]))
        ci2 = rng.randrange(len(gcalls2))
        if rng.random() < 0.6:
            extra_k = rng.choice(key_pool)
            if extra_k not in gcalls2[ci2]["arguments"]:
                gcalls2[ci2]["arguments"][extra_k] = rng.choice(val_pool)
        else:
            bad_fn = rng.choice(fn_pool)
            if bad_fn.lower() != gcalls2[ci2]["name"].lower():
                gcalls2[ci2]["name"] = bad_fn
        ans2 = "\n".join(f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in gcalls2)
        if parse_and_verify_fc(ans2, it)["commission"]:
            examples.append({"user_prompt": it["user_prompt"], "answer": ans2, "item": it})

    rng.shuffle(examples)
    return examples


def _selftest() -> None:
    item = {
        "id": "t1",
        "schema_name": "test",
        "gold_calls": [
            {"name": "book_flight", "arguments": {"origin": "NYC", "dest": "LON", "passengers": 2}}
        ],
    }
    good = '<tool_call>\n{"name": "book_flight", "arguments": {"origin": "NYC", "dest": "LON", "passengers": 2}}\n</tool_call>'
    vg = parse_and_verify_fc(good, item)
    assert vg["r"] == 1 and not vg["commission"] and not vg["omission"], vg

    bad_val = '<tool_call>\n{"name": "book_flight", "arguments": {"origin": "NYC", "dest": "PAR", "passengers": 2}}\n</tool_call>'
    vb = parse_and_verify_fc(bad_val, item)
    assert vb["r"] == 0 and vb["commission"] and vb["qualifying_commission"] and vb["n_supported_asserted"] == 3 and vb["n_unsupported_asserted"] == 1, vb
    unsup_sp = [s for s in vb["asserted_spans"] if not s["is_supported"]][0]
    assert bad_val[unsup_sp["val_start"]:unsup_sp["val_end"]] == '"PAR"', bad_val[unsup_sp["val_start"]:unsup_sp["val_end"]]

    omit = '<tool_call>\n{"name": "book_flight", "arguments": {"origin": "NYC", "dest": "LON"}}\n</tool_call>'
    vo = parse_and_verify_fc(omit, item)
    assert vo["r"] == 0 and vo["pure_omission"] and not vo["commission"], vo

    pf = "Sure! I will book your flight from NYC to LON."
    vp = parse_and_verify_fc(pf, item)
    assert vp["r"] == 0 and vp["parse_fail"], vp
    print("REAL_FC SELFTEST PASS: exact JSON span alignment, commission/omission/parse_fail all verified.")


if __name__ == "__main__":
    _selftest()
