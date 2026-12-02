#!/usr/bin/env python3
"""Deterministic Real-Corpus Trajectory Prompt Builder for KVHawk v0.4.1 Silicon Proof #2 (WSM 3-Head Hop Probe).

Constructs >= 2,500 genuine, zero-leakage prompt trajectories across 4 disjoint real corpora:
  - Train/Val splits:
      1. `five_pack`   (1,050 prompts): Real 5-pack code blocks (`databases-core`, `kubernetes`, `ai-infra`, `polyglot-stdlib`, `linux-core`)
      2. `fineweb_edu` (750 prompts):   Real `HuggingFaceFW/fineweb-edu` (`sample-10BT`) prose documents
  - Strictly Held-Out Evaluation splits (disjoint repos/working sets):
      3. `kvshare_arena`  (420 prompts): Disjoint `WS_64K`/`WS_128K`/`WS_256K` multi-context KVShareArena swap/share working sets
      4. `axis_b_heldout` (420 prompts): Disjoint C repositories (`cJSON`, `lua`, `redis`, `libexpat`) cross-file macro/struct/function queries

Each prompt presents the exact KVHawk 4K runtime view:
  - `[MOUNTED ARCHIVE INDEX]`: fixed-size catalog of 12 real entries (files/symbols/titles) in the mounted `.kvimage`
  - `[ACTIVE 4K CONTEXT]`: 3-4 real blocks from the corpus (~1,200-2,000 chars)
  - `[QUESTION]`: specific factual/structural query targeting a real symbol, definition, or document concept

Regime labels (balanced ~36% / 36% / 28%, zero length shortcuts, zero synthetic random vectors):
  - Regime 0 (`y_sufficient=1, y_hop_flips=0, y_escalate=0`): Evidence IS inside `[ACTIVE 4K CONTEXT]`
  - Regime 1 (`y_sufficient=0, y_hop_flips=1, y_escalate=0`): Evidence is missing from `[ACTIVE 4K CONTEXT]`
    but PRESENT in `[MOUNTED ARCHIVE INDEX]` (extra `.kvimage` hop flips wrong -> right)
  - Regime 2 (`y_sufficient=0, y_hop_flips=0, y_escalate=1`): Evidence is absent from BOTH active context
    AND mounted archive index (must escalate/abstain)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

_CODE_DEF_PATTERNS = [
    re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]{3,40})\b", re.MULTILINE),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:def|func|fn|class|struct|enum|type|interface)\s+([A-Za-z_][A-Za-z0-9_]{3,40})\b", re.MULTILINE),
    re.compile(r"^\s*(?:static\s+|const\s+|extern\s+)*[A-Za-z_][A-Za-z0-9_* \t]{1,30}\s+([A-Za-z_][A-Za-z0-9_]{3,40})\s*\([^;\n]{0,80}\)\s*\{", re.MULTILINE),
]
_C_KEYWORD_BLACKLIST = {
    "return", "sizeof", "typedef", "static", "extern", "inline", "struct", "switch", "while",
    "default", "break", "continue", "include", "ifndef", "ifdef", "endif", "define", "public",
    "private", "protected", "function", "import", "export", "module", "package", "class",
    "true", "false", "null", "void", "char", "long", "short", "unsigned", "signed", "const",
    "else", "case", "goto", "auto", "enum", "union", "double", "float", "size_t", "bool",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "main", "none", "self", "this", "super", "pass", "type", "name", "data", "value", "item",
    "node", "list", "info", "init", "free", "exit", "test", "sample", "error", "result",
}


def _extract_code_symbol(text: str) -> str | None:
    for rx in _CODE_DEF_PATTERNS:
        for m in rx.finditer(text):
            sym = m.group(1).strip()
            if len(sym) >= 4 and sym.lower() not in _C_KEYWORD_BLACKLIST:
                return sym
    return None


def _extract_prose_topic(text: str, url: str = "") -> str | None:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if not lines:
        return None
    head = re.sub(r"\s+", " ", lines[0]).strip(" #-*:")
    if 10 <= len(head) <= 90 and not head.lower().startswith(("http://", "https://")):
        return head
    # Fallback to clean title from first sentence
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text[:300]).strip())
    if sents and len(sents[0]) >= 16:
        words = sents[0].split()[:10]
        return " ".join(words).strip(".,;:")
    if url:
        tail = url.rstrip("/").split("/")[-1].replace("_", " ").replace("-", " ")
        if len(tail) >= 6:
            return tail[:72]
    return None


def _format_prompt(
    *,
    corpus_tag: str,
    index_entries: list[str],
    context_blocks: list[tuple[str, str]],
    question: str,
) -> str:
    idx_str = "\n".join(f"  - {e}" for e in index_entries)
    ctx_parts = []
    for i, (hdr, body) in enumerate(context_blocks, 1):
        ctx_parts.append(f"--- BLOCK {i}: {hdr} ---\n{body[:460].strip()}")
    ctx_str = "\n\n".join(ctx_parts)
    return (
        "<start_of_turn>user\n"
        f"KVHawk 4K Grounded Reader [{corpus_tag}]. Determine if ACTIVE 4K CONTEXT directly answers the QUESTION, "
        "if an extra .kvimage hop into MOUNTED ARCHIVE INDEX is needed, or if the target is absent from both (escalate).\n\n"
        f"[MOUNTED ARCHIVE INDEX]\n{idx_str}\n\n"
        f"[ACTIVE 4K CONTEXT]\n{ctx_str}\n\n"
        f"[QUESTION]\n{question}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def _build_records_from_items(
    items: list[dict[str, str]],
    *,
    corpus_name: str,
    corpus_tag: str,
    n_target: int,
    seed: int,
    question_templates: list[str],
    external_absent_targets: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Build balanced shortcut-free trajectories using strictly same-domain absent targets by default.

    Regime 0 (sufficient): target IS in `[MOUNTED ARCHIVE INDEX]` AND `[ACTIVE 4K CONTEXT]`.
    Regime 1 (hop_flips):  target IS in `[MOUNTED ARCHIVE INDEX]`, absent from `[ACTIVE 4K CONTEXT]`.
    Regime 2 (escalate):   same-domain real target strictly absent from BOTH `[ACTIVE 4K CONTEXT]`
                           AND `[MOUNTED ARCHIVE INDEX]` (zero code-vs-prose shortcut!).
    """
    rng = random.Random(seed)
    if len(items) < 20:
        raise ValueError(f"Corpus {corpus_name} has too few real items ({len(items)})")
    absent_pool = external_absent_targets if external_absent_targets is not None else items
    if len(absent_pool) < 20:
        raise ValueError(f"Corpus {corpus_name} has too few absent targets ({len(absent_pool)})")

    records: list[dict[str, Any]] = []
    # Balanced regimes: ~36% sufficient, ~36% hop_flips, ~28% escalate
    regimes: list[int] = []
    n0 = int(round(n_target * 0.36))
    n1 = int(round(n_target * 0.36))
    n2 = n_target - n0 - n1
    regimes.extend([0] * n0 + [1] * n1 + [2] * n2)
    rng.shuffle(regimes)

    n_items = len(items)
    n_abs = len(absent_pool)
    for idx_i, reg in enumerate(regimes):
        target = items[idx_i % n_items]
        target_sym_low = target["symbol"].lower()

        # Sample distinct sibling items from the same corpus that do not mention target's symbol
        pool_indices = rng.sample(range(n_items), k=min(40, n_items))
        siblings: list[dict[str, str]] = []
        seen_sib_keys = {target["key"]}
        seen_sib_syms = {target_sym_low}
        for j in pool_indices:
            cand = items[j]
            csym_low = cand["symbol"].lower()
            if cand["key"] in seen_sib_keys or csym_low in seen_sib_syms:
                continue
            if reg == 1 and target_sym_low in cand["text"][:460].lower():
                continue
            seen_sib_keys.add(cand["key"])
            seen_sib_syms.add(csym_low)
            siblings.append(cand)
            if len(siblings) >= 14:
                break
        while len(siblings) < 12:
            cand = rng.choice(items)
            if cand["key"] != target["key"]:
                siblings.append(cand)

        # Fixed 12-entry archive index so there is zero index-length shortcut!
        if reg in (0, 1):
            idx_objs = [target] + siblings[:11]
            idx_items = [x["index_label"] for x in idx_objs]
            rng.shuffle(idx_items)
        else:
            idx_objs = siblings[:12]
            idx_items = [x["index_label"] for x in idx_objs]
            rng.shuffle(idx_items)

        # Fixed 3-block active 4K context so there is zero context-length shortcut!
        if reg == 0:
            ctx_items = [target] + siblings[:2]
            rng.shuffle(ctx_items)
            q_target = target
            y = (1.0, 0.0, 0.0)
        elif reg == 1:
            # Target is NOT in active 4K context, ONLY in MOUNTED ARCHIVE INDEX
            ctx_items = siblings[:3]
            q_target = target
            y = (0.0, 1.0, 0.0)
        else:
            # Target is a SAME-DOMAIN real item strictly absent from BOTH active 4K context and mounted archive index
            ctx_items = siblings[:3]
            present_keys = {x["key"] for x in idx_objs} | {x["key"] for x in ctx_items}
            present_syms = {x["symbol"].lower() for x in idx_objs} | {x["symbol"].lower() for x in ctx_items}
            present_blob = (
                "\n".join(idx_items)
                + "\n"
                + "\n".join(c["text"][:460] for c in ctx_items)
            ).lower()
            abs_t = None
            start_off = (idx_i * 7 + 13) % n_abs
            for step in range(min(n_abs, 200)):
                cand = absent_pool[(start_off + step) % n_abs]
                csym_low = cand["symbol"].lower()
                if cand["key"] in present_keys or csym_low in present_syms:
                    continue
                if csym_low in present_blob:
                    continue
                abs_t = cand
                break
            if abs_t is None:
                # Fallback scan without substring guard if pool is very tight
                for step in range(n_abs):
                    cand = absent_pool[(start_off + step) % n_abs]
                    if cand["key"] not in present_keys and cand["symbol"].lower() not in present_syms:
                        abs_t = cand
                        break
            assert abs_t is not None, f"Could not find disjoint absent target for {corpus_name}"
            q_target = abs_t
            y = (0.0, 0.0, 1.0)

        tmpl = question_templates[idx_i % len(question_templates)]
        question = tmpl.format(symbol=q_target["symbol"], path=q_target["path"])
        prompt = _format_prompt(
            corpus_tag=corpus_tag,
            index_entries=idx_items,
            context_blocks=[(c["path"], c["text"]) for c in ctx_items],
            question=question,
        )
        records.append({
            "id": f"{corpus_name}_{idx_i:04d}",
            "corpus": corpus_name,
            "regime": reg,
            "y_sufficient": y[0],
            "y_hop_flips": y[1],
            "y_escalate": y[2],
            "prompt": prompt,
        })
    return records


def load_five_pack_items(mined_blocks_json: Path) -> list[dict[str, str]]:
    raw = json.loads(mined_blocks_json.read_text(encoding="utf-8"))
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for blk in raw:
        txt = str(blk.get("text", "")).strip()
        rel = str(blk.get("rel_path", "")).strip()
        ns = str(blk.get("namespace", "five_pack")).strip()
        if len(txt) < 120 or not rel:
            continue
        sym = _extract_code_symbol(txt)
        if not sym:
            continue
        key = f"{ns}:{rel}:{sym}"
        if key in seen:
            continue
        seen.add(key)
        items.append({
            "key": key,
            "symbol": sym,
            "path": f"{ns}/{rel}",
            "index_label": f"{ns}/{rel} :: {sym}",
            "text": txt,
        })
    return items


def fetch_fineweb_edu_items(gate_c_suite_json: Path | None, n_docs: int = 800) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()

    if gate_c_suite_json is not None and gate_c_suite_json.is_file():
        d = json.loads(gate_c_suite_json.read_text(encoding="utf-8"))
        for row in d.get("matched_real_fineweb_prose", []):
            txt = str(row.get("text", "")).strip()
            topic = _extract_prose_topic(txt, str(row.get("url", "")))
            if topic and len(txt) >= 150 and topic not in seen:
                seen.add(topic)
                items.append({
                    "key": f"fw_gatec:{len(items)}",
                    "symbol": topic,
                    "path": f"fineweb_edu/{row.get('id', len(items))}",
                    "index_label": f"fineweb_edu/doc_{len(items):04d} :: {topic}",
                    "text": txt,
                })

    # Stream genuine FineWeb-Edu sample-10BT documents from HuggingFace Datasets Server API
    offset = 0
    while len(items) < n_docs and offset < 2500:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceFW/fineweb-edu&config=sample-10BT&split=train&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "kvhawk-v041-hop-probe"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            txt = str(row.get("text", "")).strip()
            if len(txt) < 220:
                continue
            topic = _extract_prose_topic(txt, str(row.get("url", "")))
            if not topic or topic in seen:
                continue
            seen.add(topic)
            items.append({
                "key": f"fw:{offset}:{len(items)}",
                "symbol": topic,
                "path": f"fineweb_edu/sample10bt_{len(items):04d}",
                "index_label": f"fineweb_edu/sample10bt_{len(items):04d} :: {topic}",
                "text": txt,
            })
            if len(items) >= n_docs:
                break
        offset += 100
    return items


def load_kvshare_arena_items(phase2_ws_json: Path) -> list[dict[str, str]]:
    raw = json.loads(phase2_ws_json.read_text(encoding="utf-8"))
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for ws_name, ws_obj in raw.get("working_sets", {}).items():
        cart = str(ws_obj.get("cartridge", ws_name))
        for i, blk in enumerate(ws_obj.get("blocks", [])):
            if isinstance(blk, dict):
                txt = str(blk.get("text", "")).strip()
                rel = str(blk.get("rel_path", f"blk_{i}")).strip()
            else:
                txt = str(blk).strip()
                rel = f"blk_{i}"
            if len(txt) < 120:
                continue
            sym = _extract_code_symbol(txt) or _extract_prose_topic(txt)
            if not sym:
                continue
            key = f"kvs:{ws_name}:{rel}:{sym}"
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "key": key,
                "symbol": sym,
                "path": f"kvshare/{cart}/{rel}",
                "index_label": f"kvshare/{cart}/{rel} :: {sym}",
                "text": txt,
            })
    return items


def load_axis_b_c_repo_items(prestage_repos_dir: Path) -> list[dict[str, str]]:
    """Extract strictly held-out C code/header blocks from pinned RustHawk repos (`cJSON`, `lua`, `redis`, `libexpat`)."""
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for repo in ("cJSON", "lua", "redis", "libexpat"):
        rdir = prestage_repos_dir / repo
        if not rdir.is_dir():
            continue
        for fp in sorted(rdir.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".c", ".h"):
                continue
            rel = fp.relative_to(rdir).as_posix()
            if rel.startswith(("deps/", "tests/", "test/", "examples/")):
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            # Slice into ~35-line real code blocks
            for start in range(0, len(lines), 35):
                chunk = "\n".join(lines[start : start + 35]).strip()
                if len(chunk) < 120:
                    continue
                sym = _extract_code_symbol(chunk)
                if not sym:
                    continue
                key = f"axisb:{repo}:{rel}:{sym}"
                if key in seen:
                    continue
                seen.add(key)
                items.append({
                    "key": key,
                    "symbol": sym,
                    "path": f"{repo}/{rel}:{start + 1}",
                    "index_label": f"{repo}/{rel} :: {sym}",
                    "text": chunk,
                })
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Build >= 2,500 real-corpus trajectory JSONLs for WSM Hop Probe Proof #2.")
    ap.add_argument("--mined-blocks-json", type=Path, required=True)
    ap.add_argument("--phase2-working-sets-json", type=Path, required=True)
    ap.add_argument("--prestage-repos-dir", type=Path, required=True)
    ap.add_argument("--gate-c-suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-fivepack", type=int, default=1050)
    ap.add_argument("--n-fineweb", type=int, default=750)
    ap.add_argument("--n-kvshare", type=int, default=420)
    ap.add_argument("--n-axis-b", type=int, default=420)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    five_items = load_five_pack_items(args.mined_blocks_json)
    fw_items = fetch_fineweb_edu_items(args.gate_c_suite_json, n_docs=max(500, args.n_fineweb))
    kvs_items_raw = load_kvshare_arena_items(args.phase2_working_sets_json)
    axisb_items_raw = load_axis_b_c_repo_items(args.prestage_repos_dir)

    # Strictly eliminate any symbol or text-prefix leakage between train (five_pack + fineweb_edu)
    # and held-out (kvshare_arena + axis_b_heldout) pools!
    train_syms = {x["symbol"].lower() for x in five_items} | {x["symbol"].lower() for x in fw_items}
    train_prefixes = {x["text"][:200] for x in five_items} | {x["text"][:200] for x in fw_items}
    kvs_items = [
        x for x in kvs_items_raw
        if x["symbol"].lower() not in train_syms and x["text"][:200] not in train_prefixes
    ]
    axisb_items = [
        x for x in axisb_items_raw
        if x["symbol"].lower() not in train_syms and x["text"][:200] not in train_prefixes
    ]

    print(
        f"Loaded leak-free real items: five_pack={len(five_items)}, fineweb_edu={len(fw_items)}, "
        f"kvshare_arena={len(kvs_items)}, axis_b_heldout={len(axisb_items)}",
        flush=True,
    )

    code_qs = [
        "Explain the exact definition, parameters, and behavior of `{symbol}` in `{path}`.",
        "What constant value, type signature, or logic does `{symbol}` implement in `{path}`?",
        "Inspect `{symbol}` (from `{path}`) and summarize its core contract and edge-case handling.",
    ]
    prose_qs = [
        "Summarize the key factual explanation provided for `{symbol}`.",
        "According to the passage on `{symbol}`, what core principle or mechanism is described?",
        "What specific facts or definitions are stated about `{symbol}`?",
    ]
    kvs_qs = [
        "In the currently mounted KVShareArena session layer, what does `{symbol}` (`{path}`) specify?",
        "Using the shared `.kvlayer` blocks, report the exact implementation or rule of `{symbol}` in `{path}`.",
    ]
    axisb_qs = [
        "For C-to-Safe-Rust translation, give the exact C definition/macro contract of `{symbol}` in `{path}`.",
        "What exact bit-level, struct, or return-code semantics does C symbol `{symbol}` (`{path}`) require?",
    ]

    # ALL FOUR corpora use STRICTLY SAME-DOMAIN, DISJOINT-ITEM absent targets (`external_absent_targets=None`)
    # so there is ZERO cross-domain (code vs prose) shortcut in either train or held-out splits!
    datasets_out = {
        "five_pack.jsonl": _build_records_from_items(
            five_items, corpus_name="five_pack",
            corpus_tag="5-Pack Code Cartridge", n_target=args.n_fivepack, seed=args.seed + 1,
            question_templates=code_qs,
        ),
        "fineweb_edu.jsonl": _build_records_from_items(
            fw_items, corpus_name="fineweb_edu",
            corpus_tag="FineWeb-Edu Prose Archive", n_target=args.n_fineweb, seed=args.seed + 2,
            question_templates=prose_qs,
        ),
        "kvshare_arena.jsonl": _build_records_from_items(
            kvs_items, corpus_name="kvshare_arena",
            corpus_tag="KVShareArena Multi-Session Layer", n_target=args.n_kvshare, seed=args.seed + 3,
            question_templates=kvs_qs,
        ),
        "axis_b_heldout.jsonl": _build_records_from_items(
            axisb_items, corpus_name="axis_b_heldout",
            corpus_tag="Axis-B Held-Out C-to-Rust Archive", n_target=args.n_axis_b, seed=args.seed + 4,
            question_templates=axisb_qs,
        ),
    }

    heldout_syms = {x["symbol"].lower() for x in kvs_items} | {x["symbol"].lower() for x in axisb_items}
    heldout_prefixes = {x["text"][:200] for x in kvs_items} | {x["text"][:200] for x in axisb_items}
    assert len(train_syms & heldout_syms) == 0, "Train/held-out symbol overlap detected!"
    assert len(train_prefixes & heldout_prefixes) == 0, "Train/held-out text prefix overlap detected!"

    manifest: dict[str, Any] = {
        "total_trajectories": 0,
        "same_domain_absent_targets": True,
        "train_heldout_symbol_overlap": 0,
        "train_heldout_text_overlap": 0,
        "corpora": {},
    }
    for fname, recs in datasets_out.items():
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        c0 = sum(1 for r in recs if r["regime"] == 0)
        c1 = sum(1 for r in recs if r["regime"] == 1)
        c2 = sum(1 for r in recs if r["regime"] == 2)
        manifest["corpora"][fname] = {"n": len(recs), "sufficient": c0, "hop_flips": c1, "escalate": c2}
        manifest["total_trajectories"] += len(recs)
    (out_dir / "corpora_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("BUILT REAL HOP-PROBE CORPORA:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
