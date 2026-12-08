#!/usr/bin/env python3
"""Unified 5-Layer Omarchy + Linux-Omarchy `.kvimage` Cartridge Builder (0.00 CU, Zero-PyTorch CPU).

Architectural clarity:
  - Native `.kvimage` GPU KV-paging: stores content-addressed chunks and (on GPU) pages 3-bit
    Pre-RoPE KV tensors directly off NVMe into a local model's KV cache with zero prefill.
  - `kvhawk-mcp` (System-1 retrieval oracle): mounts this same portable `.kvimage` cartridge
    on local CPU (hybrid ONNX INT8 + lexical BM25/TLB + AST symbol graph + `< 1 MiB`
    `sidecar_v1/` retrieval expert) to serve sub-15ms cross-layer provenance to frontier models.

Indexes all 5 layers into ONE SHA-256-deduplicated `.kvimage` cartridge with explicit
per-block layer/namespace metadata:
  1. `linux-patches`  — `linux-omarchy` carried patch queue, `PKGBUILD`, and `config.x86_64`
  2. `omarchy`        — Omarchy OS scripts, configs, migrations, hardware rules, and docs
  3. `omarchy-pkgs`   — Omarchy package definitions & companion PKGBUILDs/patches
  4. `issues`         — Snapshotted Omarchy & Omarchy-pkgs GitHub issues/PRs
  5. `linux-upstream` — Pinned upstream Linux kernel tag source subtrees (C/H/Rust/Kconfig)

Zero hardcoded user home paths: configure via `KVHAWK_OMARCHY_WORK` or CLI flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from kvhawk.cartridge_sidecar import (
    MAX_SIDECAR_BYTES,
    SIDECAR_DIRNAME,
    AliasGraph,
    CartridgeQueryAdapter,
    CartridgeSidecarBundle,
)
from kvhawk.images import (
    KVIMAGE_SCHEMA,
    KVImageStore,
    compute_image_digest,
)
from kvhawk.mmap_store import open_mmap_snapshot, save_mmap_snapshot
from kvhawk.symbol_graph import SymbolGraphIndex
from kvhawk.tlb import NumpyTokenTLB
from kvhawk.workspace import BlockMeta, KVHawkWorkspace

LAYER_ORDER: tuple[str, ...] = (
    "linux-patches",
    "omarchy",
    "omarchy-pkgs",
    "issues",
    "linux-upstream",
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".c",
        ".h",
        ".rs",
        ".py",
        ".sh",
        ".bash",
        ".zsh",
        ".patch",
        ".diff",
        ".md",
        ".txt",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".conf",
        ".cfg",
        ".ini",
        ".service",
        ".timer",
        ".rules",
        ".hook",
        ".install",
        ".desktop",
        ".lua",
        ".qml",
        ".js",
        ".ts",
        ".css",
        ".bc",
        ".pl",
        ".awk",
    }
)

TEXT_BASENAMES: frozenset[str] = frozenset(
    {
        "PKGBUILD",
        "Makefile",
        "Kconfig",
        "Kbuild",
        "config.x86_64",
        "config.aarch64",
        "README",
        "LICENSE",
    }
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".kvhawk",
        "__pycache__",
        "node_modules",
        "target",
        "build_smoke",
        ".venv",
    }
)

_MAX_FILE_BYTES = 512 * 1024  # 512 KiB per source/patch/issue file


def default_work_root() -> Path:
    """Resolve portable default workspace root without hardcoded home paths."""
    env_root = os.environ.get("KVHAWK_OMARCHY_WORK", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (Path.home() / "kaggle-data" / "omarchy_work").resolve()


def _is_indexable_text_file(path: Path, max_file_bytes: int = _MAX_FILE_BYTES) -> bool:
    """Filter to real text/code/config/patch/issue/shebang files, rejecting binaries and signatures."""
    name = path.name
    if name.endswith(".sig") or name.endswith(".asc") or name.startswith("."):
        return False
    ext = path.suffix.lower()
    known_text = (ext in TEXT_EXTENSIONS) or (name in TEXT_BASENAMES) or name.startswith("Kconfig")
    if not known_text and ext != "":
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_size <= 0 or st.st_size > max_file_bytes:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(1024)
    except OSError:
        return False
    if b"\x00" in head:
        return False
    if not known_text:
        # Allow extensionless executable scripts (e.g. omarchy/bin/omarchy-hw-*) ONLY when they start with a shebang
        if not head.startswith(b"#!"):
            return False
    return True


def _extract_patch_touched_paths(linux_patches_dir: Path | None) -> set[str]:
    """Extract upstream relative paths touched by `linux-omarchy` carried patches."""
    touched: set[str] = set()
    if linux_patches_dir is None or not linux_patches_dir.is_dir():
        return touched
    pat = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
    for pf in sorted(linux_patches_dir.glob("*.patch")):
        try:
            txt = pf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in pat.finditer(txt):
            rel = m.group(1).strip()
            if rel and rel != "/dev/null":
                touched.add(rel)
    return touched


_PRIORITY_KERNEL_SUBSTRINGS: tuple[str, ...] = (
    "brcmfmac/pcie.c",
    "xhci-ring.c",
    "xhci.c",
    "sof_sdw.c",
    "alc269.c",
    "cs420x.c",
    "ucsi.c",
    "ucsi_acpi.c",
    "kernel/sched/fair.c",
    "kernel/sched/core.c",
    "kernel/sched/sched.h",
    "btintel_pcie.c",
    "pmf/util.c",
    "applesmc.c",
    "hid-magicmouse.c",
    "usb/core/message.c",
    "drivers/pci/quirks.c",
    "drivers/acpi/battery.c",
    "drivers/acpi/power.c",
)

_PRIORITY_ISSUE_IDS: tuple[str, ...] = (
    "_17124.md",
    "_20466.md",
    "_2180.md",
    "_3669.md",
    "_20071.md",
    "_20473.md",
    "_20361.md",
    "_19916.md",
    "_19125.md",
    "_13420.md",
    "_3769.md",
    "_3487.md",
    "_3683.md",
)


def _layer_priority_key(layer_name: str, rel: str) -> tuple[int, str]:
    """Deterministic per-layer priority ordering so critical OS/kernel/driver/package files are never starved."""
    if layer_name == "omarchy":
        if rel.startswith(("bin/omarchy-hw", "install/hardware/", "agents/skills/audio")):
            return (0, rel)
        if rel.startswith(("bin/omarchy-audio", "bin/omarchy-update", "bin/omarchy-setup", "config/", "etc/")):
            return (1, rel)
        if rel.startswith(("bin/omarchy-", "install/", "default/", "agents/")):
            return (2, rel)
        if rel.startswith(("migrations/", "shell/")):
            return (3, rel)
        return (4, rel)
    if layer_name == "omarchy-pkgs":
        # Scan pkgbuilds/linux-omarchy/ first so SHA-256 dedup against linux-patches runs cleanly
        # without consuming unique-file budget; then prioritize tests + diverse PKGBUILDs across all packages!
        if rel.startswith("pkgbuilds/linux-omarchy/"):
            return (0, rel)
        if rel.startswith("tests/"):
            return (1, rel)
        if rel.startswith("pkgbuilds/linux-omarchy-aarch64/") and any(
            k in rel for k in ("0110-bore", "0531-spi-cs42l43", "0515-xps13", "0680-wifi", "PKGBUILD")
        ):
            return (2, rel)
        if rel.startswith(
            (
                "pkgbuilds/linux-omarchy-eevdf/PKGBUILD",
                "pkgbuilds/linux-omarchy-bore/PKGBUILD",
                "pkgbuilds/dell-xps",
                "pkgbuilds/apple-",
                "pkgbuilds/brcmfmac",
                "pkgbuilds/intel-ipu7",
            )
        ):
            return (2, rel)
        if rel.endswith("/PKGBUILD"):
            if any(
                k in rel
                for k in (
                    "linux-omarchy",
                    "nvidia",
                    "alsa-",
                    "omarchy",
                    "audio",
                    "firmware",
                )
            ):
                return (3, rel)
            return (4, rel)
        if any(k in rel for k in ("audio", "firmware", "dkms", "ipu7", "kernel", "bluetooth", "wifi")):
            return (5, rel)
        return (6, rel)
    if layer_name == "issues":
        if any(rel.endswith(suf) for suf in _PRIORITY_ISSUE_IDS):
            return (0, rel)
        return (1, rel)
    return (0, rel)


def _walk_layer_candidates(
    layer_name: str,
    layer_root: Path,
    *,
    priority_rels: set[str] | None = None,
    max_file_bytes: int = _MAX_FILE_BYTES,
) -> list[tuple[str, Path]]:
    """Collect deterministic priority-ordered `(rel_path, abs_path)` pairs for one layer."""
    if not layer_root.exists():
        return []
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(layer_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith("."))
        dp = Path(dirpath)
        for fn in sorted(filenames):
            fp = dp / fn
            if not _is_indexable_text_file(fp, max_file_bytes=max_file_bytes):
                continue
            rel = fp.relative_to(layer_root).as_posix()
            # Keep issues layer focused on readable markdown snapshots when present
            if layer_name == "issues" and rel.endswith(".json") and (layer_root / "markdown").is_dir():
                continue
            found.append((rel, fp))

    if layer_name == "linux-upstream" and priority_rels:
        prio_dirs = {str(Path(r).parent) for r in priority_rels}

        def _up_key(item: tuple[str, Path]) -> tuple[int, str]:
            r = item[0]
            if any(r.endswith(s) for s in _PRIORITY_KERNEL_SUBSTRINGS):
                return (0, r)
            if r in priority_rels:
                return (1, r)
            if str(Path(r).parent) in prio_dirs:
                return (2, r)
            if r.startswith(("rust/", "tools/testing/kunit/")):
                return (3, r)
            return (4, r)

        return sorted(found, key=_up_key)

    return sorted(found, key=lambda item: _layer_priority_key(layer_name, item[0]))


def collect_deduplicated_layers(
    layer_dirs: dict[str, Path | None],
    *,
    max_files_per_layer: dict[str, int] | None = None,
    max_file_bytes: int = _MAX_FILE_BYTES,
) -> dict[str, Any]:
    """Scan all 5 layers and deduplicate identical file payloads by SHA-256.

    Per-layer `max_files_per_layer` caps UNIQUE staged files per layer so SHA-256
    duplicates across layers (e.g., `omarchy-pkgs/pkgbuilds/linux-omarchy/*` vs
    `linux-patches/*`) are cleanly deduplicated without starving unique packages.
    """
    priority_kernel_rels = _extract_patch_touched_paths(layer_dirs.get("linux-patches"))
    seen_sha: dict[str, str] = {}
    unique_records: list[dict[str, Any]] = []
    duplicate_aliases: list[dict[str, str]] = []
    layer_stats: dict[str, dict[str, int]] = {}
    total_scanned = 0
    dedup_bytes_saved = 0

    for layer in LAYER_ORDER:
        root = layer_dirs.get(layer)
        cap = (max_files_per_layer or {}).get(layer)
        l_scanned = 0
        l_unique = 0
        l_dedup = 0
        l_bytes = 0
        if root is not None and root.is_dir():
            cands = _walk_layer_candidates(
                layer,
                root,
                priority_rels=priority_kernel_rels if layer == "linux-upstream" else None,
                max_file_bytes=max_file_bytes,
            )
            for rel, fp in cands:
                if cap is not None and cap > 0 and l_unique >= cap:
                    break
                try:
                    raw = fp.read_bytes()
                except OSError:
                    continue
                total_scanned += 1
                l_scanned += 1
                sha = hashlib.sha256(raw).hexdigest()
                staged_rel = f"{layer}/{rel}"
                if sha in seen_sha:
                    l_dedup += 1
                    dedup_bytes_saved += len(raw)
                    duplicate_aliases.append(
                        {
                            "duplicate_rel": staged_rel,
                            "canonical_rel": seen_sha[sha],
                            "sha256": sha,
                        }
                    )
                    continue
                seen_sha[sha] = staged_rel
                l_unique += 1
                l_bytes += len(raw)
                unique_records.append(
                    {
                        "layer": layer,
                        "rel_path": rel,
                        "staged_rel": staged_rel,
                        "source_path": fp,
                        "sha256": sha,
                        "bytes": len(raw),
                    }
                )
        layer_stats[layer] = {
            "scanned_files": l_scanned,
            "unique_files": l_unique,
            "deduplicated_files": l_dedup,
            "unique_bytes": l_bytes,
        }

    return {
        "records": unique_records,
        "duplicate_aliases": duplicate_aliases,
        "layer_stats": layer_stats,
        "total_scanned": total_scanned,
        "total_unique": len(unique_records),
        "total_deduplicated": len(duplicate_aliases),
        "dedup_bytes_saved": dedup_bytes_saved,
        "priority_kernel_paths_count": len(priority_kernel_rels),
    }


_PATCH_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "patch",
        "fix",
        "add",
        "for",
        "the",
        "and",
        "with",
        "without",
        "from",
        "only",
        "after",
        "ignore",
        "missing",
        "clean",
        "give",
        "back",
        "quirk",
        "support",
        "driver",
        "wifi",
        "usb",
        "drm",
        "hda",
        "pci",
        "pcie",
        "acpi",
        "sched",
        "media",
        "sound",
        "linux",
        "kernel",
        "revert",
        "drop",
        "use",
        "default",
        "limit",
        "set",
        "check",
        "checks",
        "mode",
        "skip",
        "early",
        "exit",
        "flush",
        "allow",
        "avoid",
        "disable",
        "enable",
        "module",
        "core",
        "util",
        "common",
        "base",
        "main",
        "init",
        "sleep",
        "power",
        "clock",
        "reset",
        "debug",
        "cache",
        "trace",
        "display",
        "device",
        "platform",
        "open",
        "boot",
        "lockdown",
        "battery",
        "setup",
        "register",
        "hook",
        "bus",
    }
)


def _build_domain_alias_graph(records: list[dict[str, Any]]) -> AliasGraph:
    """Mine a compact, 100% corpus-derived cross-layer AliasGraph from staged patches, issues, and scripts."""
    expansions: dict[str, list[str]] = {}
    driver_targets: dict[str, list[str]] = {}

    def _add_edge(src: str, dst: str, *, max_per_key: int = 8) -> None:
        key = src.strip().lower()
        val = dst.strip()
        if not key or not val or key == val.lower():
            return
        bucket = expansions.setdefault(key, [])
        if val not in bucket and len(bucket) < max_per_key:
            bucket.append(val)

    pat_file = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
    pat_hunk_fn = re.compile(r"^@@ [^@]+ @@\s+(?:static\s+)?(?:inline\s+)?(?:[\w*]+\s+)*([A-Za-z_][A-Za-z0-9_]{4,})\s*\(", re.MULTILINE)
    pat_added_fn = re.compile(r"^\+(?:static\s+)?(?:inline\s+)?(?:void|int|bool|u32|u64|struct\s+\w+\s*\*)\s+([a-z][a-z0-9_]{5,})\s*\(", re.MULTILINE)
    pat_pci_pair = re.compile(r"SND_PCI_QUIRK\(\s*0x([0-9a-fA-F]{4})\s*,\s*0x([0-9a-fA-F]{4})")
    pat_dmi_sku = re.compile(r'DMI_EXACT_MATCH\(\s*DMI_PRODUCT_SKU\s*,\s*"([A-Za-z0-9_-]{3,16})"\s*\)')
    pat_cfg = re.compile(r"\b(CONFIG_[A-Z0-9_]{4,40})\b")

    # 1. Mine linux-patches/*.patch -> touched upstream files, C functions, PCI/DMI IDs, CONFIG_*, and driver stems
    patch_count = 0
    for rec in records:
        if rec["layer"] != "linux-patches" or not rec["rel_path"].endswith(".patch"):
            continue
        if patch_count >= 160:
            break
        patch_count += 1
        rel = rec["rel_path"]
        stem = Path(rel).stem
        try:
            txt = Path(rec["source_path"]).read_text(encoding="utf-8", errors="replace")[:16384]
        except OSError:
            continue

        touched_files: list[str] = []
        for m in pat_file.finditer(txt):
            tp = m.group(1).strip()
            if tp and tp != "/dev/null" and tp not in touched_files:
                touched_files.append(tp)
                _add_edge(stem, tp)
                _add_edge(Path(tp).name, rel)
                if len(touched_files) >= 4:
                    break

        hunk_fns: list[str] = []
        for pat_fn in (pat_added_fn, pat_hunk_fn):
            for m in pat_fn.finditer(txt):
                fn = m.group(1)
                if fn not in hunk_fns:
                    hunk_fns.append(fn)
                    _add_edge(fn, rel)
                    if touched_files:
                        _add_edge(fn, touched_files[0])
                    if len(hunk_fns) >= 6:
                        break

        # Mine driver/subsystem anchor tokens from the patch filename ONLY when grounded in a touched
        # upstream path component (e.g. brcmfmac, xhci, bore, adios, cs420x, applesmc, ucsi, sof)
        # so generic English words ("null", "iter", "sink") never pollute cross-layer links.
        touched_path_tokens: set[str] = set()
        for tp in touched_files:
            for seg in re.split(r"[/._-]+", tp.lower()):
                if len(seg) >= 3:
                    touched_path_tokens.add(seg)

        stem_tokens = [
            tok.lower()
            for tok in re.split(r"[-_]+", stem)
            if len(tok) >= 3 and not tok.isdigit() and tok.lower() not in _PATCH_STOP_TOKENS
        ]
        for tok in stem_tokens:
            if tok not in touched_path_tokens and not any(tok in seg for seg in touched_path_tokens if len(tok) >= 4):
                continue
            _add_edge(tok, rel)
            for tp in touched_files[:2]:
                _add_edge(tok, tp)
            for fn in hunk_fns[:2]:
                _add_edge(tok, fn)
            dt = driver_targets.setdefault(tok, [])
            for tgt in (rel, *touched_files[:1], *hunk_fns[:1]):
                if tgt not in dt and len(dt) < 6:
                    dt.append(tgt)

        # Mine PCI SSIDs, DMI SKUs, and CONFIG_* flags directly from patch bodies
        for m in pat_pci_pair.finditer(txt):
            ssid = f"{m.group(1).lower()}:{m.group(2).lower()}"
            _add_edge(ssid, rel)
            for tp in touched_files[:2]:
                _add_edge(ssid, tp)
        for m in pat_dmi_sku.finditer(txt):
            sku = m.group(1).lower()
            _add_edge(sku, rel)
            for tp in touched_files[:2]:
                _add_edge(sku, tp)
        for m in pat_cfg.finditer(txt):
            cfg = m.group(1)
            _add_edge(cfg, rel)
            for tp in touched_files[:1]:
                _add_edge(cfg, tp)

    # 1b. Mine PCI SSID quirks from staged upstream audio/driver files (e.g., 1028:0e53 in sof_sdw.c)
    for rec in records:
        if rec["layer"] != "linux-upstream" or not rec["rel_path"].endswith(".c"):
            continue
        try:
            txt = Path(rec["source_path"]).read_text(encoding="utf-8", errors="replace")[:65536]
        except OSError:
            continue
        if "SND_PCI_QUIRK(" not in txt:
            continue
        base_name = Path(rec["rel_path"]).name
        for m in pat_pci_pair.finditer(txt):
            ssid = f"{m.group(1).lower()}:{m.group(2).lower()}"
            dev_id = m.group(2).lower()
            _add_edge(ssid, rec["rel_path"])
            for p_rel in expansions.get(dev_id, ())[:2]:
                _add_edge(ssid, p_rel)
            for p_rel in expansions.get(base_name.lower(), ())[:2]:
                _add_edge(ssid, p_rel)

    # 2. Cross-link hardware model/chip tokens mined from issues/markdown/*.md titles & code spans
    #    to co-occurring mined kernel drivers (avoiding noisy prose matches in long issue bodies)
    pat_hw_model = re.compile(r"\b([A-Za-z]{2,8}[0-9]{3,6}[A-Za-z0-9]*)\b")
    pat_code_span = re.compile(r"`([^`\n]{3,48})`")
    known_drivers = {d for d in driver_targets if len(d) >= 4}
    for rec in records:
        if rec["layer"] != "issues":
            continue
        try:
            txt = Path(rec["source_path"]).read_text(encoding="utf-8", errors="replace")[:4096]
        except OSError:
            continue
        first_line = txt.splitlines()[0] if txt else ""
        code_spans = " ".join(pat_code_span.findall(txt)[:16])
        signal_text = f"{first_line} {code_spans}"
        low_signal = signal_text.lower()
        matched_drivers = [d for d in known_drivers if re.search(rf"\b{re.escape(d)}\b", low_signal)]
        if not matched_drivers:
            continue
        hw_models = {m.group(1).lower() for m in pat_hw_model.finditer(first_line)}
        for hw in sorted(hw_models)[:6]:
            if hw in _PATCH_STOP_TOKENS or len(hw) < 4:
                continue
            for drv in matched_drivers[:2]:
                for tgt in driver_targets.get(drv, ())[:3]:
                    _add_edge(hw, tgt)

    # 3. Cross-link Omarchy hardware scripts (omarchy/install/hardware/*, omarchy/bin/omarchy-hw*) to matching drivers
    for rec in records:
        if rec["layer"] != "omarchy":
            continue
        rel = rec["rel_path"]
        if not rel.startswith(("install/hardware/", "bin/omarchy-hw")):
            continue
        stem_toks = [t.lower() for t in re.split(r"[/._-]+", rel) if len(t) >= 4]
        for tok in stem_toks:
            if tok in known_drivers:
                _add_edge(tok, f"omarchy/{rel}")

    return AliasGraph(
        expansions=expansions,
        negative_filters=[".sig", ".asc", ".png", ".jpg", ".otf", ".ttf"],
    )


def _stamp_layer_namespaces(out_dir: Path, *, portable_repo_label: str = "omarchy-unified-5layer") -> dict[str, int]:
    """Rewrite chunk records, file stats, and symbol_graph.bin so every block carries its exact 5-layer namespace."""
    cache_man_path = out_dir / "cache_manifest.json"
    cache_man = json.loads(cache_man_path.read_text(encoding="utf-8"))
    snap = open_mmap_snapshot(out_dir, cache_man, BlockMeta)
    tlb = NumpyTokenTLB.load_mmap(
        out_dir,
        n_blocks=snap.n_records,
        block_size=int(cache_man.get("block_size", 511)),
        vocab_size=int(cache_man.get("vocab_size", 262144)),
        top_rare_per_block=int(cache_man.get("top_rare_per_block", 64)),
    )

    ns_counts: Counter[str] = Counter()
    blocks: list[BlockMeta] = []
    for bid in range(snap.n_records):
        bm = snap.get_block(bid)
        top = bm.rel_path.split("/", 1)[0] if "/" in bm.rel_path else "default"
        bm.namespace = top if top in LAYER_ORDER else "default"
        ns_counts[bm.namespace] += 1
        blocks.append(bm)

    dense_i8 = None if snap.dense_i8 is None else snap.dense_i8.copy()
    dense_sc = None if snap.dense_sc is None else snap.dense_sc.copy()
    file_stats = dict(snap.file_stats)
    for rel, fmeta in file_stats.items():
        top = rel.split("/", 1)[0] if "/" in rel else "default"
        if isinstance(fmeta, dict):
            fmeta["namespace"] = top if top in LAYER_ORDER else "default"

    # Copy TLB arrays to RAM and close all mmap handles before atomically rewriting snapshot files (Windows safe)
    tlb_mem = NumpyTokenTLB(
        all_toks_u32=None,
        vocab_size=tlb.vocab_size,
        top_rare_per_block=tlb.top_k,
    )
    tlb_mem.n_blocks = tlb.n_blocks
    tlb_mem.block_size = tlb.block_size
    tlb_mem.idf = tlb.idf.copy()
    tlb_mem.offsets = tlb.offsets.copy()
    tlb_mem.postings = tlb.postings.copy()
    tlb.close()
    snap.close()

    manifest_meta = dict(cache_man)
    manifest_meta["repo_path"] = portable_repo_label
    manifest_meta["namespaces"] = sorted(ns_counts.keys())
    save_mmap_snapshot(
        out_dir,
        blocks=blocks,
        dense_i8=dense_i8,
        dense_sc=dense_sc,
        tlb=tlb_mem,
        file_stats=file_stats,
        manifest_meta=manifest_meta,
    )

    # Also stamp exact 5-layer namespaces inside `symbol_graph.bin` so AST symbol/file lookups match
    sg_bin = out_dir / "symbol_graph.bin"
    if sg_bin.is_file():
        sg = SymbolGraphIndex()
        if sg.load(out_dir):
            new_nf: dict[tuple[str, str], list[int]] = {}
            for (_old_ns, rel), bids in sg.ns_file_to_bids.items():
                top = rel.split("/", 1)[0] if "/" in rel else "default"
                layer_ns = top if top in LAYER_ORDER else "default"
                new_nf[(layer_ns, rel)] = list(bids)
            sg.ns_file_to_bids = new_nf

            new_fi: dict[tuple[str, str], Any] = {}
            for (_old_ns, rel), imps in sg.file_imports.items():
                top = rel.split("/", 1)[0] if "/" in rel else "default"
                layer_ns = top if top in LAYER_ORDER else "default"
                new_fi[(layer_ns, rel)] = imps
            sg.file_imports = new_fi

            new_meta: dict[int, tuple[str, str, str, str, str]] = {}
            for bid, (rel, _old_ns, sym, scope, kind) in sg.bid_to_meta.items():
                top = rel.split("/", 1)[0] if "/" in rel else "default"
                layer_ns = top if top in LAYER_ORDER else "default"
                new_meta[bid] = (rel, layer_ns, sym, scope, kind)
            sg.bid_to_meta = new_meta
            sg.save_binary(sg_bin)

    return dict(sorted(ns_counts.items()))


def build_omarchy_kvimage(
    *,
    layer_dirs: dict[str, Path | None],
    output_dir: Path,
    ref: str = "omarchy-kernel:v0.5.0",
    mode: str = "hybrid_cpu",
    dense_max_tokens: int | None = 256,
    max_blocks: int = 12000,
    max_files_per_layer: dict[str, int] | None = None,
    adapter_rank: int = 16,
    tenant_salt: str | None = None,
) -> dict[str, Any]:
    """Build ONE SHA-256-deduplicated 5-layer `.kvimage` cartridge with `< 1 MiB` sidecar."""
    t0 = time.perf_counter()
    torch_loaded_before = "torch" in sys.modules
    out_dir = Path(output_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    dedup = collect_deduplicated_layers(
        layer_dirs,
        max_files_per_layer=max_files_per_layer,
    )
    if dedup["total_unique"] == 0:
        raise ValueError("No indexable text files found across the 5 configured layers.")

    stage_root = Path(tempfile.mkdtemp(prefix="kvhawk_omarchy_stage_", dir=str(out_dir.parent)))
    build_stage = Path(tempfile.mkdtemp(prefix="kvhawk_omarchy_img_", dir=str(out_dir.parent)))
    try:
        # Stage unique deduplicated files under <stage_root>/<layer>/<rel_path>.
        # Use hardlinks (same-FS zero disk overhead) with copy2 fallback because KVHawk's
        # IgnoreFirewall intentionally blocks symlinks escaping repo_path.
        for rec in dedup["records"]:
            dest_f = stage_root / rec["staged_rel"]
            dest_f.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(rec["source_path"], dest_f)
            except OSError:
                shutil.copy2(rec["source_path"], dest_f)

        ws = KVHawkWorkspace(
            repo_path=stage_root,
            mode=mode,
            dense_max_tokens=dense_max_tokens if mode == "hybrid_cpu" else None,
            persist=True,
            cache_dir=build_stage,
            watch=False,
            git_layers=False,
            secret_firewall=True,
            secret_policy="redact",
            ast_chunking=True,
            max_blocks=int(max_blocks),
        )
        try:
            st = ws.stats()
            embedder_model_id = str(getattr(getattr(ws, "_embedder", None), "model_id", "") or "lexical")
            embedder_dim = int(getattr(getattr(ws, "_embedder", None), "vector_dim", 0) or 384)
        finally:
            ws.close()

        # Drop transient rebuild blobs & workspace lockfile; stamp exact per-block 5-layer namespaces
        shutil.rmtree(build_stage / "blobs", ignore_errors=True)
        (build_stage / ".kvhawk.lock").unlink(missing_ok=True)
        namespace_block_counts = _stamp_layer_namespaces(build_stage)

        # Build & attach strict `< 1 MiB` Retrieval Expert Sidecar inside `sidecar_v1/`
        cache_man = json.loads((build_stage / "cache_manifest.json").read_text(encoding="utf-8"))
        v_dim = int(cache_man.get("vector_dim", 0)) or embedder_dim or 384
        eff_rank = max(1, min(int(adapter_rank), v_dim))
        emb_sha = hashlib.sha256(f"{embedder_model_id}:{v_dim}".encode("utf-8")).hexdigest()
        adapter = CartridgeQueryAdapter(
            dim=v_dim,
            rank=eff_rank,
            alpha=0.0,  # Identity-safe zero-drift query projection with hard cos >= 0.94 floor
            embedder_id=embedder_model_id,
            embedder_weight_sha256=emb_sha,
            score_mean=0.0,
            score_std=1.0,
            seed=50,
        )
        alias_graph = _build_domain_alias_graph(dedup["records"])
        sidecar_bundle = CartridgeSidecarBundle(
            cartridge_id=ref,
            query_adapter=adapter,
            alias_graph=alias_graph,
            metadata={
                "architecture_note": (
                    "System-1 retrieval expert sidecar (< 1 MiB) for kvhawk-mcp; "
                    "distinct from native .kvimage 3-bit Pre-RoPE GPU KV-paging."
                ),
                "layers": list(LAYER_ORDER),
                "namespace_block_counts": namespace_block_counts,
                "deduplicated_files": dedup["total_deduplicated"],
                "dedup_bytes_saved": dedup["dedup_bytes_saved"],
            },
        )
        sidecar_save_info = sidecar_bundle.save(
            build_stage / SIDECAR_DIRNAME,
            tenant_salt=tenant_salt,
            max_bytes=MAX_SIDECAR_BYTES,
        )

        # Write unified layer_manifest.json (dedup provenance + per-layer stats)
        layer_manifest = {
            "schema": "kvhawk.omarchy_layers/v1",
            "ref": ref,
            "layers": list(LAYER_ORDER),
            "layer_stats": dedup["layer_stats"],
            "namespace_block_counts": namespace_block_counts,
            "dedup": {
                "total_files_scanned": dedup["total_scanned"],
                "unique_files_staged": dedup["total_unique"],
                "deduplicated_files": dedup["total_deduplicated"],
                "dedup_bytes_saved": dedup["dedup_bytes_saved"],
                "duplicate_aliases_sample": dedup["duplicate_aliases"][:64],
            },
            "architecture_separation": {
                "native_kvimage_gpu_paging": "3-bit Pre-RoPE KV block paging off NVMe into local GPU model KV cache (zero prefill).",
                "kvhawk_mcp_system1_oracle": "Local CPU ONNX INT8 + lexical BM25/TLB + AST graph + <1 MiB sidecar_v1 retrieval oracle for frontier models.",
            },
            "zero_pytorch_ok": not (("torch" in sys.modules) and not torch_loaded_before),
        }
        (build_stage / "layer_manifest.json").write_text(
            json.dumps(layer_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Compute canonical `.kvimage` artifact SHA-256 inventory and write `image_manifest.json`
        files_sha, agg_sha = compute_image_digest(build_stage)
        total_bytes = sum((build_stage / fn).stat().st_size for fn in files_sha)
        name_part, tag_part = (ref.split(":", 1) if ":" in ref else (ref, "latest"))
        img_manifest = {
            "schema": KVIMAGE_SCHEMA,
            "name": name_part,
            "tag": tag_part,
            "ref": f"{name_part}:{tag_part}",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_name": "omarchy-unified-5layer",
            "commit_sha": None,
            "mode": str(st["mode"]),
            "model_id": str(cache_man.get("model_id", "none")),
            "vector_dim": int(cache_man.get("vector_dim", 0)),
            "quant_dtype": str(cache_man.get("quant_dtype", "none")),
            "max_tokens": int(cache_man.get("max_tokens", 0)),
            "block_size": int(cache_man.get("block_size", 511)),
            "chunker_version": str(cache_man.get("chunker_version", "line_v1")),
            "ast_parsed_files": int(st.get("ast_parsed_files", 0)),
            "n_files": int(st["n_files"]),
            "n_blocks": int(st["n_blocks"]),
            "n_symbols": int(st.get("n_symbols", 0)),
            "n_graph_edges": int(st.get("n_graph_edges", 0)),
            "namespaces": sorted(namespace_block_counts.keys()),
            "namespace_block_counts": namespace_block_counts,
            "sidecar_v1": {
                "dir": SIDECAR_DIRNAME,
                "total_bytes": int(sidecar_save_info["total_bytes"]),
                "max_bytes": MAX_SIDECAR_BYTES,
                "under_1mib": int(sidecar_save_info["total_bytes"]) <= MAX_SIDECAR_BYTES,
                "alias_terms": len(alias_graph.expansions),
                "alias_edges": sum(len(v) for v in alias_graph.expansions.values()),
                "adapter_dim": v_dim,
                "adapter_rank": eff_rank,
            },
            "dedup": {
                "total_files_scanned": dedup["total_scanned"],
                "unique_files_staged": dedup["total_unique"],
                "deduplicated_files": dedup["total_deduplicated"],
                "dedup_bytes_saved": dedup["dedup_bytes_saved"],
            },
            "total_bytes": int(total_bytes),
            "files_sha256": files_sha,
            "content_sha256": agg_sha,
        }
        (build_stage / "image_manifest.json").write_text(
            json.dumps(img_manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        # Atomic commit to out_dir with standard readable directory permissions
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.chmod(build_stage, 0o755)
        os.replace(build_stage, out_dir)
    except Exception:
        shutil.rmtree(build_stage, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    # Verify SHA-256 integrity of BOTH `.kvimage` and attached `sidecar_v1/`
    store = KVImageStore(out_dir.parent)
    verify_res = store.verify_image(out_dir)
    loaded_sidecar = CartridgeSidecarBundle.load(out_dir / SIDECAR_DIRNAME, tenant_salt=tenant_salt)

    if ("torch" in sys.modules) and not torch_loaded_before:
        raise RuntimeError("ZERO_PYTORCH_VIOLATION: torch was imported during CPU cartridge build")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "schema": "kvhawk.v050.omarchy_cartridge_build/v1",
        "output_dir": str(out_dir),
        "ref": img_manifest["ref"],
        "mode": img_manifest["mode"],
        "model_id": img_manifest["model_id"],
        "vector_dim": img_manifest["vector_dim"],
        "n_files": img_manifest["n_files"],
        "n_blocks": img_manifest["n_blocks"],
        "n_symbols": img_manifest["n_symbols"],
        "n_graph_edges": img_manifest["n_graph_edges"],
        "total_artifact_bytes": img_manifest["total_bytes"],
        "content_sha256": img_manifest["content_sha256"],
        "image_verified": bool(verify_res.get("verified", True)),
        "namespaces": img_manifest["namespaces"],
        "namespace_block_counts": namespace_block_counts,
        "layer_stats": dedup["layer_stats"],
        "dedup": img_manifest["dedup"],
        "sidecar_v1": {
            **img_manifest["sidecar_v1"],
            "loaded_cartridge_id": loaded_sidecar.cartridge_id,
            "verified_load": True,
        },
        "zero_pytorch_ok": not (("torch" in sys.modules) and not torch_loaded_before),
        "build_ms": elapsed_ms,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = default_work_root()
    p = argparse.ArgumentParser(
        description="Build unified 5-layer SHA-256-deduplicated omarchy-kernel.kvimage cartridge (0.00 CU CPU)."
    )
    p.add_argument("--work-root", type=Path, default=root, help="Base workspace dir (env: KVHAWK_OMARCHY_WORK).")
    p.add_argument("--omarchy-dir", type=Path, default=None, help="Path to omarchy repo checkout.")
    p.add_argument("--omarchy-pkgs-dir", type=Path, default=None, help="Path to omarchy-pkgs repo checkout.")
    p.add_argument("--linux-patches-dir", type=Path, default=None, help="Path to pkgbuilds/linux-omarchy.")
    p.add_argument("--linux-upstream-dir", type=Path, default=None, help="Path to pinned upstream Linux sparse checkout.")
    p.add_argument("--issues-dir", type=Path, default=None, help="Path to snapshotted issues directory.")
    p.add_argument("--output", type=Path, default=None, help="Output .kvimage directory path.")
    p.add_argument("--ref", type=str, default="omarchy-kernel:v0.5.0", help="Cartridge image ref.")
    p.add_argument("--mode", type=str, default="hybrid_cpu", choices=["hybrid_cpu", "lexical"], help="Index mode.")
    p.add_argument("--dense-max-tokens", type=int, default=256, help="ONNX INT8 max sequence length on CPU.")
    p.add_argument("--max-blocks", type=int, default=12000, help="Maximum indexed blocks across all 5 layers.")
    p.add_argument("--max-upstream-files", type=int, default=45, help="Cap on linux-upstream unique files (patch-touched prioritized first).")
    p.add_argument("--max-omarchy-files", type=int, default=180, help="Cap on omarchy unique files (hardware & bin/omarchy-hw prioritized first).")
    p.add_argument("--max-pkgs-files", type=int, default=220, help="Cap on omarchy-pkgs unique files (after SHA-256 dedup against linux-patches).")
    p.add_argument("--max-issues-files", type=int, default=150, help="Cap on issues files.")
    p.add_argument("--adapter-rank", type=int, default=16, help="Sidecar query micro-adapter rank.")
    p.add_argument("--tenant-salt", type=str, default=None, help="Optional HijackKV tenant isolation salt.")
    p.add_argument("--summary-out", type=Path, default=None, help="Optional path to write JSON build receipt.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    wr = args.work_root.expanduser().resolve()
    layer_dirs = {
        "linux-patches": (args.linux_patches_dir or (wr / "omarchy-pkgs" / "pkgbuilds" / "linux-omarchy")).resolve(),
        "omarchy": (args.omarchy_dir or (wr / "omarchy")).resolve(),
        "omarchy-pkgs": (args.omarchy_pkgs_dir or (wr / "omarchy-pkgs")).resolve(),
        "issues": (args.issues_dir or (wr / "issues")).resolve(),
        "linux-upstream": (args.linux_upstream_dir or (wr / "linux-upstream")).resolve(),
    }
    output_dir = (args.output or (wr / "omarchy-kernel.kvimage")).resolve()
    max_per_layer = {
        "linux-patches": 500,
        "omarchy": int(args.max_omarchy_files),
        "omarchy-pkgs": int(args.max_pkgs_files),
        "issues": int(args.max_issues_files),
        "linux-upstream": int(args.max_upstream_files),
    }
    receipt = build_omarchy_kvimage(
        layer_dirs=layer_dirs,
        output_dir=output_dir,
        ref=args.ref,
        mode=args.mode,
        dense_max_tokens=int(args.dense_max_tokens),
        max_blocks=int(args.max_blocks),
        max_files_per_layer=max_per_layer,
        adapter_rank=int(args.adapter_rank),
        tenant_salt=args.tenant_salt,
    )
    if "torch" in sys.modules:
        raise RuntimeError("ZERO_PYTORCH_VIOLATION: torch was imported during CLI cartridge build")
    if args.summary_out is not None:
        sp = args.summary_out.expanduser().resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
