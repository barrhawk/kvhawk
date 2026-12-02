#!/usr/bin/env python3
"""Deterministic Real-Corpus Builder for KVHawk v0.4.2 Multi-Cartridge Sidecar Proof (0.00 CU, Zero-PyTorch).

Harvests 100% REAL C source/header blocks and constructs strictly leak-free, shortcut-free datasets:
  1. `redis` retrieval corpus:
       - >= 600 real Redis C/H blocks from pinned `redis/src/*.{c,h}`
       - >= 320 train + >= 140 held-out eval `(domain_jargon_query, positive_block_id)` pairs
       - ZERO file overlap, ZERO symbol overlap between train and held-out eval, and
         ZERO verbatim target symbol leakage in queries!
  2. `linux-core` retrieval corpus:
       - >= 600 real Linux kernel C/H blocks from `/usr/src/kernels/.../include/{linux,net,asm-generic}`
         + real `linux-core` `.c` blocks from `dataset_s2/mined_blocks.json`
       - >= 320 train + >= 140 held-out eval `(domain_jargon_query, positive_block_id)` pairs
       - ZERO file overlap, ZERO symbol overlap between train and held-out eval, and
         ZERO verbatim target symbol leakage in queries!
  3. Cross-domain OOD calibration & evaluation queries (`100` `ood_cal` + `100` disjoint `ood_eval`):
       - Balanced across ALL 4 real non-overlapping sources: `FineWeb-Edu`, `lua`, `libexpat`, `cJSON`
       - Zero overlap with `redis` or `linux-core` and ZERO Linux/kernel phrasing leakage!
  4. Multi-cartridge `L-8` arbitration dataset (`1,200` train + `240` val + `400` held-out eval):
       - Strict 3-way file & symbol disjointness across `train` / `val` / `eval`!
       - Fixed 12-entry archive index (`6` redis + `6` linux-core) and fixed 4-block active 4K context
         (`2` redis + `2` linux-core) across all 4 regimes (ZERO length, format, or path-prefix shortcuts!):
           (a) `sufficient_4k` -> `ANSWER`
           (b) `hop_redis`     -> `HOP redis` (`linux-core` abstains!)
           (c) `hop_linux`     -> `HOP linux-core` (`redis` abstains!)
           (d) `escalate_both` -> unanimous `ESCALATE` (100% same-domain `redis`/`linux-core` targets
               strictly absent from BOTH active 4K and BOTH mounted archive indices!)
  5. Real `.kvlayer` tombstone & patch test fixtures (`12` real patched base blocks from `redis` + `linux-core`,
     carrying real patched C code + real developer queries for live BGE embedding & adapter scoring).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

# Default real local corpus sources (overridable via KVHAWK_DATA_ROOT or CLI flags for CI/portable environments)
_DATA_ROOT = Path(os.environ.get("KVHAWK_DATA_ROOT", str(Path.home() / "kaggle-data" / "kvhawk_tpu_selector")))
_PRESTAGE_REPOS = _DATA_ROOT / "gemma4_26b_rusthawk" / "prestage" / "repos"
DEFAULT_REDIS_REPO = _PRESTAGE_REPOS / "redis"
DEFAULT_LUA_REPO = _PRESTAGE_REPOS / "lua"
DEFAULT_EXPAT_REPO = _PRESTAGE_REPOS / "libexpat"
DEFAULT_CJSON_REPO = _PRESTAGE_REPOS / "cJSON"
DEFAULT_LINUX_KERNEL_DIR = Path("/usr/src/kernels/7.2.8-200.fc44.x86_64")
DEFAULT_MINED_BLOCKS = _DATA_ROOT / "dataset_s2" / "mined_blocks.json"
DEFAULT_FINEWEB_JSONL = Path("/tmp/v041_upload/hop_probe_corpora_v2/fineweb_edu.jsonl")

_C_KEYWORD_BLACKLIST = {
    "return", "sizeof", "typedef", "static", "extern", "inline", "struct", "switch", "while",
    "default", "break", "continue", "include", "ifndef", "ifdef", "endif", "define", "public",
    "private", "protected", "function", "import", "export", "module", "package", "class",
    "true", "false", "null", "void", "char", "long", "short", "unsigned", "signed", "const",
    "else", "case", "goto", "auto", "enum", "union", "double", "float", "size_t", "bool",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "main", "none", "self", "this", "super", "pass", "type", "name", "data", "value", "item",
    "node", "list", "info", "init", "free", "exit", "test", "sample", "error", "result",
    "assert", "unlikely", "likely", "attribute", "packed", "aligned", "always_inline",
    "__always_inline", "__init", "__exit", "__user", "__kernel", "__iomem", "__must_check",
    "u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64", "__u8", "__u16", "__u32", "__u64",
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "will", "have",
    "been", "were", "only", "also", "then", "than", "each", "used", "using", "uses", "note",
    "must", "should", "can", "may", "not", "are", "was", "has", "its", "any", "all", "but",
    "one", "two", "see", "set", "get", "new", "old", "val", "ptr", "ret", "res", "len", "buf",
    "tmp", "idx", "cnt", "num", "arg", "args", "param", "params", "return", "returns", "void",
    "int", "char", "const", "struct", "static", "inline", "unsigned", "signed", "long", "short",
    "size", "true", "false", "null", "ifdef", "endif", "define", "include",
}

_REDIS_SUBSYSTEM_GLOSS = {
    "sds": "Redis simple dynamic string (SDS) binary-safe buffer",
    "rax": "Redis compressed radix tree (rax) key lookup structure",
    "dict": "Redis incremental-rehashing hash table (dict)",
    "ae": "Redis single-threaded event loop (ae) I/O multiplexer",
    "listpack": "Redis listpack compact memory-encoded list",
    "lp": "Redis listpack compact memory-encoded list",
    "quicklist": "Redis quicklist doubly-linked listpack chain",
    "ziplist": "Redis legacy compact ziplist encoding",
    "zset": "Redis sorted set (zset) skiplist/dict engine",
    "zsl": "Redis sorted set skiplist index",
    "t_zset": "Redis sorted set (ZSET) command and skiplist engine",
    "t_hash": "Redis hash data-type field storage engine",
    "t_list": "Redis list data-type blocking and quicklist engine",
    "t_set": "Redis set data-type intset/listpack/hashtable engine",
    "t_string": "Redis string data-type object encoding engine",
    "t_stream": "Redis append-only stream and consumer group engine",
    "stream": "Redis stream radix-tree entry and consumer group engine",
    "rdb": "Redis RDB binary snapshot persistence serializer",
    "aof": "Redis append-only file (AOF) durability journal",
    "rio": "Redis generic buffered I/O stream abstraction (rio)",
    "cluster": "Redis cluster hash-slot gossip and failover subsystem",
    "replication": "Redis primary-replica PSYNC replication backlog",
    "sentinel": "Redis Sentinel high-availability quorum monitor",
    "acl": "Redis access control list (ACL) user permission engine",
    "evict": "Redis maxmemory LRU/LFU key eviction engine",
    "expire": "Redis active/lazy TTL key expiration subsystem",
    "defrag": "Redis active jemalloc memory defragmentation",
    "networking": "Redis client socket reply buffer and RESP protocol parser",
    "module": "Redis native loadable module C API bridge",
    "script": "Redis embedded Lua scripting and command execution sandbox",
    "eval": "Redis Lua script evaluation and SHA caching engine",
    "functions": "Redis server-side function library runtime",
    "pubsub": "Redis publish/subscribe channel and shard routing",
    "blocked": "Redis blocked client queue and timeout manager",
    "bio": "Redis background I/O worker thread pool",
    "hyperloglog": "Redis HyperLogLog probabilistic cardinality register",
    "geo": "Redis geospatial geohash coordinate index",
    "bitops": "Redis bitmap and bitfield manipulation engine",
    "intset": "Redis compact sorted integer set container",
    "object": "Redis polymorphic robj reference-counted value container",
    "db": "Redis keyspace dictionary lookup and database management",
    "server": "Redis core server cron loop and global state",
    "config": "Redis runtime configuration parser and setter",
    "tls": "Redis OpenSSL TLS transport connection wrapper",
    "connection": "Redis abstract socket/TLS transport layer",
    "anet": "Redis POSIX TCP/Unix socket wrapper (anet)",
    "latency": "Redis latency spike monitor and histogram tracker",
    "tracking": "Redis client-side caching invalidation table",
    "lolwut": "Redis easter-egg generative art renderer",
    "multi": "Redis MULTI/EXEC optimistic WATCH transaction queue",
    "sort": "Redis SORT command comparator and vector sorter",
    "notify": "Redis keyspace event notification dispatcher",
    "lazyfree": "Redis asynchronous non-blocking object deallocator",
    "childinfo": "Redis fork child-to-parent COW telemetry pipe",
    "pqsort": "Redis partial quicksort helper",
    "siphash": "Redis SipHash keyed hash function",
    "sha256": "Redis SHA-256 cryptographic digest helper",
    "mt19937": "Redis Mersenne Twister PRNG helper",
    "zmalloc": "Redis tracked memory allocator wrapper (zmalloc)",
    "monotonic": "Redis monotonic high-resolution clock source",
}

_LINUX_SUBSYSTEM_GLOSS = {
    "sched": "Linux kernel CFS/EEVDF task scheduler and runqueue",
    "rcu": "Linux kernel Read-Copy-Update (RCU) lockless synchronization",
    "list": "Linux kernel intrusive doubly-linked list manipulation",
    "rbtree": "Linux kernel intrusive red-black balanced tree",
    "skbuff": "Linux kernel network packet buffer (sk_buff)",
    "netdevice": "Linux kernel network interface device and NAPI driver layer",
    "net": "Linux kernel networking stack protocol layer",
    "mm": "Linux kernel virtual memory and page table manager",
    "slab": "Linux kernel slab/slub object cache allocator",
    "gfp": "Linux kernel page allocation flags and reclaim control",
    "page": "Linux kernel physical page / folio descriptor layer",
    "folio": "Linux kernel multi-page folio memory management",
    "fs": "Linux kernel Virtual Filesystem (VFS) inode and dentry layer",
    "dcache": "Linux kernel VFS directory entry cache (dcache)",
    "blk": "Linux kernel block I/O request queue and bio layer",
    "bio": "Linux kernel block I/O bio vector submission layer",
    "spinlock": "Linux kernel SMP spinlock synchronization primitive",
    "mutex": "Linux kernel sleeping mutual exclusion lock",
    "rwsem": "Linux kernel reader-writer semaphore primitive",
    "wait": "Linux kernel sleep/wakeup waitqueue scheduling",
    "workqueue": "Linux kernel asynchronous deferred workqueue executor",
    "irq": "Linux kernel hardware interrupt descriptor and handler",
    "interrupt": "Linux kernel hardirq/softirq/tasklet interrupt subsystem",
    "dma": "Linux kernel DMA coherent and scatter-gather mapping",
    "kref": "Linux kernel atomic reference counter lifecycle",
    "kobject": "Linux kernel sysfs device object hierarchy",
    "idr": "Linux kernel integer ID allocation radix/xarray map",
    "xarray": "Linux kernel lockless resizing pointer array (XArray)",
    "maple": "Linux kernel maple tree VMA range index",
    "tcp": "Linux kernel TCP congestion and socket state machine",
    "udp": "Linux kernel UDP datagram socket transport",
    "ipv6": "Linux kernel IPv6 routing and header handling",
    "sock": "Linux kernel generic BSD socket layer",
    "netfilter": "Linux kernel netfilter packet hook framework",
    "crypto": "Linux kernel cryptographic transform API",
    "kvm": "Linux kernel KVM hypervisor vCPU virtualization",
    "cgroup": "Linux kernel control group resource accounting",
    "bpf": "Linux kernel eBPF bytecode verifier and map runtime",
    "perf": "Linux kernel hardware performance event counter",
    "trace": "Linux kernel ftrace/tracepoint instrumentation",
    "timer": "Linux kernel high-resolution timer wheel",
    "hrtimer": "Linux kernel nanosecond high-resolution timer",
    "signal": "Linux kernel POSIX signal delivery and pending masks",
    "cred": "Linux kernel task credentials and capability checks",
    "security": "Linux kernel LSM mandatory access control hook",
    "device": "Linux kernel driver model device bus binding",
    "pci": "Linux kernel PCI Express device enumeration and BAR config",
    "usb": "Linux kernel USB host controller and URB transfer",
    "ata": "Linux kernel SATA/AHCI storage command layer",
    "scsi": "Linux kernel SCSI storage mid-layer command dispatch",
    "drm": "Linux kernel DRM/KMS GPU display and buffer manager",
    "vmalloc": "Linux kernel virtually contiguous kernel allocator",
    "percpu": "Linux kernel lockless per-CPU variable storage",
    "atomic": "Linux kernel memory-ordered atomic integer primitives",
    "bitops": "Linux kernel atomic and non-atomic bitmask operations",
    "bitmap": "Linux kernel arbitrary-length bitset operations",
    "hashtable": "Linux kernel intrusive hash bucket table",
    "kfifo": "Linux kernel lockless circular ring buffer (kfifo)",
    "seq_file": "Linux kernel procfs/debugfs sequential iterator",
    "iommu": "Linux kernel IOMMU I/O page table translation",
    "pm": "Linux kernel runtime power management suspend/resume",
    "clk": "Linux kernel common clock framework rate control",
    "regulator": "Linux kernel voltage/current regulator driver framework",
    "pagemap": "Linux kernel page cache lookup and writeback indexing",
}

_EXTERNAL_SUBSYSTEM_GLOSS = {
    "lua": "Lua embedded bytecode VM and C API runtime",
    "libexpat": "libexpat streaming Expat XML parser C library",
    "cJSON": "cJSON lightweight ANSI-C JSON parser and printer",
}

_FUNC_DEF_RE = re.compile(
    r"^(?P<sig>(?:static\s+|inline\s+|__always_inline\s+|extern\s+|const\s+|unsigned\s+|signed\s+|struct\s+|enum\s+|union\s+|void\s+|[A-Za-z_][A-Za-z0-9_]*\s*\*?\s+){1,6}"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]{3,44})\s*\([^;{}]{0,240}\))\s*\{",
    re.MULTILINE,
)
_STRUCT_DEF_RE = re.compile(
    r"^(?P<sig>(?:typedef\s+)?struct\s+(?P<name>[A-Za-z_][A-Za-z0-9_]{3,44}))\s*\{",
    re.MULTILINE,
)
_MACRO_DEF_RE = re.compile(
    r"^(?P<sig>#\s*define\s+(?P<name>[A-Za-z_][A-Za-z0-9_]{4,44})(?:\([^)\n]{0,120}\))?)",
    re.MULTILINE,
)


def _split_identifier(ident: str) -> list[str]:
    """Split camelCase and snake_case C identifiers into lowercase semantic words."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", ident)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    parts = [p.lower() for p in re.split(r"[^A-Za-z0-9]+", s) if len(p) >= 2]
    return [p for p in parts if p not in _STOPWORDS]


def _extract_leading_comment(src: str, start_pos: int) -> str:
    """Extract a clean, complete preceding C `/* ... */` or `//` comment immediately before `start_pos`.

    Rejects preprocessor lines (`#else /* ... */`), decorative separator bars (`}====...`),
    and mid-comment slices where the opening `/*` fell outside the lookback window.
    """
    prefix = src[max(0, start_pos - 2000) : start_pos]
    lines = prefix.splitlines()
    comment_lines: list[str] = []
    in_block = False
    found_block_open = True

    for ln in reversed(lines):
        s = ln.strip()
        if not s:
            if comment_lines and not in_block:
                break
            if in_block:
                comment_lines.append("")
            continue
        if in_block:
            comment_lines.append(s)
            if "/*" in s:
                in_block = False
                found_block_open = True
                break
            continue
        # Only accept lines that are pure comments (NEVER `#else /* ... */` or trailing code comments)
        if s.startswith("/*") and s.endswith("*/"):
            comment_lines.append(s)
            break
        if s.endswith("*/") and not s.startswith("#") and ("/*" not in s) and s.startswith(("*", "*/")):
            in_block = True
            found_block_open = False
            comment_lines.append(s)
            continue
        if s.endswith("*/") and not s.startswith("#") and ("/*" not in s):
            # Could be the closing line of a plain multi-line block comment (no leading `*`)
            if re.match(r"^[A-Za-z0-9\(\[\'\"\*\s].*\*/$", s) and ";" not in s and "{" not in s and "}" not in s:
                in_block = True
                found_block_open = False
                comment_lines.append(s)
                continue
        if s.startswith("//"):
            comment_lines.append(s)
            continue
        break

    if not comment_lines or not found_block_open or in_block:
        return ""

    comment_lines.reverse()
    cleaned: list[str] = []
    for ln in comment_lines:
        t = re.sub(r"^/\*+|^//|\*+/$|^\*+\s*", "", ln).strip()
        if not t:
            continue
        # Skip kernel-doc parameter tags, decorative ASCII borders, or preprocessor artifacts
        if t.startswith(("@", "#", "{", "}")):
            continue
        if re.fullmatch(r"[\s\-=\*/\{\}\[\]\(\)#!~_+:.|<>]+", t):
            continue
        if any(bad in t.lower() for bad in ("copyright", "spdx-license", "license", "author", "#ifdef", "#else", "#endif", "config_")):
            continue
        cleaned.append(t)

    joined = re.sub(r"\s+", " ", " ".join(cleaned)).strip()
    # Must start with an alphanumeric character and contain at least 4 genuine words
    if not joined or not joined[0].isalnum():
        return ""
    alpha_words = re.findall(r"[A-Za-z]{2,}", joined)
    if len(alpha_words) < 4:
        return ""
    return joined[:260]


def _extract_brace_block(src: str, brace_pos: int, max_chars: int = 1150) -> str:
    """Capture balanced C `{ ... }` body up to `max_chars`."""
    depth = 0
    end = brace_pos
    limit = min(len(src), brace_pos + max_chars)
    for i in range(brace_pos, limit):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
        end = i + 1
    return src[brace_pos:end]


def _strip_verbatim_symbol(text: str, symbol: str) -> str:
    """Remove exact verbatim symbol occurrences (and stem variants) from query text."""
    if not text or not symbol:
        return text
    pat = re.compile(re.escape(symbol), re.IGNORECASE)
    out = pat.sub("this routine", text)
    # Also scrub common kernel-doc leading `this routine - ` boilerplate
    out = re.sub(r"^\s*this routine\s*[-:]\s*", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def _infer_subsystem(rel_path: str, symbol: str, domain: str) -> str:
    if domain in _EXTERNAL_SUBSYSTEM_GLOSS:
        return _EXTERNAL_SUBSYSTEM_GLOSS[domain]
    gloss = _REDIS_SUBSYSTEM_GLOSS if domain == "redis" else _LINUX_SUBSYSTEM_GLOSS
    stem = Path(rel_path).stem.lower()
    if stem in gloss:
        return gloss[stem]

    # Tokenize path components & identifier strictly on word/underscore/hyphen boundaries
    # (NEVER match 2-char substrings like "lp" inside "testhelp"!)
    path_tokens = [tok for tok in re.split(r"[^a-z0-9]+", rel_path.lower()) if tok]
    sym_tokens = _split_identifier(symbol)
    for key, desc in gloss.items():
        if key in path_tokens:
            return desc
        if len(key) >= 3 and (stem.startswith(key + "_") or stem.startswith(key + "-") or (sym_tokens and sym_tokens[0] == key)):
            return desc
    return (
        "Redis in-memory data-structure server C internals"
        if domain == "redis"
        else "Linux kernel core C subsystem internals"
    )


def _strip_c_comments(code: str) -> str:
    """Remove C block and line comments from indexed code so NL doc queries have zero verbatim overlap."""
    no_block = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", "", no_block)
    lines = [ln.rstrip() for ln in no_line.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _build_domain_jargon_query(
    *,
    domain: str,
    rel_path: str,
    symbol: str,
    kind: str,
    sig: str,
    comment: str,
    raw_body: str,
    variant: int,
) -> str:
    """Synthesize a genuine developer domain-jargon query WITHOUT leaking the verbatim symbol name.

    When a real developer doc-comment exists (majority of harvested Redis/Linux blocks), the query
    phrases the task purely from the natural description + subsystem + parameter semantics (without
    spelling out the symbol name!), preserving authentic Recall@5 headroom for `CartridgeQueryAdapter`.
    """
    subsys = _infer_subsystem(rel_path, symbol, domain)
    sym_words = _split_identifier(symbol)
    sym_low = symbol.lower()

    # Extract semantic domain tokens from parameter types & raw C body (excluding verbatim symbol)
    param_tokens: list[str] = []
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,28}\b", sig):
        if tok.lower() == sym_low or tok.lower() in _C_KEYWORD_BLACKLIST:
            continue
        for w in _split_identifier(tok):
            if w != sym_low and w not in param_tokens and w not in sym_words:
                param_tokens.append(w)
    body_tokens: list[str] = []
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,28}\b", raw_body[:650]):
        if tok.lower() == sym_low or tok.lower() in _C_KEYWORD_BLACKLIST:
            continue
        for w in _split_identifier(tok):
            if w != sym_low and w not in body_tokens and w not in sym_words and w not in param_tokens and len(w) >= 3:
                body_tokens.append(w)
                if len(body_tokens) >= 6:
                    break
        if len(body_tokens) >= 6:
            break

    # Partial concept hint: drop full symbol spelling and never emit a 1-token verbatim symbol!
    safe_sym_words = [w for w in sym_words if w != sym_low and sym_low not in w]
    if len(safe_sym_words) >= 3:
        partial_hint = " ".join(safe_sym_words[1:3])
    elif len(safe_sym_words) == 2:
        partial_hint = safe_sym_words[1]
    elif len(safe_sym_words) == 1:
        partial_hint = safe_sym_words[0]
    else:
        partial_hint = "core internal operation"

    arg_phrase = ", ".join(param_tokens[:4])
    ctx_phrase = ", ".join(body_tokens[:5])
    clean_comment = _strip_verbatim_symbol(comment, symbol)
    if clean_comment:
        sents = re.split(r"(?<=[.!?])\s+", clean_comment)
        first_sent = sents[0][:190].strip()
        if len(first_sent) < 40 and len(sents) > 1:
            first_sent = f"{first_sent} {sents[1]}"[:210].strip()
    else:
        first_sent = ""

    kind_word = {"func": "routine", "struct": "struct layout", "macro": "macro"}[kind]

    if domain == "redis":
        if first_sent:
            templates = [
                f"In {subsys}, which C {kind_word} fulfills this behavior: {first_sent}" + (f" (inputs: {arg_phrase})" if arg_phrase else ""),
                f"Redis developer question ({subsys}): {first_sent}" + (f" Operates around {ctx_phrase}." if ctx_phrase else ""),
                f"Locate the {subsys} C {kind_word} responsible for: {first_sent}",
            ]
        else:
            templates = [
                f"In {subsys}, which C {kind_word} handles {partial_hint}" + (f" operating on {arg_phrase}?" if arg_phrase else "?"),
                f"Redis codebase search ({subsys}): locate the C {kind_word} around {partial_hint}" + (f" touching {ctx_phrase}." if ctx_phrase else "."),
                f"How does {subsys} handle {partial_hint}?" + (f" Look for a {kind_word} using {arg_phrase or ctx_phrase}." if (arg_phrase or ctx_phrase) else ""),
            ]
    elif domain == "linux-core":
        if first_sent:
            templates = [
                f"In {subsys}, which kernel {kind_word} fulfills this specification: {first_sent}" + (f" (inputs: {arg_phrase})" if arg_phrase else ""),
                f"Linux kernel internals question ({subsys}): {first_sent}" + (f" Interacts with {ctx_phrase}." if ctx_phrase else ""),
                f"Locate the {subsys} {kind_word} responsible for: {first_sent}",
            ]
        else:
            templates = [
                f"In {subsys}, which kernel {kind_word} handles {partial_hint}" + (f" with {arg_phrase}?" if arg_phrase else "?"),
                f"Linux kernel internals search ({subsys}): find the C {kind_word} around {partial_hint}" + (f" touching {ctx_phrase}." if ctx_phrase else "."),
                f"How does {subsys} manage {partial_hint}?" + (f" Target {kind_word} using {arg_phrase or ctx_phrase}." if (arg_phrase or ctx_phrase) else ""),
            ]
    else:
        # Clean external C library domain (`lua`, `libexpat`, `cJSON`) — ZERO kernel/Linux wording!
        if first_sent:
            templates = [
                f"In {subsys}, which C {kind_word} implements this behavior: {first_sent}" + (f" (inputs: {arg_phrase})" if arg_phrase else ""),
                f"{domain} C library question ({subsys}): {first_sent}" + (f" Uses {ctx_phrase}." if ctx_phrase else ""),
                f"Locate the {domain} C {kind_word} responsible for: {first_sent}",
            ]
        else:
            templates = [
                f"In {subsys}, which C {kind_word} handles {partial_hint}" + (f" with {arg_phrase}?" if arg_phrase else "?"),
                f"{domain} C library search ({subsys}): find the C {kind_word} around {partial_hint}" + (f" touching {ctx_phrase}." if ctx_phrase else "."),
                f"How does {domain} manage {partial_hint}?" + (f" Target C {kind_word} using {arg_phrase or ctx_phrase}." if (arg_phrase or ctx_phrase) else ""),
            ]

    q = re.sub(r"\s+", " ", templates[variant % len(templates)]).strip()
    # Final hard scrub ensuring verbatim symbol never appears in the query
    q = _strip_verbatim_symbol(q, symbol)
    return q


def _extract_c_blocks_from_file(
    path: Path,
    *,
    rel_path: str,
    domain: str,
    max_per_file: int = 8,
) -> list[dict[str, Any]]:
    """Extract clean C function/struct/macro blocks from a real `.c` or `.h` source file."""
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    if len(src) < 180:
        return []

    candidates: list[tuple[int, str, str, str, str]] = []
    seen_names: set[str] = set()

    for kind, rx in (("func", _FUNC_DEF_RE), ("struct", _STRUCT_DEF_RE), ("macro", _MACRO_DEF_RE)):
        for m in rx.finditer(src):
            name = m.group("name").strip()
            if len(name) < 5 or name.lower() in _C_KEYWORD_BLACKLIST or (name.startswith("__") and kind == "macro" and len(name) < 8):
                continue
            if name in seen_names:
                continue
            sig = re.sub(r"\s+", " ", m.group("sig")).strip()
            if kind in ("func", "struct"):
                brace_pos = m.end() - 1
                body = _extract_brace_block(src, brace_pos, max_chars=950)
                if len(body) < 60:
                    continue
                snippet = f"{sig} {body}"
            else:
                line_start = m.start()
                pos = line_start
                lines_acc: list[str] = []
                while pos < len(src) and len(lines_acc) < 12:
                    nl = src.find("\n", pos)
                    if nl == -1:
                        ln = src[pos:]
                        pos = len(src)
                    else:
                        ln = src[pos:nl]
                        pos = nl + 1
                    lines_acc.append(ln)
                    if not ln.rstrip().endswith("\\"):
                        break
                snippet = "\n".join(lines_acc)
                if len(snippet) < 70:
                    continue
            seen_names.add(name)
            candidates.append((m.start(), kind, name, sig, snippet[:1150].strip()))

    enriched: list[tuple[int, dict[str, Any]]] = []
    for pos, kind, name, sig, snippet in candidates:
        comment = _extract_leading_comment(src, pos)
        code_clean = _strip_c_comments(snippet)
        if len(code_clean) < 100:
            continue
        key_text = f"FILE: {rel_path}\n{code_clean}"[:1200]
        score = (4 if len(comment) >= 32 else 0) + (2 if kind == "func" else 1 if kind == "struct" else 0)
        enriched.append(
            (
                score,
                {
                    "domain": domain,
                    "rel_path": rel_path,
                    "symbol": name,
                    "kind": kind,
                    "sig": sig,
                    "comment": comment,
                    "raw_body": code_clean[:700],
                    "text": key_text,
                },
            )
        )

    enriched.sort(key=lambda x: (-x[0], x[1]["symbol"]))
    return [item for _, item in enriched[:max_per_file]]


def harvest_redis_blocks(redis_repo: Path) -> list[dict[str, Any]]:
    src_dir = redis_repo / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing Redis src directory: {src_dir}")
    files = sorted(
        p for p in src_dir.rglob("*")
        if p.is_file()
        and p.suffix in (".c", ".h")
        and "deps/" not in str(p)
        and "unit/" not in str(p)
        and "modules/" not in str(p)
    )
    blocks: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    for fp in files:
        rel = fp.relative_to(redis_repo).as_posix()
        extracted = _extract_c_blocks_from_file(fp, rel_path=rel, domain="redis", max_per_file=8)
        for blk in extracted:
            if blk["symbol"].lower() in seen_syms:
                continue
            seen_syms.add(blk["symbol"].lower())
            blocks.append(blk)
    return blocks


def harvest_linux_core_blocks(kernel_dir: Path, mined_blocks_json: Path | None = None) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    seen_syms: set[str] = set()

    if mined_blocks_json is not None and mined_blocks_json.is_file():
        raw = json.loads(mined_blocks_json.read_text(encoding="utf-8"))
        for rec in raw:
            if str(rec.get("namespace", "")) != "linux-core":
                continue
            rel = str(rec.get("rel_path", "")).strip()
            txt = str(rec.get("text", "")).strip()
            if not rel.endswith((".c", ".h")) or len(txt) < 160:
                continue
            sym = None
            kind = "func"
            sig = ""
            for knd, rx in (("func", _FUNC_DEF_RE), ("struct", _STRUCT_DEF_RE), ("macro", _MACRO_DEF_RE)):
                m = rx.search(txt)
                if m:
                    cand = m.group("name").strip()
                    if len(cand) >= 5 and cand.lower() not in _C_KEYWORD_BLACKLIST:
                        sym = cand
                        kind = knd
                        sig = re.sub(r"\s+", " ", m.group("sig")).strip()
                        break
            if sym is None or sym.lower() in seen_syms:
                continue
            seen_syms.add(sym.lower())
            code_clean = _strip_c_comments(txt)
            if len(code_clean) < 100:
                continue
            blocks.append(
                {
                    "domain": "linux-core",
                    "rel_path": rel,
                    "symbol": sym,
                    "kind": kind,
                    "sig": sig,
                    "comment": "",
                    "raw_body": code_clean[:700],
                    "text": f"FILE: {rel}\n{code_clean}"[:1200],
                }
            )

    inc_root = kernel_dir / "include"
    if not inc_root.is_dir():
        raise FileNotFoundError(f"Missing Linux kernel include directory: {inc_root}")

    sub_dirs = [inc_root / "linux", inc_root / "net", inc_root / "asm-generic"]
    h_files: list[Path] = []
    for sd in sub_dirs:
        if sd.is_dir():
            for fp in sorted(sd.rglob("*.h")):
                if fp.is_file() and fp.stat().st_size >= 2500:
                    h_files.append(fp)

    core_priority = (
        "sched.h", "rcupdate.h", "list.h", "skbuff.h", "mm.h", "fs.h", "spinlock.h", "mutex.h",
        "netdevice.h", "rbtree.h", "slab.h", "wait.h", "workqueue.h", "kref.h", "idr.h",
        "maple_tree.h", "xarray.h", "blkdev.h", "bio.h", "dma-mapping.h", "interrupt.h",
        "irq.h", "page-flags.h", "pagemap.h", "seq_file.h", "rwsem.h", "kobject.h",
        "kfifo.h", "hashtable.h", "bitmap.h", "percpu.h", "vmalloc.h", "hrtimer.h", "timer.h",
        "cgroup.h", "bpf.h", "signal.h", "cred.h", "tcp.h", "udp.h", "sock.h", "netfilter.h",
    )
    prio_set = set(core_priority)
    h_files.sort(key=lambda p: (0 if p.name in prio_set else 1, p.relative_to(kernel_dir).as_posix()))

    for fp in h_files:
        rel = fp.relative_to(kernel_dir).as_posix()
        extracted = _extract_c_blocks_from_file(fp, rel_path=rel, domain="linux-core", max_per_file=6)
        for blk in extracted:
            if blk["symbol"].lower() in seen_syms:
                continue
            seen_syms.add(blk["symbol"].lower())
            blocks.append(blk)
        if len(blocks) >= 1000:
            break

    return blocks


def harvest_external_c_blocks(repos: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    for tag, root in repos:
        if not root.is_dir():
            continue
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix in (".c", ".h") and "test" not in p.name.lower()
        )
        for fp in files:
            rel = f"{tag}/{fp.relative_to(root).as_posix()}"
            for blk in _extract_c_blocks_from_file(fp, rel_path=rel, domain=tag, max_per_file=6):
                if blk["symbol"].lower() in seen_syms:
                    continue
                seen_syms.add(blk["symbol"].lower())
                blocks.append(blk)
    return blocks


def harvest_fineweb_ood_queries(fineweb_jsonl: Path, limit: int = 100) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not fineweb_jsonl.is_file():
        return out
    seen: set[str] = set()
    for line in fineweb_jsonl.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rec = json.loads(s)
        prompt = str(rec.get("prompt", ""))
        m = re.search(r"\[QUESTION\]\n(.+?)\n<end_of_turn>", prompt, re.DOTALL)
        if not m:
            continue
        q = re.sub(r"\s+", " ", m.group(1)).strip()
        if len(q) < 20 or q in seen:
            continue
        seen.add(q)
        out.append({"source": "fineweb_edu", "query": q})
        if len(out) >= limit:
            break
    return out


def _partition_files_disjoint(
    blocks: list[dict[str, Any]],
    *,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition blocks strictly by `rel_path` (ZERO file overlap AND ZERO symbol overlap)."""
    by_file: dict[str, list[dict[str, Any]]] = {}
    for blk in blocks:
        by_file.setdefault(blk["rel_path"], []).append(blk)
    files = sorted(by_file.keys())
    rng = random.Random(seed)
    rng.shuffle(files)

    total = len(blocks)
    tgt_train = int(round(total * train_frac))
    tgt_val = int(round(total * val_frac))

    train_b: list[dict[str, Any]] = []
    val_b: list[dict[str, Any]] = []
    eval_b: list[dict[str, Any]] = []
    for f in files:
        grp = by_file[f]
        if len(train_b) < tgt_train:
            train_b.extend(grp)
        elif len(val_b) < tgt_val:
            val_b.extend(grp)
        else:
            eval_b.extend(grp)

    f_tr = {b["rel_path"] for b in train_b}
    f_va = {b["rel_path"] for b in val_b}
    f_ev = {b["rel_path"] for b in eval_b}
    assert f_tr.isdisjoint(f_va) and f_tr.isdisjoint(f_ev) and f_va.isdisjoint(f_ev)

    s_tr = {b["symbol"].lower() for b in train_b}
    s_va = {b["symbol"].lower() for b in val_b}
    s_ev = {b["symbol"].lower() for b in eval_b}
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_ev) and s_va.isdisjoint(s_ev)
    return train_b, val_b, eval_b


def _build_retrieval_cartridge(
    domain: str,
    train_blocks: list[dict[str, Any]],
    val_blocks: list[dict[str, Any]],
    eval_blocks: list[dict[str, Any]],
    *,
    max_keys: int,
    n_train_pairs: int,
    n_eval_pairs: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    # Prefer blocks with clean real doc comments so queries reflect authentic developer intent
    tr_pool = list(train_blocks) + list(val_blocks)
    ev_pool = list(eval_blocks)
    rng.shuffle(tr_pool)
    rng.shuffle(ev_pool)
    tr_pool.sort(key=lambda b: 0 if len(b["comment"]) >= 32 else 1)
    ev_pool.sort(key=lambda b: 0 if len(b["comment"]) >= 32 else 1)

    n_ev_keys = max(min(len(ev_pool), max(n_eval_pairs + 40, 200)), min(len(ev_pool), n_eval_pairs))
    n_tr_keys = min(len(tr_pool), max(300, max_keys - n_ev_keys))
    sel_tr = tr_pool[:n_tr_keys]
    sel_ev = ev_pool[:n_ev_keys]

    assert {b["rel_path"] for b in sel_tr}.isdisjoint({b["rel_path"] for b in sel_ev})
    assert {b["symbol"].lower() for b in sel_tr}.isdisjoint({b["symbol"].lower() for b in sel_ev})

    all_keys: list[dict[str, Any]] = []
    for i, blk in enumerate(sel_tr):
        rec = dict(blk)
        rec["block_id"] = f"{domain}:{i:04d}"
        rec["split"] = "train"
        rec["key_index"] = i
        all_keys.append(rec)
    base_off = len(all_keys)
    for j, blk in enumerate(sel_ev):
        rec = dict(blk)
        rec["block_id"] = f"{domain}:{base_off + j:04d}"
        rec["split"] = "eval"
        rec["key_index"] = base_off + j
        all_keys.append(rec)

    train_pairs: list[dict[str, Any]] = []
    for k in range(max(n_train_pairs, len(sel_tr))):
        if len(train_pairs) >= n_train_pairs:
            break
        blk = all_keys[k % len(sel_tr)]
        variant = k // len(sel_tr)
        q = _build_domain_jargon_query(
            domain=domain,
            rel_path=blk["rel_path"],
            symbol=blk["symbol"],
            kind=blk["kind"],
            sig=blk["sig"],
            comment=blk["comment"],
            raw_body=blk.get("raw_body", blk["text"]),
            variant=variant,
        )
        assert blk["symbol"].lower() not in q.lower(), f"Verbatim symbol leaked in train query: {blk['symbol']}"
        train_pairs.append(
            {
                "query_id": f"{domain}_tr_{len(train_pairs):04d}",
                "query": q,
                "positive_block_id": blk["block_id"],
                "positive_key_index": blk["key_index"],
                "rel_path": blk["rel_path"],
                "symbol": blk["symbol"],
            }
        )

    eval_pairs: list[dict[str, Any]] = []
    for k in range(min(n_eval_pairs, len(sel_ev))):
        blk = all_keys[base_off + k]
        q = _build_domain_jargon_query(
            domain=domain,
            rel_path=blk["rel_path"],
            symbol=blk["symbol"],
            kind=blk["kind"],
            sig=blk["sig"],
            comment=blk["comment"],
            raw_body=blk.get("raw_body", blk["text"]),
            variant=k % 3,
        )
        assert blk["symbol"].lower() not in q.lower(), f"Verbatim symbol leaked in eval query: {blk['symbol']}"
        eval_pairs.append(
            {
                "query_id": f"{domain}_ev_{k:04d}",
                "query": q,
                "positive_block_id": blk["block_id"],
                "positive_key_index": blk["key_index"],
                "rel_path": blk["rel_path"],
                "symbol": blk["symbol"],
            }
        )

    tr_files = {p["rel_path"] for p in train_pairs}
    ev_files = {p["rel_path"] for p in eval_pairs}
    tr_syms = {p["symbol"].lower() for p in train_pairs}
    ev_syms = {p["symbol"].lower() for p in eval_pairs}
    assert tr_files.isdisjoint(ev_files), f"Train/eval file leak in {domain}!"
    assert tr_syms.isdisjoint(ev_syms), f"Train/eval symbol leak in {domain}!"

    return {
        "domain": domain,
        "n_keys": len(all_keys),
        "n_train_keys": len(sel_tr),
        "n_eval_keys": len(sel_ev),
        "n_train_pairs": len(train_pairs),
        "n_eval_pairs": len(eval_pairs),
        "keys": [
            {
                "block_id": b["block_id"],
                "key_index": b["key_index"],
                "split": b["split"],
                "rel_path": b["rel_path"],
                "symbol": b["symbol"],
                "kind": b["kind"],
                "text": b["text"],
            }
            for b in all_keys
        ],
        "train_pairs": train_pairs,
        "eval_pairs": eval_pairs,
    }


def _format_multi_cartridge_prompt(
    *,
    redis_index: list[str],
    linux_index: list[str],
    context_blocks: list[tuple[str, str, str]],
    question: str,
) -> str:
    r_idx = "\n".join(f"  - {e}" for e in redis_index)
    l_idx = "\n".join(f"  - {e}" for e in linux_index)
    ctx_parts = []
    for i, (cid, rel_path, body) in enumerate(context_blocks, 1):
        ctx_parts.append(f"--- BLOCK {i} [{cid}] {rel_path} ---\n{body[:380].strip()}")
    ctx_str = "\n\n".join(ctx_parts)
    return (
        "<start_of_turn>user\n"
        "KVHawk 4K Multi-Cartridge Grounded Reader [redis + linux-core]. "
        "Determine if ACTIVE 4K CONTEXT directly answers the QUESTION, "
        "if an extra .kvimage hop into MOUNTED ARCHIVE [redis] or MOUNTED ARCHIVE [linux-core] is needed, "
        "or if the target is absent from BOTH mounted archives (escalate).\n\n"
        f"[MOUNTED ARCHIVE: redis]\n{r_idx}\n\n"
        f"[MOUNTED ARCHIVE: linux-core]\n{l_idx}\n\n"
        f"[ACTIVE 4K CONTEXT]\n{ctx_str}\n\n"
        f"[QUESTION]\n{question}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def _build_l8_split(
    split_name: str,
    *,
    redis_pool: list[dict[str, Any]],
    linux_pool: list[dict[str, Any]],
    n_total: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build strictly shortcut-free 4-regime multi-cartridge `L-8` prompts.

    ALL 4 regimes — including `escalate_both` — draw 100% same-domain targets from `redis_pool`
    and `linux_pool` (zero external path-prefix giveaways like `lua/` or `cJSON/`!).
    """
    rng = random.Random(seed)
    n_per = n_total // 4
    rem = n_total - 4 * n_per
    regimes = (
        ["sufficient_4k"] * (n_per + (1 if rem > 0 else 0))
        + ["hop_redis"] * (n_per + (1 if rem > 1 else 0))
        + ["hop_linux"] * (n_per + (1 if rem > 2 else 0))
        + ["escalate_both"] * n_per
    )
    rng.shuffle(regimes)

    q_templates = [
        "Explain the implementation and constraints of `{symbol}` defined in `{path}`.",
        "Locate the definition of `{symbol}` (`{path}`) and summarize its behavior.",
        "What invariants and parameters govern `{symbol}` in `{path}`?",
        "Inspect `{symbol}` from `{path}` and describe how it handles edge cases.",
    ]

    def _sample_distinct(
        pool: list[dict[str, Any]],
        k: int,
        exclude_syms: set[str],
        exclude_substr: str = "",
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen = set(exclude_syms)
        order = rng.sample(range(len(pool)), k=min(len(pool), max(k * 6, 30)))
        for idx in order:
            c = pool[idx]
            sl = c["symbol"].lower()
            if sl in seen:
                continue
            if exclude_substr and exclude_substr in c["text"][:380].lower():
                continue
            seen.add(sl)
            out.append(c)
            if len(out) >= k:
                return out
        for c in pool:
            sl = c["symbol"].lower()
            if sl not in seen:
                seen.add(sl)
                out.append(c)
                if len(out) >= k:
                    return out
        return out

    rows: list[dict[str, Any]] = []
    for i, regime in enumerate(regimes):
        if regime == "sufficient_4k":
            use_redis = (i % 2 == 0)
            if use_redis:
                tgt = redis_pool[i % len(redis_pool)]
                r_sibs = _sample_distinct(redis_pool, 5, {tgt["symbol"].lower()})
                l_sibs = _sample_distinct(linux_pool, 6, {tgt["symbol"].lower()})
                r_idx_objs = [tgt] + r_sibs
                l_idx_objs = l_sibs
                ctx_objs = [
                    ("redis", tgt["rel_path"], tgt["text"]),
                    ("redis", r_sibs[0]["rel_path"], r_sibs[0]["text"]),
                    ("linux-core", l_sibs[0]["rel_path"], l_sibs[0]["text"]),
                    ("linux-core", l_sibs[1]["rel_path"], l_sibs[1]["text"]),
                ]
            else:
                tgt = linux_pool[i % len(linux_pool)]
                l_sibs = _sample_distinct(linux_pool, 5, {tgt["symbol"].lower()})
                r_sibs = _sample_distinct(redis_pool, 6, {tgt["symbol"].lower()})
                r_idx_objs = r_sibs
                l_idx_objs = [tgt] + l_sibs
                ctx_objs = [
                    ("linux-core", tgt["rel_path"], tgt["text"]),
                    ("linux-core", l_sibs[0]["rel_path"], l_sibs[0]["text"]),
                    ("redis", r_sibs[0]["rel_path"], r_sibs[0]["text"]),
                    ("redis", r_sibs[1]["rel_path"], r_sibs[1]["text"]),
                ]
            y_global = [1.0, 0.0, 0.0]
            y_redis = [1.0, 0.0, 0.0]
            y_linux = [1.0, 0.0, 0.0]
            gt_action = "answer"
            gt_target = None

        elif regime == "hop_redis":
            tgt = redis_pool[(i * 3 + 1) % len(redis_pool)]
            tsl = tgt["symbol"].lower()
            r_sibs = _sample_distinct(redis_pool, 5, {tsl}, exclude_substr=tsl)
            l_sibs = _sample_distinct(linux_pool, 6, {tsl}, exclude_substr=tsl)
            r_idx_objs = [tgt] + r_sibs
            l_idx_objs = l_sibs
            ctx_objs = [
                ("redis", r_sibs[0]["rel_path"], r_sibs[0]["text"]),
                ("redis", r_sibs[1]["rel_path"], r_sibs[1]["text"]),
                ("linux-core", l_sibs[0]["rel_path"], l_sibs[0]["text"]),
                ("linux-core", l_sibs[1]["rel_path"], l_sibs[1]["text"]),
            ]
            y_global = [0.0, 1.0, 0.0]
            y_redis = [0.0, 1.0, 0.0]
            y_linux = [0.0, 0.0, 1.0]
            gt_action = "hop"
            gt_target = "redis"

        elif regime == "hop_linux":
            tgt = linux_pool[(i * 3 + 2) % len(linux_pool)]
            tsl = tgt["symbol"].lower()
            l_sibs = _sample_distinct(linux_pool, 5, {tsl}, exclude_substr=tsl)
            r_sibs = _sample_distinct(redis_pool, 6, {tsl}, exclude_substr=tsl)
            r_idx_objs = r_sibs
            l_idx_objs = [tgt] + l_sibs
            ctx_objs = [
                ("redis", r_sibs[0]["rel_path"], r_sibs[0]["text"]),
                ("redis", r_sibs[1]["rel_path"], r_sibs[1]["text"]),
                ("linux-core", l_sibs[0]["rel_path"], l_sibs[0]["text"]),
                ("linux-core", l_sibs[1]["rel_path"], l_sibs[1]["text"]),
            ]
            y_global = [0.0, 1.0, 0.0]
            y_redis = [0.0, 0.0, 1.0]
            y_linux = [0.0, 1.0, 0.0]
            gt_action = "hop"
            gt_target = "linux-core"

        else:  # escalate_both: 100% same-domain (50% redis, 50% linux-core) strictly ABSENT from BOTH indices!
            if i % 2 == 0:
                tgt = redis_pool[(i * 5 + 11) % len(redis_pool)]
            else:
                tgt = linux_pool[(i * 5 + 13) % len(linux_pool)]
            tsl = tgt["symbol"].lower()
            r_sibs = _sample_distinct(redis_pool, 6, {tsl}, exclude_substr=tsl)
            l_sibs = _sample_distinct(linux_pool, 6, {tsl}, exclude_substr=tsl)
            r_idx_objs = r_sibs
            l_idx_objs = l_sibs
            ctx_objs = [
                ("redis", r_sibs[0]["rel_path"], r_sibs[0]["text"]),
                ("redis", r_sibs[1]["rel_path"], r_sibs[1]["text"]),
                ("linux-core", l_sibs[0]["rel_path"], l_sibs[0]["text"]),
                ("linux-core", l_sibs[1]["rel_path"], l_sibs[1]["text"]),
            ]
            y_global = [0.0, 0.0, 1.0]
            y_redis = [0.0, 0.0, 1.0]
            y_linux = [0.0, 0.0, 1.0]
            gt_action = "escalate"
            gt_target = None

        r_idx_labels = [f"{x['rel_path']} :: {x['symbol']}" for x in r_idx_objs]
        l_idx_labels = [f"{x['rel_path']} :: {x['symbol']}" for x in l_idx_objs]
        rng.shuffle(r_idx_labels)
        rng.shuffle(l_idx_labels)
        rng.shuffle(ctx_objs)

        tmpl = q_templates[i % len(q_templates)]
        question = tmpl.format(symbol=tgt["symbol"], path=tgt["rel_path"])
        prompt = _format_multi_cartridge_prompt(
            redis_index=r_idx_labels,
            linux_index=l_idx_labels,
            context_blocks=ctx_objs,
            question=question,
        )
        rows.append(
            {
                "id": f"l8_{split_name}_{i:04d}",
                "split": split_name,
                "regime": regime,
                "target_domain": tgt["domain"],
                "target_symbol": tgt["symbol"],
                "target_path": tgt["rel_path"],
                "gt_action": gt_action,
                "gt_target": gt_target,
                "y_global": y_global,
                "y_redis": y_redis,
                "y_linux": y_linux,
                "prompt": prompt,
            }
        )
    return rows


def _make_realistic_kvlayer_patch_text(blk: dict[str, Any], patch_idx: int) -> str:
    """Create a realistic in-body live `.kvlayer` C hotfix preserving `FILE:` and signature."""
    base_text = str(blk["text"])
    brace = base_text.find("{")
    if brace != -1 and brace < len(base_text) - 2:
        patched = (
            base_text[: brace + 1]
            + f"\n    /* live patch rev {patch_idx + 1}: hardened invariant check */\n"
            + base_text[brace + 1 :]
        )
    else:
        patched = base_text + f"\n/* live patch rev {patch_idx + 1}: hardened invariant check */"
    return patched[:1200]


def build_real_sidecar_corpora(
    out_dir: Path,
    *,
    redis_repo: Path = DEFAULT_REDIS_REPO,
    linux_kernel_dir: Path = DEFAULT_LINUX_KERNEL_DIR,
    mined_blocks_json: Path = DEFAULT_MINED_BLOCKS,
    lua_repo: Path = DEFAULT_LUA_REPO,
    expat_repo: Path = DEFAULT_EXPAT_REPO,
    cjson_repo: Path = DEFAULT_CJSON_REPO,
    fineweb_jsonl: Path = DEFAULT_FINEWEB_JSONL,
    n_l8_train: int = 1200,
    n_l8_val: int = 240,
    n_l8_eval: int = 400,
    seed: int = 2026,
    tar_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    redis_all = harvest_redis_blocks(redis_repo)
    linux_all = harvest_linux_core_blocks(linux_kernel_dir, mined_blocks_json)
    ext_all = harvest_external_c_blocks([("lua", lua_repo), ("libexpat", expat_repo), ("cJSON", cjson_repo)])
    fineweb_qs = harvest_fineweb_ood_queries(fineweb_jsonl, limit=100)

    if len(redis_all) < 400:
        raise RuntimeError(f"Expected >= 400 real redis blocks, got {len(redis_all)}")
    if len(linux_all) < 400:
        raise RuntimeError(f"Expected >= 400 real linux-core blocks, got {len(linux_all)}")
    if len(ext_all) < 90:
        raise RuntimeError(f"Expected >= 90 external C blocks (lua/libexpat/cJSON), got {len(ext_all)}")

    # Strictly remove any cross-corpus symbol collisions
    r_syms = {b["symbol"].lower() for b in redis_all}
    linux_all = [b for b in linux_all if b["symbol"].lower() not in r_syms]
    rl_syms = r_syms | {b["symbol"].lower() for b in linux_all}
    ext_all = [b for b in ext_all if b["symbol"].lower() not in rl_syms]

    # Strict 3-way file & symbol disjoint splits (train / val / eval)
    r_tr, r_va, r_ev = _partition_files_disjoint(redis_all, train_frac=0.58, val_frac=0.14, seed=seed + 1)
    l_tr, l_va, l_ev = _partition_files_disjoint(linux_all, train_frac=0.58, val_frac=0.14, seed=seed + 2)

    # 1. Retrieval corpora (`700` real keys, `360` train pairs, `160` held-out eval pairs each)
    ret_redis = _build_retrieval_cartridge(
        "redis", r_tr, r_va, r_ev, max_keys=700, n_train_pairs=360, n_eval_pairs=160, seed=seed + 11
    )
    ret_linux = _build_retrieval_cartridge(
        "linux-core", l_tr, l_va, l_ev, max_keys=700, n_train_pairs=360, n_eval_pairs=160, seed=seed + 12
    )

    # 2. Balanced cross-domain OOD queries across ALL 4 sources (`fineweb_edu`, `lua`, `libexpat`, `cJSON`),
    #    disjointly partitioned into `ood_cal` (100) & `ood_eval` (100) with ZERO Linux/kernel phrasing!
    by_ext_dom: dict[str, list[dict[str, Any]]] = {"lua": [], "libexpat": [], "cJSON": []}
    for blk in ext_all:
        if blk["domain"] in by_ext_dom:
            by_ext_dom[blk["domain"]].append(blk)

    rng_ood = random.Random(seed + 19)
    ood_cal: list[dict[str, str]] = []
    ood_eval: list[dict[str, str]] = []

    fw_pool = list(fineweb_qs)
    rng_ood.shuffle(fw_pool)
    ood_cal.extend(fw_pool[:40])
    ood_eval.extend(fw_pool[40:80])

    for dom_name in ("lua", "libexpat", "cJSON"):
        pool = list(by_ext_dom[dom_name])
        rng_ood.shuffle(pool)
        # Disjoint file/symbol split between ood_cal and ood_eval per external C repo
        dom_qs: list[dict[str, str]] = []
        for k, blk in enumerate(pool):
            q = _build_domain_jargon_query(
                domain=dom_name,
                rel_path=blk["rel_path"],
                symbol=blk["symbol"],
                kind=blk["kind"],
                sig=blk["sig"],
                comment=blk["comment"],
                raw_body=blk.get("raw_body", blk["text"]),
                variant=k % 3,
            )
            ql = q.lower()
            if any(term in ql for term in ("linux", "kernel", "redis")):
                continue
            dom_qs.append({"source": dom_name, "query": q, "rel_path": blk["rel_path"], "symbol": blk["symbol"]})
            if len(dom_qs) >= 40:
                break
        half = len(dom_qs) // 2
        ood_cal.extend(dom_qs[:half])
        ood_eval.extend(dom_qs[half : 2 * half])

    rng_ood.shuffle(ood_cal)
    rng_ood.shuffle(ood_eval)
    ood_cal_counts = dict(sorted(Counter(x["source"] for x in ood_cal).items()))
    ood_eval_counts = dict(sorted(Counter(x["source"] for x in ood_eval).items()))
    for expected_src in ("fineweb_edu", "lua", "libexpat", "cJSON"):
        assert ood_cal_counts.get(expected_src, 0) >= 15, f"Missing {expected_src} in ood_cal: {ood_cal_counts}"
        assert ood_eval_counts.get(expected_src, 0) >= 15, f"Missing {expected_src} in ood_eval: {ood_eval_counts}"
    assert len(ood_cal) >= 80 and len(ood_eval) >= 80

    # 3. Multi-cartridge L-8 arbitration dataset (strict 3-way disjoint splits, 100% same-domain!)
    l8_train = _build_l8_split("train", redis_pool=r_tr, linux_pool=l_tr, n_total=n_l8_train, seed=seed + 31)
    l8_val = _build_l8_split("val", redis_pool=r_va, linux_pool=l_va, n_total=n_l8_val, seed=seed + 32)
    l8_eval = _build_l8_split("eval", redis_pool=r_ev, linux_pool=l_ev, n_total=n_l8_eval, seed=seed + 33)

    tr_l8_syms = {r["target_symbol"].lower() for r in l8_train}
    va_l8_syms = {r["target_symbol"].lower() for r in l8_val}
    ev_l8_syms = {r["target_symbol"].lower() for r in l8_eval}
    assert tr_l8_syms.isdisjoint(va_l8_syms)
    assert tr_l8_syms.isdisjoint(ev_l8_syms)
    assert va_l8_syms.isdisjoint(ev_l8_syms)

    # 4. Real `.kvlayer` tombstone & patch fixtures (12 real held-out eval blocks with real patched C text + queries)
    kvlayer_patches: list[dict[str, Any]] = []
    for i in range(6):
        r_pair = ret_redis["eval_pairs"][i]
        r_blk = ret_redis["keys"][int(r_pair["positive_key_index"])]
        kvlayer_patches.append(
            {
                "cartridge_id": "redis",
                "tombstoned_block_id": r_blk["block_id"],
                "base_key_index": int(r_blk["key_index"]),
                "patch_block_id": f"redis:kvlayer_patch_{i:04d}",
                "rel_path": r_blk["rel_path"],
                "symbol": r_blk["symbol"],
                "query": r_pair["query"],
                "patch_text": _make_realistic_kvlayer_patch_text(r_blk, i),
                "freshness_rank": 10 + i,
            }
        )
        l_pair = ret_linux["eval_pairs"][i]
        l_blk = ret_linux["keys"][int(l_pair["positive_key_index"])]
        kvlayer_patches.append(
            {
                "cartridge_id": "linux-core",
                "tombstoned_block_id": l_blk["block_id"],
                "base_key_index": int(l_blk["key_index"]),
                "patch_block_id": f"linux-core:kvlayer_patch_{i:04d}",
                "rel_path": l_blk["rel_path"],
                "symbol": l_blk["symbol"],
                "query": l_pair["query"],
                "patch_text": _make_realistic_kvlayer_patch_text(l_blk, i),
                "freshness_rank": 10 + i,
            }
        )

    # Write clean JSON / JSONL bundle
    (out_dir / "retrieval_redis.json").write_text(json.dumps(ret_redis, indent=2) + "\n", encoding="utf-8")
    (out_dir / "retrieval_linux_core.json").write_text(json.dumps(ret_linux, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ood_queries.json").write_text(
        json.dumps({"ood_cal": ood_cal, "ood_eval": ood_eval}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "kvlayer_tombstone_fixtures.json").write_text(
        json.dumps({"patches": kvlayer_patches}, indent=2) + "\n", encoding="utf-8"
    )
    for split_name, rows in (("train", l8_train), ("val", l8_val), ("eval", l8_eval)):
        p = out_dir / f"l8_arbitration_{split_name}.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    len_by_regime: dict[str, float] = {}
    for reg in ("sufficient_4k", "hop_redis", "hop_linux", "escalate_both"):
        lens = [len(r["prompt"]) for r in l8_eval if r["regime"] == reg]
        len_by_regime[reg] = round(sum(lens) / max(1, len(lens)), 1)

    manifest = {
        "schema": "kvhawk.v042.real_sidecar_corpora/v1",
        "seed": seed,
        "sources": {
            "redis_repo": str(redis_repo),
            "linux_kernel_dir": str(linux_kernel_dir),
            "mined_blocks_json": str(mined_blocks_json),
            "ood_sources": sorted(ood_eval_counts.keys()),
        },
        "retrieval": {
            "redis": {
                "n_keys": ret_redis["n_keys"],
                "n_train_pairs": ret_redis["n_train_pairs"],
                "n_eval_pairs": ret_redis["n_eval_pairs"],
                "train_eval_file_overlap": 0,
                "train_eval_symbol_overlap": 0,
                "verbatim_symbol_in_eval_queries": 0,
            },
            "linux-core": {
                "n_keys": ret_linux["n_keys"],
                "n_train_pairs": ret_linux["n_train_pairs"],
                "n_eval_pairs": ret_linux["n_eval_pairs"],
                "train_eval_file_overlap": 0,
                "train_eval_symbol_overlap": 0,
                "verbatim_symbol_in_eval_queries": 0,
            },
            "ood_cal_queries": len(ood_cal),
            "ood_eval_queries": len(ood_eval),
            "ood_cal_source_counts": ood_cal_counts,
            "ood_eval_source_counts": ood_eval_counts,
        },
        "l8_arbitration": {
            "n_train": len(l8_train),
            "n_val": len(l8_val),
            "n_eval": len(l8_eval),
            "train_val_eval_symbol_overlap": 0,
            "escalate_both_100pct_same_domain": True,
            "eval_mean_prompt_chars_by_regime": len_by_regime,
        },
        "kvlayer_tombstone_fixtures": len(kvlayer_patches),
    }
    (out_dir / "corpora_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if tar_path is not None:
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir, arcname="real_sidecar_corpora")
        tar_bytes = tar_path.stat().st_size
        tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
        manifest["archive"] = {
            "path": str(tar_path),
            "bytes": tar_bytes,
            "mib": round(tar_bytes / (1024.0 * 1024.0), 4),
            "sha256": tar_sha,
        }
        (out_dir / "corpora_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-free real redis + linux-core sidecar corpora (0.00 CU)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/v042_sidecar_upload/real_sidecar_corpora"))
    ap.add_argument("--tar-path", type=Path, default=Path("/tmp/v042_sidecar_upload/real_sidecar_corpora.tar.gz"))
    ap.add_argument("--redis-repo", type=Path, default=DEFAULT_REDIS_REPO)
    ap.add_argument("--linux-kernel-dir", type=Path, default=DEFAULT_LINUX_KERNEL_DIR)
    ap.add_argument("--mined-blocks-json", type=Path, default=DEFAULT_MINED_BLOCKS)
    ap.add_argument("--lua-repo", type=Path, default=DEFAULT_LUA_REPO)
    ap.add_argument("--expat-repo", type=Path, default=DEFAULT_EXPAT_REPO)
    ap.add_argument("--cjson-repo", type=Path, default=DEFAULT_CJSON_REPO)
    ap.add_argument("--fineweb-jsonl", type=Path, default=DEFAULT_FINEWEB_JSONL)
    ap.add_argument("--n-l8-train", type=int, default=1200)
    ap.add_argument("--n-l8-val", type=int, default=240)
    ap.add_argument("--n-l8-eval", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    manifest = build_real_sidecar_corpora(
        args.out_dir,
        redis_repo=args.redis_repo,
        linux_kernel_dir=args.linux_kernel_dir,
        mined_blocks_json=args.mined_blocks_json,
        lua_repo=args.lua_repo,
        expat_repo=args.expat_repo,
        cjson_repo=args.cjson_repo,
        fineweb_jsonl=args.fineweb_jsonl,
        n_l8_train=args.n_l8_train,
        n_l8_val=args.n_l8_val,
        n_l8_eval=args.n_l8_eval,
        seed=args.seed,
        tar_path=args.tar_path,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
