"""`kvhawk demo` -- the honest 60-second product story.

Tier A (default, Zero-PyTorch, CPU only):
  1. Mint: compile a real code repo into a SHA-256 verified `.kvimage` (one-time cold cost).
  2. Mount: a fresh workspace mounts the image from disk (no re-encode) -- this is the reuse.
  3. Ask: repeated symbol / caller / free-text queries against the mounted store, with p50s,
     each definition hit cross-checked against the source file on disk.
  4. Errata: a `.kvlayer` renames a function across every file that mentions it; re-query and
     count stale hits (must be 0); then LIFO-rollback and confirm the original answer returns.
  5. Tamper: (a) flip 1 byte inside the on-disk `.kvimage` -> SHA-256 verify + mount refuse it;
     (b) flip 1 byte inside a saved `.kvlayer` -> `load_layer` refuses it;
     (c) flip 1 bit in an in-memory BlockJack-signed block-table entry -> MAC lookup rejects it.

Tier B (`--gpu`, opt-in), default `--backend 3bit`: mint the repo into a REAL 3-bit pre-RoPE K==V `.kvimage`
on `google/gemma-4-26B-A4B-it` (W4A16 weights), restart cold in a fresh process, page the image in, answer 4
source-graded repo questions, and compare against a BF16 full-prefill baseline on the same GPU (TTFT, VRAM,
first-step logit parity). See `kvhawk/demo_tierb_3bit.py`. `--backend hf` keeps the older E2B HF bf16
DynamicCache prefix-reuse path. `--dry-run` builds and prints the exact plan without importing torch/transformers.

Nothing here imports torch/triton/transformers unless `--gpu` is passed without `--dry-run`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HONEST_CAVEAT = (
    "Caveat: the cold mint is a one-time cost; KVHawk is strongest on code repos (symbols, callers, "
    "errata) and still trails plain 8K RAG on multi-doc prose (LongBench-v2 Multi-Doc 46% vs 56%)."
)

# Default demo queries for the bundled target (the installed `kvhawk` package source itself).
DEFAULT_SYMBOLS = ("KVImageStore", "BlockJackMACGuard", "SymbolGraphIndex")
DEFAULT_CALLERS_OF = "verify_image"
DEFAULT_FREE_TEXT = "where is the layer checksum verified before a kvlayer is stacked"
DEFAULT_RENAME = ("compute_layer_digest", "compute_kvlayer_digest")


# --------------------------------------------------------------------------------------------
# Pretty, dependency-free terminal output
# --------------------------------------------------------------------------------------------
class _Out:
    def __init__(self, color: bool, stream=None):
        self.color = color
        self.stream = stream or sys.stdout
        self.lines: list[str] = []

    def _c(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.color else s

    def bold(self, s: str) -> str:
        return self._c("1", s)

    def green(self, s: str) -> str:
        return self._c("32", s)

    def red(self, s: str) -> str:
        return self._c("31", s)

    def yellow(self, s: str) -> str:
        return self._c("33", s)

    def dim(self, s: str) -> str:
        return self._c("2", s)

    def p(self, s: str = "") -> None:
        print(s, file=self.stream, flush=True)
        self.lines.append(re.sub(r"\033\[[0-9;]*m", "", s))

    def step(self, n: int, title: str) -> None:
        self.p("")
        self.p(self.bold(f"[{n}] {title}"))

    def ok(self, s: str) -> str:
        return self.green("PASS") + " " + s

    def bad(self, s: str) -> str:
        return self.red("FAIL") + " " + s


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _fmt_ms(v: float) -> str:
    if v >= 1000.0:
        return f"{v / 1000.0:.2f} s"
    if v >= 10.0:
        return f"{v:.1f} ms"
    return f"{v:.2f} ms"


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _p50(xs: list[float]) -> float:
    return float(statistics.median(xs)) if xs else 0.0


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


# --------------------------------------------------------------------------------------------
# Source-of-truth helpers (independent of the index; used to grade answers)
# --------------------------------------------------------------------------------------------
_TEXT_SUFFIXES = {".py", ".pyi", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx",
                  ".rs", ".go", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
                  ".java", ".kt", ".rb", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".sh"}

_CODE_SUFFIXES = frozenset({
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".rs", ".go", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx",
})

_SKIP_AUTOPICK_NAMES = frozenset({
    "main", "init", "new", "default", "constructor", "index", "setup", "close",
    "start", "stop", "open", "read", "write", "from", "into", "clone", "drop",
})


def _symbol_def_re(symbol: str) -> re.Pattern[str]:
    """Multi-language regex matching a definition line for `symbol` (Py, TS/JS, Rust, Go, C/C++)."""
    s = re.escape(symbol)
    alts = (
        # Python
        rf"(?:async\s+def|def|class)\s+{s}\b",
        # TS / JS (function, class, interface, type, enum, arrow/const fn)
        rf"(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(?:function\s*\*?|class|interface|type|enum)\s+{s}\b",
        rf"(?:export\s+)?(?:const|let|var)\s+{s}\s*(?::[^=\n]+)?=\s*(?:async\s+)?(?:\([^)\n]*\)\s*=>|function\b|[A-Za-z_]\w*\s*=>)",
        # Rust
        rf"(?:pub(?:\([^)\n]*\))?\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?(?:fn|struct|enum|trait|type)\s+{s}\b",
        # Go (func, method with receiver, type)
        rf"func\s+(?:\([^)\n]+\)\s+)?{s}\s*[\[(]",
        rf"type\s+{s}\b",
        # C / C++ (struct/class/enum/union and function/method definitions)
        rf"(?:class|struct|enum(?:\s+class)?|union)\s+{s}\b",
        rf"(?:(?:static|inline|virtual|extern|constexpr|explicit|const|unsigned|signed|struct|typename)\s+)*[A-Za-z_][A-Za-z0-9_:<>]*[\s*&]+(?:[A-Za-z_][A-Za-z0-9_]*::)?{s}\s*\([^;\n]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{{",
    )
    return re.compile(r"^\s*(?:" + "|".join(alts) + r")", re.M)


def _iter_source_files(repo: Path):
    for fp in sorted(repo.rglob("*")):
        if not fp.is_file() or fp.is_symlink():
            continue
        rel_parts = fp.relative_to(repo).parts
        if any(part.startswith(".") or part in ("__pycache__", "node_modules", "build", "dist") for part in rel_parts):
            continue
        if fp.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        yield fp


def _ground_truth_defs(repo: Path, symbol: str) -> list[tuple[str, int]]:
    """Return (rel_path, 1-based line) of every definition of `symbol` in the source tree (regex, not the index)."""
    pat = _symbol_def_re(symbol)
    out: list[tuple[str, int]] = []
    for fp in _iter_source_files(repo):
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            if pat.match(line):
                out.append((fp.relative_to(repo).as_posix(), i))
    return out


def _files_mentioning(repo: Path, word: str) -> dict[str, str]:
    pat = re.compile(rf"\b{re.escape(word)}\b")
    out: dict[str, str] = {}
    for fp in _iter_source_files(repo):
        try:
            txt = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if pat.search(txt):
            out[fp.relative_to(repo).as_posix()] = txt
    return out


def _hit_covers(hit: dict, truth: list[tuple[str, int]]) -> bool:
    for rel, line in truth:
        if hit.get("rel_path") == rel and int(hit.get("line_start", 0)) - 2 <= line <= int(hit.get("line_end", 0)) + 2:
            return True
    return False


def _def_hits(res: dict, symbol: str) -> list[dict]:
    """Hits that define `symbol`: AST block named after it, or a block whose text carries a multi-lang definition."""
    pat = _symbol_def_re(symbol)
    return [h for h in res.get("hits", []) if h.get("symbol_name") == symbol or pat.search(h.get("text") or "")]


def _extract_candidates_for_file(suffix: str, txt: str) -> list[tuple[str, bool]]:
    """Extract (symbol_name, is_callable) candidate definitions from a source file."""
    out: list[tuple[str, bool]] = []
    sfx = suffix.lower()
    if sfx == ".py":
        for m in re.finditer(r"^(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]{4,})\b", txt, re.M):
            out.append((m.group(2), m.group(1) != "class"))
    elif sfx in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
        for m in re.finditer(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(function\s*\*?|class|interface|type|enum)\s+([A-Za-z_][A-Za-z0-9_]{4,})\b",
            txt, re.M,
        ):
            out.append((m.group(2), m.group(1).startswith("function")))
        for m in re.finditer(
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*(?::[^=\n]+)?=\s*(?:async\s+)?(?:\([^)\n]*\)\s*=>|function\b|[A-Za-z_]\w*\s*=>)",
            txt, re.M,
        ):
            out.append((m.group(1), True))
    elif sfx == ".rs":
        for m in re.finditer(
            r"^\s*(?:pub(?:\([^)\n]*\))?\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?(fn|struct|enum|trait|type)\s+([A-Za-z_][A-Za-z0-9_]{4,})\b",
            txt, re.M,
        ):
            out.append((m.group(2), m.group(1) == "fn"))
    elif sfx == ".go":
        for m in re.finditer(r"^\s*func\s+(?:\([^)\n]+\)\s+)?([A-Za-z_][A-Za-z0-9_]{4,})\s*[\[(]", txt, re.M):
            out.append((m.group(1), True))
        for m in re.finditer(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]{4,})\s+(?:struct|interface)\b", txt, re.M):
            out.append((m.group(1), False))
    elif sfx in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
        _c_kw = {"if", "else", "for", "while", "switch", "return", "catch", "sizeof"}
        for m in re.finditer(r"^\s*(?:class|struct|enum(?:\s+class)?|union)\s+([A-Za-z_][A-Za-z0-9_]{4,})\s*(?::|\{)", txt, re.M):
            out.append((m.group(1), False))
        for m in re.finditer(
            r"^\s*(?:(?:static|inline|virtual|extern|constexpr|explicit|const|unsigned|signed|struct|typename)\s+)*"
            r"[A-Za-z_][A-Za-z0-9_:<>]*[\s*&]+(?:[A-Za-z_][A-Za-z0-9_]*::)?([A-Za-z_][A-Za-z0-9_]{4,})\s*\([^;\n]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{",
            txt, re.M,
        ):
            if m.group(1) not in _c_kw:
                out.append((m.group(1), True))
    return out


def _auto_pick_symbols(repo: Path, n: int = 3) -> tuple[list[str], str | None, tuple[str, str] | None]:
    """Pick demo symbols for an arbitrary repo (Python, TS/JS, Rust, Go, C/C++): defs referenced from >= 1 other file."""
    defs: dict[str, tuple[str, bool]] = {}  # name -> (rel_path, is_callable)
    texts: dict[str, str] = {}
    for fp in _iter_source_files(repo):
        if fp.suffix.lower() not in _CODE_SUFFIXES:
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = fp.relative_to(repo).as_posix()
        texts[rel] = txt
        for name, is_call in _extract_candidates_for_file(fp.suffix, txt):
            defs.setdefault(name, (rel, is_call))
    scored: list[tuple[int, int, str]] = []  # (users, is_callable_int, name)
    for name, (rel, is_call) in defs.items():
        if name.startswith("_") or name.lower().startswith("test") or name.lower() in _SKIP_AUTOPICK_NAMES:
            continue
        def_re = _symbol_def_re(name)
        n_def = sum(1 for t in texts.values() if def_re.search(t))
        if n_def != 1:
            continue
        users = sum(1 for r, t in texts.items() if r != rel and re.search(rf"\b{re.escape(name)}\b", t))
        if users:
            scored.append((users, 1 if is_call else 0, name))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    names = [nm for _, _, nm in scored]
    syms = names[:n]
    # Prefer a callable with cross-file callers for `callers_of`
    callable_names = [nm for _, is_c, nm in scored if is_c]
    callers_of = callable_names[0] if callable_names else (names[0] if names else None)
    rename = (names[n], names[n] + "_v2") if len(names) > n else ((names[0], names[0] + "_v2") if names else None)
    return syms, callers_of, rename


# --------------------------------------------------------------------------------------------
# Tier A
# --------------------------------------------------------------------------------------------
@dataclass
class TierAResult:
    repo: str
    mode: str
    mint_ms: float = 0.0
    mount_ms: float = 0.0
    n_files: int = 0
    n_blocks: int = 0
    n_symbols: int = 0
    n_graph_edges: int = 0
    n_tokens: int = 0
    image_bytes: int = 0
    queries: list[dict] = field(default_factory=list)
    first_query_ms: float = 0.0
    repeat_p50_ms: float = 0.0
    all_queries_correct: bool = False
    errata: dict = field(default_factory=dict)
    tamper: dict = field(default_factory=dict)
    total_ms: float = 0.0
    ok: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _poke_byte(path: Path, offset: int, value: int) -> None:
    """Overwrite one byte in place (no truncate, so it also works while the file is mmapped on Windows)."""
    with open(path, "r+b") as fh:
        fh.seek(offset)
        fh.write(bytes([value & 0xFF]))


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    r = fn()
    return r, _ms(t0)


def run_tier_a(
    repo: str | Path,
    *,
    symbols: list[str] | None = None,
    callers_of: str | None = None,
    free_text: str | None = None,
    rename: tuple[str, str] | None = None,
    repeats: int = 5,
    mode: str = "lexical",
    dense_model: str | None = None,
    store_dir: str | Path | None = None,
    keep: bool = False,
    out: _Out | None = None,
) -> TierAResult:
    from .images import KVImageStore
    from .kv_block_guard import BlockJackFaultError, BlockJackMACGuard, KVGuardInvariantError, KVGuardShadowVerifier
    from .workspace import KVHawkWorkspace

    out = out or _Out(color=False)
    repo_p = Path(repo).resolve()
    if not repo_p.is_dir():
        raise FileNotFoundError(f"demo repo not found: {repo_p}")
    is_default = symbols is None and rename is None and (repo_p / "workspace.py").is_file() and (repo_p / "kv_block_guard.py").is_file()
    if symbols is None or rename is None or callers_of is None:
        if is_default:
            symbols = list(symbols or DEFAULT_SYMBOLS)
            callers_of = callers_of or DEFAULT_CALLERS_OF
            free_text = free_text or DEFAULT_FREE_TEXT
            rename = rename or DEFAULT_RENAME
        else:
            a_syms, a_callers, a_rename = _auto_pick_symbols(repo_p)
            symbols = list(symbols or a_syms)
            callers_of = callers_of or a_callers
            rename = rename or a_rename
    if not symbols:
        raise ValueError("Could not find any symbols to query; pass --symbol explicitly.")
    free_text = free_text or f"where is {symbols[0]} implemented"

    res = TierAResult(repo=str(repo_p), mode=mode)
    t_all = time.perf_counter()
    own_store = store_dir is None
    store_root = Path(store_dir) if store_dir else Path(tempfile.mkdtemp(prefix="kvhawk_demo_store_"))
    ref = "demo:latest"
    ws = None
    try:
        # ---------------- [1] Mint ----------------
        out.step(1, f"Mint: compile {repo_p.name}/ into a verified .kvimage (one-time cold cost)")
        out.p(f"    repo   : {repo_p}")
        out.p(f"    mode   : {mode} (Zero-PyTorch CPU; tree-sitter AST chunks + token TLB + symbol graph)")
        store = KVImageStore(store_root)
        built, mint_ms = _timed(lambda: store.build_image(repo_p, ref, mode=mode, dense_model=dense_model))
        img_dir = Path(built["image_dir"])
        res.mint_ms = mint_ms
        res.n_files = int(built["n_files"])
        res.n_blocks = int(built["n_blocks"])
        res.n_symbols = int(built.get("n_symbols", 0))
        res.n_graph_edges = int(built.get("n_graph_edges", 0))
        res.image_bytes = _dir_bytes(img_dir)
        out.p(f"    minted : {res.n_files} files -> {res.n_blocks} AST/line blocks, "
              f"{res.n_symbols} symbols, {res.n_graph_edges} graph edges")
        out.p(f"    on disk: {_fmt_bytes(res.image_bytes)} in {len(built['files_sha256'])} SHA-256 pinned files "
              f"(digest {built['content_sha256'][:16]}...)")
        out.p(f"    time   : {out.bold(_fmt_ms(mint_ms))}  " + out.dim("(cold mint -- paid once per repo state)"))

        # ---------------- [2] Mount ----------------
        out.step(2, "Mount: a fresh workspace maps the image from disk (verify SHA-256, zero re-encode)")
        ws = KVHawkWorkspace(repo_path=None, mode=mode, dense_model=dense_model)
        m, mount_ms = _timed(lambda: ws.mount_image("root", ref, namespace="default", verify=True, store_dir=store_root))
        res.mount_ms = mount_ms
        n_tok = 0
        for bid in range(int(m["block_range"][0]), int(m["block_range"][1])):
            bm = ws.blocks[bid]
            n_tok += len(bm.token_ids) if bm is not None else 0
        res.n_tokens = n_tok
        out.p(f"    mounted {m['mounted_blocks']} blocks ({n_tok:,} indexed tokens), verified={m['verified']}, "
              f"reencoded_files={m['reencoded_files']}")
        out.p(f"    time   : {out.bold(_fmt_ms(mount_ms))}  vs mint {_fmt_ms(mint_ms)}  "
              f"-> {mint_ms / max(mount_ms, 1e-6):.0f}x cheaper to reuse than to rebuild")

        # ---------------- [3] Ask, repeatedly ----------------
        out.step(3, f"Ask: {len(symbols) + 2} questions x {repeats} rounds against the mounted store")
        q_specs: list[tuple[str, str, Callable[[], dict]]] = []
        for s in symbols:
            q_specs.append(("def", f"where is {s} defined?", (lambda s=s: ws.find_symbol(s))))
        if callers_of:
            q_specs.append(("callers", f"what calls {callers_of}()?", (lambda: ws.graph_neighbors(symbol=callers_of, direction="in", depth=1))))
        q_specs.append(("search", f"\"{free_text}\"", (lambda: ws.search(free_text, top_k=5))))

        all_correct = True
        first_lat: list[float] = []
        rep_lat: list[float] = []
        for kind, label, fn in q_specs:
            lats: list[float] = []
            r0 = None
            for i in range(max(1, repeats)):
                r, dt = _timed(fn)
                lats.append(dt)
                if i == 0:
                    r0 = r
            first_lat.append(lats[0])
            rep_lat.extend(lats[1:])
            q: dict[str, Any] = {"kind": kind, "question": label, "first_ms": round(lats[0], 3),
                                 "p50_ms": round(_p50(lats[1:] or lats), 3)}
            if kind == "def":
                sym = label.split(" ")[2]
                truth = _ground_truth_defs(repo_p, sym)
                dh = _def_hits(r0, sym)
                rank = dh[0]["rank"] if dh else None
                # Graded strictly: the rank-1 hit itself must cover the real definition line on disk.
                good = bool(dh) and bool(truth) and rank == 1 and _hit_covers(dh[0], truth)
                q.update({"answer": (f"{dh[0]['rel_path']}:{dh[0]['line_start']}-{dh[0]['line_end']}" if dh else None),
                          "rank": rank, "truth": [f"{a}:{b}" for a, b in truth], "correct": good, "block_id": dh[0]["block_id"] if dh else None})
                verdict = out.ok("matches source") if good else out.bad(f"truth={q['truth']}")
                out.p(f"    Q  {label:<44} -> {q['answer']} (rank {rank}/{r0['n_matches']})  {verdict}")
            elif kind == "callers":
                callers = sorted({(n.get("symbol_name") or n.get("enclosing_scope") or f"<module>:L{n.get('line_start')}",
                                   n.get("rel_path")) for n in r0.get("neighbors", [])})
                truth_files = set(_files_mentioning(repo_p, callers_of))
                good = bool(callers) and all(rel in truth_files for _s, rel in callers)
                q.update({"answer": [f"{s} ({rel})" for s, rel in callers], "correct": good})
                shown = ", ".join(q["answer"][:4]) + (" ..." if len(callers) > 4 else "")
                verdict = out.ok("every caller file really mentions it") if good else out.bad("caller not in source")
                out.p(f"    Q  {label:<44} -> {len(callers)} callers: {shown}  {verdict}")
            else:
                top = r0.get("hits", [])[:3]
                q.update({"answer": [f"{h['rel_path']}:{h['line_start']} {h.get('symbol_name') or ''}".strip() for h in top],
                          "correct": bool(top)})
                good = bool(top)
                out.p(f"    Q  {label}")
                for a in q["answer"]:
                    out.p(f"         -> {a}")
                out.p("         " + out.dim("(free-text BM25-style lexical ranking; shown, not graded)"))
            all_correct = all_correct and good
            res.queries.append(q)
            out.p(out.dim(f"         first {_fmt_ms(lats[0])} | repeat p50 {_fmt_ms(q['p50_ms'])} over {len(lats) - 1} repeats"))
        res.first_query_ms = round(_p50(first_lat), 3)
        res.repeat_p50_ms = round(_p50(rep_lat), 3)
        res.all_queries_correct = all_correct
        out.p(f"    => first-ask p50 {out.bold(_fmt_ms(res.first_query_ms))}, repeat-ask p50 {out.bold(_fmt_ms(res.repeat_p50_ms))} "
              f"(no re-mint; first call pays a one-time lazy symbol-graph warmup)")

        # ---------------- [4] Errata via .kvlayer ----------------
        errata: dict[str, Any] = {"applied": False}
        if rename:
            old, new = rename
            out.step(4, f"Errata: .kvlayer renames {old}() -> {new}() live, then rolls back")
            files = _files_mentioning(repo_p, old)
            pat = re.compile(rf"\b{re.escape(old)}\b")
            patched = {rel: pat.sub(new, txt) for rel, txt in files.items()}
            before = ws.find_symbol(old)
            before_def = _def_hits(before, old)
            out.p(f"    before : find_symbol({old}) -> "
                  f"{(before_def[0]['rel_path'] + ':' + str(before_def[0]['line_start'])) if before_def else 'none'}; "
                  f"{len(files)} files mention it: {', '.join(sorted(files))}")
            layer_dir = store_root / "layers" / "errata-rename"
            lr, commit_ms = _timed(lambda: ws.commit_layer("errata-rename", files=patched, layer_dir=layer_dir))
            out.p(f"    commit : +{lr['n_added_blocks']} blocks, {lr['n_shadowed_blocks']} stale blocks tombstoned, "
                  f"layer sha256 {lr['content_sha256'][:16]}...  in {out.bold(_fmt_ms(commit_ms))}")

            # Re-query through every read path and count anything that still carries the old fact.
            post_def_old = ws.find_symbol(old)
            post_def_new = ws.find_symbol(new)
            post_search_old = ws.search(old, top_k=20)
            post_graph_old = ws.graph_neighbors(symbol=old, direction="both")
            word_old = re.compile(rf"\b{re.escape(old)}\b")
            stale = []
            for h in post_search_old.get("hits", []):
                if h["block_id"] in ws.tombstones or word_old.search(h.get("text") or ""):
                    stale.append(("search", h["block_id"], h["rel_path"]))
            for h in post_def_old.get("hits", []):
                if h.get("symbol_name") == old or h["block_id"] in ws.tombstones or word_old.search(h.get("text") or ""):
                    stale.append(("find_symbol", h["block_id"], h["rel_path"]))
            for h in post_graph_old.get("seeds", []):
                if h.get("symbol_name") == old:
                    stale.append(("graph", h["block_id"], h["rel_path"]))
            new_def = _def_hits(post_def_new, new)
            new_def_re = _symbol_def_re(new)
            truth_new = [(rel, i) for rel, txt in patched.items() for i, line in enumerate(txt.splitlines(), 1)
                         if new_def_re.match(line)]
            new_ok = bool(new_def) and _hit_covers(new_def[0], truth_new) and str(new_def[0].get("source", "")).startswith("layer:")
            out.p(f"    after  : find_symbol({new}) -> "
                  f"{(new_def[0]['rel_path'] + ':' + str(new_def[0]['line_start']) + ' [' + new_def[0]['source'] + ']') if new_def else 'none'}  "
                  + (out.ok("served from the errata layer") if new_ok else out.bad("new name not found")))
            n_stale = len(stale)
            out.p(f"    stale  : {n_stale} hits still carry '{old}' across find_symbol + search(top-20) + graph  "
                  + (out.ok("zero stale leaks") if n_stale == 0 else out.bad(str(stale[:5]))))

            pr, pop_ms = _timed(lambda: ws.pop_layer("errata-rename"))
            rb_old = _def_hits(ws.find_symbol(old), old)
            rb_new = _def_hits(ws.find_symbol(new), new)
            rb_ok = bool(rb_old) and bool(before_def) and rb_old[0]["block_id"] == before_def[0]["block_id"] and not rb_new
            out.p(f"    rollback: popped {pr['unmounted_blocks']} blocks, restored {pr['restored_blocks']} in {out.bold(_fmt_ms(pop_ms))}; "
                  f"find_symbol({old}) -> same block {rb_old[0]['block_id'] if rb_old else None}, {new} -> {len(rb_new)} hits  "
                  + (out.ok("original answer restored") if rb_ok else out.bad("rollback mismatch")))
            errata = {"applied": True, "old": old, "new": new, "files_patched": sorted(files), "commit_ms": round(commit_ms, 3),
                      "added_blocks": lr["n_added_blocks"], "tombstoned_blocks": lr["n_shadowed_blocks"],
                      "new_answer": (f"{new_def[0]['rel_path']}:{new_def[0]['line_start']}" if new_def else None),
                      "new_answer_ok": new_ok, "stale_hits": n_stale, "stale_detail": stale[:10],
                      "rollback_ms": round(pop_ms, 3), "rollback_ok": rb_ok, "layer_dir": str(layer_dir),
                      "layer_sha256": lr["content_sha256"]}
        else:
            out.step(4, "Errata: skipped (no rename target found; pass --rename OLD:NEW)")
        res.errata = errata

        # ---------------- [5] Tamper ----------------
        out.step(5, "Tamper: flip bytes/bits and watch the integrity checks reject them")
        tamper: dict[str, Any] = {}
        # (a) on-disk .kvimage byte flip
        victim = img_dir / "string_pool.bin"
        if not victim.is_file():
            victim = max((f for f in img_dir.iterdir() if f.is_file() and f.suffix == ".bin"), key=lambda f: f.stat().st_size)
        raw = bytearray(victim.read_bytes())
        off = len(raw) // 2
        orig_byte = raw[off]
        raw[off] ^= 0x01
        _poke_byte(victim, off, raw[off])
        rejected_verify = rejected_mount = False
        err_msg = ""
        t0 = time.perf_counter()
        try:
            store.verify_image(ref)
        except ValueError as exc:
            rejected_verify = True
            err_msg = str(exc)
        verify_ms = _ms(t0)
        ws2 = KVHawkWorkspace(repo_path=None, mode=mode, dense_model=dense_model)
        try:
            ws2.mount_image("tampered", ref, namespace="t", verify=True, store_dir=store_root)
        except ValueError:
            rejected_mount = True
        finally:
            ws2.close()
        _poke_byte(victim, off, orig_byte)
        restored_ok = bool(store.verify_image(ref).get("verified"))
        short = err_msg.split(" in ")[0] if err_msg else "-"
        out.p(f"    (a) .kvimage : flipped 1 bit at byte {off:,} of {victim.name} on disk")
        out.p(f"        verify_image -> {short}  ({_fmt_ms(verify_ms)} full re-hash)  "
              + (out.ok("rejected") if rejected_verify else out.bad("NOT rejected")))
        out.p(f"        fresh mount  -> " + (out.ok("refused, nothing mounted") if rejected_mount else out.bad("mounted tampered image")))
        out.p(f"        byte restored -> verify OK again: {restored_ok}")
        tamper["image"] = {"file": victim.name, "offset": off, "rejected_verify": rejected_verify,
                           "rejected_mount": rejected_mount, "verify_ms": round(verify_ms, 3), "restored_ok": restored_ok}

        # (b) saved .kvlayer byte flip (re-load the saved errata layer first, untampered)
        if errata.get("applied"):
            layer_dir = Path(errata["layer_dir"])
            lr2, load_ms = _timed(lambda: ws.load_layer(layer_dir, verify=True))
            reload_ok = bool(_def_hits(ws.find_symbol(errata["new"]), errata["new"]))
            ws.pop_layer(lr2["name"])
            man_p = layer_dir / "layer_manifest.json"
            mtxt = man_p.read_text(encoding="utf-8")
            idx = mtxt.find(errata["new"], mtxt.find('"block_metas"'))
            # Flip one ASCII byte inside a stored block's text (JSON stays valid; the fact is now silently wrong).
            ch = mtxt[idx]
            mtxt_t = mtxt[:idx] + ("X" if ch != "X" else "Y") + mtxt[idx + 1:]
            man_p.write_text(mtxt_t, encoding="utf-8")
            layer_rejected = False
            lerr = ""
            t0 = time.perf_counter()
            try:
                ws.load_layer(layer_dir, verify=True)
            except ValueError as exc:
                layer_rejected = True
                lerr = str(exc).split(" for ")[0]
            lverify_ms = _ms(t0)
            man_p.write_text(mtxt, encoding="utf-8")
            out.p(f"    (b) .kvlayer : saved errata layer re-stacked verified in {_fmt_ms(load_ms)} (no re-encode, answer ok={reload_ok}); "
                  f"then 1 byte of a stored block's text edited")
            out.p(f"        load_layer -> {lerr or 'accepted'} ({_fmt_ms(lverify_ms)})  "
                  + (out.ok("rejected, stack untouched") if layer_rejected else out.bad("NOT rejected")))
            tamper["layer"] = {"reload_ms": round(load_ms, 3), "reload_ok": reload_ok,
                               "rejected": layer_rejected, "verify_ms": round(lverify_ms, 3)}

        # (c) BlockJack MAC + KVGuard over the mounted block table (in-memory)
        guard = BlockJackMACGuard()
        kvg = KVGuardShadowVerifier(initial_capacity=max(64, res.n_blocks))
        tenant = "demo-tenant"
        guard.register_tenant(tenant)
        slab = f"kvimage:{built['content_sha256'][:12]}"
        stride = 4  # bytes per uint32 token id in token_ids.bin
        cap = 512
        alloc = cap * stride
        n_bind = res.n_blocks
        t0 = time.perf_counter()
        for bid in range(n_bind):
            bm = ws.blocks.get(bid) if hasattr(ws.blocks, "get") else ws.blocks[bid]
            seq = min(cap, len(bm.token_ids) if bm is not None else 0)
            guard.bind_block_table_entry(tenant, bid, slab, (bid + 1) * alloc, seq, generation_id=1,
                                         capacity=cap, stride_bytes=stride, kv_guard=kvg, allocated_bytes=alloc)
        bind_ms = _ms(t0)
        lat_us: list[float] = []
        for bid in range(n_bind):
            t1 = time.perf_counter()
            guard.lookup_block_table_entry(tenant, bid, kv_guard=kvg)
            lat_us.append((time.perf_counter() - t1) * 1e6)
        target_bid = next((q["block_id"] for q in res.queries if q.get("block_id") is not None), 0)
        entry = guard.get_raw_block_table_entry(tenant, target_bid)
        entry.seq_len ^= 1 << 3  # simulated Rowhammer bit flip on the block-table entry
        bj_rejected = False
        fault = ""
        t1 = time.perf_counter()
        try:
            guard.lookup_block_table_entry(tenant, target_bid, kv_guard=kvg)
        except (BlockJackFaultError, KVGuardInvariantError) as exc:
            bj_rejected = True
            fault = getattr(exc, "fault_class", type(exc).__name__)
        reject_us = (time.perf_counter() - t1) * 1e6
        entry.seq_len ^= 1 << 3
        out.p(f"    (c) BlockJack: signed {n_bind} block-table entries (HMAC-SHA256 + KVGuard shadow) in {_fmt_ms(bind_ms)}; "
              f"verified lookup p50 {_p50(lat_us):.2f} us")
        out.p(f"        flipped bit 3 of seq_len on block {target_bid} (the '{symbols[0]}' answer) -> {fault or 'accepted'} "
              f"in {reject_us:.1f} us  " + (out.ok("rejected") if bj_rejected else out.bad("NOT rejected")))
        out.p("        " + out.yellow("note:") + out.dim(" on CPU there is no GPU KV slab; data_ptr is a synthetic logical address. "
                                                       "This runs the same MAC/invariant code that guards CUDA block tables, "
                                                       "not a GPU-memory attack."))
        tamper["blockjack"] = {"n_entries": n_bind, "bind_ms": round(bind_ms, 3), "lookup_p50_us": round(_p50(lat_us), 3),
                               "target_bid": target_bid, "rejected": bj_rejected, "fault_class": fault,
                               "reject_us": round(reject_us, 3)}
        res.tamper = tamper

        res.total_ms = _ms(t_all)
        er_ok = (not errata.get("applied")) or (errata["new_answer_ok"] and errata["stale_hits"] == 0 and errata["rollback_ok"])
        tp_ok = (tamper["image"]["rejected_verify"] and tamper["image"]["rejected_mount"] and tamper["image"]["restored_ok"]
                 and tamper["blockjack"]["rejected"] and tamper.get("layer", {}).get("rejected", True))
        res.ok = bool(res.all_queries_correct and er_ok and tp_ok)
        return res
    finally:
        if ws is not None:
            ws.close()
        if own_store and not keep:
            shutil.rmtree(store_root, ignore_errors=True)


def print_summary(res: TierAResult, out: _Out) -> None:
    e = res.errata
    t = res.tamper
    out.p("")
    out.p(out.bold("=" * 78))
    out.p(out.bold(" SUMMARY (Tier A, CPU, zero PyTorch)"))
    out.p(out.bold("=" * 78))
    out.p(f"  mint (one-time)    : {_fmt_ms(res.mint_ms):>10}   {res.n_files} files / {res.n_blocks} blocks / {_fmt_bytes(res.image_bytes)}")
    out.p(f"  remount from disk  : {_fmt_ms(res.mount_ms):>10}   ({res.mint_ms / max(res.mount_ms, 1e-6):.0f}x cheaper than re-minting)")
    out.p(f"  ask, first / p50   : {_fmt_ms(res.first_query_ms):>10} / {_fmt_ms(res.repeat_p50_ms)}   "
          f"answers match source: {res.all_queries_correct}")
    if e.get("applied"):
        out.p(f"  errata commit      : {_fmt_ms(e['commit_ms']):>10}   stale hits = {e['stale_hits']}, rollback ok = {e['rollback_ok']} "
              f"({_fmt_ms(e['rollback_ms'])})")
    out.p(f"  tamper rejected    : image={t['image']['rejected_verify'] and t['image']['rejected_mount']}  "
          f"layer={t.get('layer', {}).get('rejected', 'n/a')}  blockjack={t['blockjack']['rejected']} "
          f"({t['blockjack']['reject_us']:.1f} us)")
    out.p(f"  wall clock (steps) : {_fmt_ms(res.total_ms):>10}")
    out.p(f"  verdict            : " + (out.green("ALL CHECKS PASSED") if res.ok else out.red("SOME CHECKS FAILED")))
    out.p("")
    out.p(out.yellow(HONEST_CAVEAT))
    out.p(out.dim("Not shown in Tier A: model-backed answers / TTFT (needs --gpu), dense ONNX retrieval (--mode hybrid_cpu, downloads a model)."))


# --------------------------------------------------------------------------------------------
# Tier B (GPU, opt-in)
# --------------------------------------------------------------------------------------------
DEFAULT_GPU_MODEL = "google/gemma-4-E2B-it"  # `--backend hf`
DEFAULT_GPU_MODEL_3BIT = "google/gemma-4-26B-A4B-it"  # `--backend 3bit` (default for --gpu)


def build_gpu_plan(
    ws_hits: list[dict],
    questions: list[str],
    *,
    model_id: str = DEFAULT_GPU_MODEL,
    max_context_chars: int = 24000,
    max_new_tokens: int = 64,
    device: str = "cuda",
) -> dict:
    """Pure-Python Tier B plan: context blocks (deduped, budgeted) + per-question prompts. No torch."""
    seen: set[int] = set()
    blocks: list[dict] = []
    used = 0
    for h in ws_hits:
        bid = int(h["block_id"])
        if bid in seen:
            continue
        txt = str(h.get("text") or "")
        if not txt or used + len(txt) > max_context_chars:
            continue
        seen.add(bid)
        used += len(txt)
        blocks.append({"block_id": bid, "rel_path": h.get("rel_path"), "line_start": h.get("line_start"), "text": txt})
    context = "\n\n".join(b["text"] for b in blocks)
    system = ("You are answering questions about a code repository. Use ONLY the repository excerpts below. "
              "Answer in one or two sentences and cite file:line.\n\n=== REPOSITORY EXCERPTS ===\n" + context +
              "\n=== END EXCERPTS ===\n\n")
    return {
        "model_id": model_id,
        "device": device,
        "max_new_tokens": int(max_new_tokens),
        "context_block_ids": [b["block_id"] for b in blocks],
        "context_files": sorted({str(b["rel_path"]) for b in blocks}),
        "context_chars": len(context),
        "shared_prefix": system,
        "questions": list(questions),
    }


def run_gpu_plan(plan: dict, out: _Out) -> dict:  # pragma: no cover - needs CUDA
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = plan["device"]
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--gpu requested but torch.cuda.is_available() is False")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(plan["model_id"])
    model = AutoModelForCausalLM.from_pretrained(plan["model_id"], dtype=torch.bfloat16, device_map=dev).eval()
    load_ms = _ms(t0)
    gpu_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    out.p(f"    model  : {plan['model_id']} on {gpu_name} (bf16), load {_fmt_ms(load_ms)}")

    def _ids(q: str) -> list[int]:
        msgs = [{"role": "user", "content": plan["shared_prefix"] + "Question: " + q}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        if hasattr(enc, "keys") and "input_ids" in enc:
            enc = enc["input_ids"]
        if hasattr(enc, "tolist"):
            enc = enc.tolist()
        if enc and isinstance(enc[0], list):
            enc = enc[0]
        return [int(t) for t in enc]

    all_ids = [_ids(q) for q in plan["questions"]]
    # Longest common token prefix across all prompts = the reusable "mounted" context KV.
    lcp = len(all_ids[0])
    for ids in all_ids[1:]:
        k = 0
        while k < min(lcp, len(ids)) and ids[k] == all_ids[0][k]:
            k += 1
        lcp = k
    lcp = max(1, lcp - 1)  # always leave >= 1 suffix token per question
    out.p(f"    context: {len(plan['context_block_ids'])} retrieved blocks from {len(plan['context_files'])} files, "
          f"{lcp} shared prefix tokens")

    def _sync():
        if dev.startswith("cuda"):
            torch.cuda.synchronize()

    @torch.no_grad()
    def _prefill(ids: list[int], past=None):
        x = torch.tensor([ids], device=model.device)
        o = model(input_ids=x, past_key_values=past, use_cache=True)
        return o.logits[:, -1, :], o.past_key_values

    @torch.no_grad()
    def _decode(first_logits, past, n: int) -> list[int]:
        toks: list[int] = []
        nxt = int(first_logits.argmax(-1).item())
        eos = set([tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id or []))
        for _ in range(n):
            toks.append(nxt)
            if nxt in eos:
                break
            o = model(input_ids=torch.tensor([[nxt]], device=model.device), past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = int(o.logits[:, -1, :].argmax(-1).item())
        return toks

    # Warm up kernels on a tiny prompt so cold TTFT measures prefill, not CUDA init.
    _prefill(all_ids[0][:16])
    _sync()

    # Cold: full prefill of context + question (what every request pays without a reusable mint).
    cold: list[float] = []
    cold_first: list[int] = []
    for ids in all_ids:
        _sync()
        t1 = time.perf_counter()
        cl, _ = _prefill(ids)
        _sync()
        cold.append(_ms(t1))
        cold_first.append(int(cl.argmax(-1).item()))

    # Mint the context prefix KV once.
    _sync()
    t1 = time.perf_counter()
    _, prefix_past = _prefill(all_ids[0][:lcp])
    _sync()
    prefix_ms = _ms(t1)

    warm: list[float] = []
    answers: list[dict] = []
    first_match = 0
    for qi, (q, ids) in enumerate(zip(plan["questions"], all_ids)):
        past = copy.deepcopy(prefix_past)
        _sync()
        t1 = time.perf_counter()
        logits, past = _prefill(ids[lcp:], past)
        _sync()
        ttft = _ms(t1)
        warm.append(ttft)
        first_match += int(int(logits.argmax(-1).item()) == cold_first[qi])
        gen = _decode(logits, past, plan["max_new_tokens"])
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        answers.append({"question": q, "warm_ttft_ms": round(ttft, 2), "answer": ans})
        out.p(f"    Q  {q}")
        out.p(f"       TTFT warm {_fmt_ms(ttft)} | A: {ans[:300]}")
    res = {"model_id": plan["model_id"], "gpu": gpu_name, "load_ms": round(load_ms, 1), "prefix_tokens": lcp,
           "prefix_mint_ms": round(prefix_ms, 2), "cold_ttft_p50_ms": round(_p50(cold), 2),
           "warm_ttft_p50_ms": round(_p50(warm), 2), "answers": answers,
           "first_token_match": f"{first_match}/{len(all_ids)}",
           "torch": torch.__version__, "cuda": torch.version.cuda}
    out.p(f"    => cold TTFT p50 {out.bold(_fmt_ms(res['cold_ttft_p50_ms']))} (full prefill) vs warm TTFT p50 "
          f"{out.bold(_fmt_ms(res['warm_ttft_p50_ms']))} (reused {lcp}-token prefix KV, minted once in {_fmt_ms(prefix_ms)})")
    _fm_all = first_match == len(all_ids)
    out.p(f"       warm-vs-cold greedy first token identical on {res['first_token_match']} questions "
          + ("(prefix reuse reproduces the full prefill)" if _fm_all else "(mismatches = bf16 kernel-shape numeric drift; reported, not hidden)"))
    out.p("       " + out.dim("Honest scope: plain HF bf16 DynamicCache prefix reuse over KVHawk-retrieved blocks -- "
                              "NOT the 3-bit pre-RoPE paged .kvrepo path."))
    return res


# --------------------------------------------------------------------------------------------
# CLI entrypoint (`kvhawk demo ...`)
# --------------------------------------------------------------------------------------------
def _default_repo() -> Path:
    return Path(__file__).resolve().parent


def add_demo_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("repo", nargs="?", default=None,
                   help="Code repo to mount (default: the installed kvhawk package source itself)")
    p.add_argument("--symbol", action="append", default=None, help="Symbol to look up (repeatable)")
    p.add_argument("--callers-of", default=None, help="Function whose callers to list")
    p.add_argument("--ask", default=None, help="Free-text question")
    p.add_argument("--rename", default=None, help="Errata rename OLD:NEW applied as a .kvlayer")
    p.add_argument("--repeats", type=int, default=5, help="Rounds per question (default 5)")
    p.add_argument("--mode", default="lexical", choices=["lexical", "hybrid_cpu"],
                   help="lexical = zero downloads (default); hybrid_cpu adds ONNX INT8 dense vectors (downloads a model)")
    p.add_argument("--store", default=None, help="Keep the minted .kvimage in this store dir (default: temp, deleted)")
    p.add_argument("--keep", action="store_true", help="Do not delete the temporary store")
    p.add_argument("--json", dest="json_out", default=None, help="Also write machine-readable results to this path")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--gpu", action="store_true", help="Tier B: model-backed answer + TTFT over the mounted repo (needs CUDA + torch)")
    p.add_argument("--dry-run", action="store_true", help="With --gpu: build and print the Tier B plan without importing torch")
    p.add_argument("--backend", default="3bit", choices=["3bit", "hf"],
                   help="Tier B backend: 3bit = real 3-bit pre-RoPE paged .kvimage on 26B-A4B (default); "
                        "hf = HF bf16 DynamicCache prefix reuse on E2B")
    p.add_argument("--model", default=None,
                   help=f"Tier B HF model id (default {DEFAULT_GPU_MODEL_3BIT} for 3bit, {DEFAULT_GPU_MODEL} for hf)")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default 48 (3bit) / 64 (hf)")
    p.add_argument("--context-tokens", type=int, default=30720, help="3bit: repo context budget in tokens (paged + live tail)")
    p.add_argument("--tail-tokens", type=int, default=768, help="3bit: trailing context tokens re-prefilled live per question")
    p.add_argument("--segment-tokens", type=int, default=4096,
                   help="3bit: max tokens per mint segment (default 4096 = 4K file/segment cartridges; 511 = independent micro-blocks)")
    p.add_argument("--left-ctx", type=int, default=256,
                   help="3bit: preceding left-context tokens prefixed behind <bos> during mint (not stored; default 256)")
    p.add_argument("--hypic-seam-window", type=int, default=0,
                   help="3bit: HYPIC seam-window repair tokens per body segment/block at serve (default 0; use 32 for seam repair)")
    p.add_argument("--no-cuda-graph", action="store_true",
                   help="3bit: disable CUDAGraph decode and fall back to eager Triton decode")
    p.add_argument("--kvimage-dir", default=None, help="3bit: where to write the minted .kvimage (default: temp, kept with --keep)")
    p.add_argument("--gpu-device", default="cuda")


def run_demo(args: argparse.Namespace) -> int:
    out = _Out(color=(not args.no_color) and sys.stdout.isatty())
    snap_dir: Path | None = None
    if args.repo:
        repo = Path(args.repo).resolve()
    else:
        # Snapshot the installed package source, minus this demo file (otherwise the demo would
        # "find" its own query strings) and bytecode caches. Read-only w.r.t. the install.
        snap_dir = Path(tempfile.mkdtemp(prefix="kvhawk_demo_src_"))
        repo = snap_dir / "kvhawk"
        shutil.copytree(_default_repo(), repo, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "demo.py", "demo_tierb_3bit.py"))
    try:
        return _run_demo_inner(args, out, repo, snap_dir is not None)
    finally:
        if snap_dir is not None:
            shutil.rmtree(snap_dir, ignore_errors=True)


def _run_demo_inner(args: argparse.Namespace, out: _Out, repo: Path, is_snapshot: bool) -> int:
    rename = tuple(args.rename.split(":", 1)) if args.rename else None
    t0 = time.perf_counter()
    out.p(out.bold("KVHawk 60-second demo") + out.dim(f"  (kvhawk {_version()}, python {sys.version.split()[0]}, "
                                                       f"{'Tier A + Tier B' if args.gpu else 'Tier A, CPU only'})"))
    out.p(out.dim("mount a real repo once -> ask fast, repeatedly -> patch a stale fact live -> reject tampering"))
    if is_snapshot:
        out.p(out.dim(f"target: snapshot of the installed kvhawk package source ({_default_repo()}), demo*.py excluded"))
    res = run_tier_a(
        repo,
        symbols=args.symbol,
        callers_of=args.callers_of,
        free_text=args.ask,
        rename=rename,  # type: ignore[arg-type]
        repeats=args.repeats,
        mode=args.mode,
        store_dir=args.store,
        keep=args.keep,
        out=out,
    )
    gpu_res: dict | None = None
    if args.gpu:
        if getattr(args, "backend", "hf") == "3bit":
            out.step(6, "Tier B (GPU): 3-bit pre-RoPE paged .kvimage on Gemma-4 26B-A4B vs BF16 full prefill")
            gpu_res = _run_tier_b_3bit(args, repo, res, out)
        else:
            out.step(6, "Tier B (GPU): model-backed answers over the mounted store, cold vs warm TTFT")
            gpu_res = _run_tier_b(args, repo, res, out)
    print_summary(res, out)
    if gpu_res is not None and not gpu_res.get("dry_run"):
        if gpu_res.get("backend") == "3bit":
            sv = gpu_res.get("serve") or {}
            out.p(f"  Tier B (3bit): {gpu_res['model_id']} on {sv.get('env', {}).get('gpu')}: TTFT p50 "
                  f"{_fmt_ms(sv.get('ttft_3bit_ms_p50') or 0)} (3-bit paged) vs {_fmt_ms(sv.get('ttft_bf16_ms_p50') or 0)} "
                  f"(BF16 full prefill); graded {sv.get('pass_3bit')}/{sv.get('n_questions')} vs "
                  f"{sv.get('pass_bf16')}/{sv.get('n_questions')}; first-token match {sv.get('first_token_match')}/{sv.get('n_questions')}")
        else:
            out.p(f"  Tier B: {gpu_res['model_id']} on {gpu_res['gpu']}: cold TTFT p50 {_fmt_ms(gpu_res['cold_ttft_p50_ms'])} "
                  f"-> warm {_fmt_ms(gpu_res['warm_ttft_p50_ms'])}")
    out.p(out.dim(f"total wall clock incl. imports/cleanup: {_fmt_ms(_ms(t0))}"))
    if not getattr(args, "json_out", None) and not getattr(args, "json", False):
        out.p(out.dim("Feedback or rig benchmarks? Run 'kvhawk feedback' or post at https://github.com/barrhawk/kvhawk/discussions"))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"tier_a": res.to_dict(), "tier_b": gpu_res}, indent=2, default=str),
                                       encoding="utf-8")
    return 0 if res.ok else 1


def _run_tier_b(args: argparse.Namespace, repo: Path, res: TierAResult, out: _Out) -> dict:
    """Re-mount (cheap) to gather context hits for the plan, then run (or dry-run) it."""
    from .images import KVImageStore
    from .workspace import KVHawkWorkspace

    syms = [q["question"].split(" ")[2] for q in res.queries if q["kind"] == "def"]
    questions = [f"Where is {s} defined and what does it do?" for s in syms]
    if res.errata.get("applied"):
        questions.append(f"What does {res.errata['old']} compute?")
    store_root = Path(tempfile.mkdtemp(prefix="kvhawk_demo_gpu_"))
    try:
        store = KVImageStore(store_root)
        store.build_image(repo, "demo:gpu", mode=args.mode)
        ws = KVHawkWorkspace(repo_path=None, mode=args.mode)
        try:
            ws.mount_image("root", "demo:gpu", namespace="default", store_dir=store_root)
            hits: list[dict] = []
            for s in syms:
                hits.extend(ws.find_symbol(s, top_k=2).get("hits", []))
            if res.errata.get("applied"):
                hits.extend(ws.find_symbol(res.errata["old"], top_k=2).get("hits", []))
            for q in questions:
                hits.extend(ws.search(q, top_k=3).get("hits", []))
        finally:
            ws.close()
    finally:
        shutil.rmtree(store_root, ignore_errors=True)
    plan = build_gpu_plan(hits, questions, model_id=args.model or DEFAULT_GPU_MODEL,
                          max_new_tokens=args.max_new_tokens or 64, device=args.gpu_device)
    if args.dry_run:
        out.p(f"    DRY RUN (no torch imported): model={plan['model_id']} device={plan['device']} "
              f"max_new_tokens={plan['max_new_tokens']}")
        out.p(f"    context: {len(plan['context_block_ids'])} blocks / {plan['context_chars']:,} chars from {plan['context_files']}")
        for q in plan["questions"]:
            out.p(f"    Q  {q}")
        out.p(out.dim("    (re-run without --dry-run on a CUDA box to get real TTFT numbers)"))
        return {"dry_run": True, **{k: v for k, v in plan.items() if k != "shared_prefix"}}
    return run_gpu_plan(plan, out)


def _run_tier_b_3bit(args: argparse.Namespace, repo: Path, res: TierAResult, out: _Out) -> dict:
    """3-bit pre-RoPE paged .kvimage on 26B-A4B: plan (CPU) -> mint (process 1) -> cold serve (process 2)."""
    import subprocess

    from .demo_tierb_3bit import DEFAULT_MAX_NEW_TOKENS, build_3bit_plan, dry_run_summary

    syms = [q["question"].split(" ")[2] for q in res.queries if q["kind"] == "def"]
    callers_q = next((q for q in res.queries if q["kind"] == "callers"), None)
    callers_of = callers_q["question"].split(" ")[2].rstrip("()?") if callers_q else None
    plan = build_3bit_plan(repo, syms, callers_of, model_id=args.model or DEFAULT_GPU_MODEL_3BIT,
                           context_tokens=args.context_tokens, tail_tokens=args.tail_tokens,
                           max_new_tokens=args.max_new_tokens or DEFAULT_MAX_NEW_TOKENS)
    n_ans = sum(1 for b in plan["blocks"] if b["required_for"])
    out.p(f"    plan   : {plan['n_blocks']} blocks from {len(plan['context_files'])} files, ~{plan['context_tokens_est']:,} tokens "
          f"(est.), {n_ans} answer-bearing blocks, {plan['n_tail_blocks']} live-tail blocks")
    for q in plan["questions"]:
        out.p(f"    Q{q['id']}  {q['question']}  " + out.dim(f"(truth: {', '.join((q.get('truth_lines') or q.get('truth_sites'))[:3])})"))
    if args.dry_run:
        out.p(f"    DRY RUN (no torch imported): backend=3bit model={plan['model_id']} W4A16 {plan['w4a16_preset']} "
              f"k_codec={plan['k_codec_mode']} max_new_tokens={plan['max_new_tokens']}")
        out.p(out.dim("    (re-run without --dry-run on a CUDA box: mint -> cold restart -> page-in -> answer, vs BF16 full prefill)"))
        return dry_run_summary(plan)

    work = Path(args.kvimage_dir).resolve() if args.kvimage_dir else Path(tempfile.mkdtemp(prefix="kvhawk_tierb3_"))
    work.mkdir(parents=True, exist_ok=True)
    img = work / "repo.kvimage"
    plan_p = work / "plan.json"
    plan_p.write_text(json.dumps(plan), encoding="utf-8")
    env = os.environ.copy()
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([pkg_parent, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    def _child(argv: list[str], label: str) -> dict:
        out.p(out.dim(f"    $ python -m kvhawk.demo_tierb_3bit {' '.join(argv)}   ({label}, fresh process)"))
        t0 = time.perf_counter()
        p = subprocess.Popen([sys.executable, "-m", "kvhawk.demo_tierb_3bit", *argv], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        tail: list[str] = []
        for line in p.stdout:
            line = line.rstrip("\n")
            tail = (tail + [line])[-40:]
            if line.startswith("[tierb3]"):
                out.p("      " + line)
        rc = p.wait()
        if rc != 0:
            for t in tail:
                out.p("      ! " + t)
            raise RuntimeError(f"{label} process failed rc={rc}")
        r = json.loads(Path(argv[argv.index("--json") + 1]).read_text(encoding="utf-8"))
        r["process_wall_s"] = round(time.perf_counter() - t0, 1)
        return r

    try:
        mint = _child(["mint", "--plan", str(plan_p), "--out", str(img), "--json", str(work / "mint.json"),
                       "--segment-tokens", str(args.segment_tokens), "--left-ctx", str(args.left_ctx)], "mint")
        out.p(f"    mint   : {mint['n_tokens']:,} tokens / {mint['n_blocks']} blocks / {mint['n_files']} files -> "
              f"{_fmt_bytes(mint['kv_data_bytes'])} 3-bit KV on disk in {out.bold(_fmt_ms(mint['mint_ms']))} "
              + out.dim(f"(+ model load {mint['model_load_s']}s, one-time)"))
        lctx = int(mint.get("left_ctx_tokens", 0))
        if int(mint["segment_tokens"]) <= 511:
            out.p(f"    units  : {mint['n_mint_units']} independent blocks (<= {mint['segment_tokens']} tok each, "
                  f"left_ctx={lctx} tok behind <bos>, only block tokens stored)")
        else:
            out.p(f"    units  : {mint['n_mint_units']} mint segments (<= {mint['segment_tokens']} tok each, "
                  f"left_ctx={lctx} tok behind <bos>; no attention across segments)")
        out.p(f"    bytes  : {out.bold(str(mint['bytes_per_token_3bit']))} B/tok (3-bit K==V, 5 global layers) vs "
              f"{mint['bytes_per_token_bf16_kv']:,} B/tok BF16 K+V ({mint['compression_vs_bf16_kv']}x smaller); "
              f"K==V gate min cos {mint['keqv_gate'].get('min_layer_mean_cos')}")
        serve_argv = ["serve", "--image", str(img), "--json", str(work / "serve.json"),
                      "--hypic-seam-window", str(args.hypic_seam_window)]
        if getattr(args, "no_cuda_graph", False):
            serve_argv.append("--no-cuda-graph")
        serve = _child(serve_argv, "cold restart + serve")
        cg_note = (f", CUDAGraph {_fmt_ms(serve.get('cudagraph_capture_ms', 0))} ({serve.get('cudagraph_mode', 'off')})"
                   if serve.get("cudagraph_enabled") else "")
        out.p(f"    cold   : model load {serve['model_load_s']}s, verify {_fmt_ms(serve['verify_ms'])}, mount {_fmt_ms(serve['mount_ms'])}, "
              f"Triton warmup {_fmt_ms(serve['triton_warmup_ms'])}{cg_note}; paged {serve['paged_tokens']:,} tok + live tail "
              f"{serve['live_tail_tokens']} tok + header {serve['header_tokens']} tok")
        for r in serve["questions"]:
            par = r.get("parity", {})
            dec_tag = "CUDAGraph" if r.get("used_cuda_graph") else "eager"
            out.p(f"    Q{r['id']}  {r['question']}")
            out.p(f"        3-bit: page-in {_fmt_ms(r['page_in_ms'])} | TTFT {out.bold(_fmt_ms(r['ttft_3bit_ms']))} | "
                  f"{r['decode_tok_s_3bit']} tok/s ({dec_tag}) | peak {r['peak_vram_3bit_gib']} GiB | "
                  + (out.ok("") if r["pass_3bit"] else out.bad("")) + f" A: {r['answer_3bit'][:200]}")
            if "ttft_bf16_ms" in r:
                out.p(f"        BF16 : full prefill {r['full_prefill_tokens']:,} tok | TTFT {out.bold(_fmt_ms(r['ttft_bf16_ms']))} | "
                      f"{r['decode_tok_s_bf16']} tok/s | peak {r['peak_vram_bf16_gib']} GiB | "
                      + (out.ok("") if r["pass_bf16"] else out.bad("")) + f" A: {r['answer_bf16'][:200]}")
                out.p(f"        parity: first token {'MATCH' if par.get('first_token_match') else 'MISMATCH'}, "
                      f"top-5 overlap {par.get('top5_overlap')}/5, logit cos {par.get('logit_cosine')}, "
                      f"KL(bf16||3bit) {par.get('kl_bf16_to_3bit')}")
            else:
                out.p(out.red(f"        BF16 baseline error: {r.get('bf16_error')}"))
        n = serve["n_questions"]
        out.p(f"    => TTFT p50 {out.bold(_fmt_ms(serve['ttft_3bit_ms_p50'] or 0))} (3-bit page-in + live tail/question prefill) vs "
              f"{out.bold(_fmt_ms(serve['ttft_bf16_ms_p50'] or 0))} (BF16 full prefill) -> {serve.get('ttft_speedup')}x; "
              f"decode p50 {out.bold(str(serve.get('decode_tok_s_3bit_p50')))} tok/s; "
              f"peak VRAM {serve['peak_vram_3bit_gib_max']} vs {serve['peak_vram_bf16_gib_max']} GiB")
        cg_gate = serve.get("cudagraph_parity_gate")
        if isinstance(cg_gate, dict):
            out.p(f"       CUDAGraph parity (Q{cg_gate.get('question_id', 0)}): "
                  f"step1 argmax={cg_gate.get('step1_argmax_match')}, cos={cg_gate.get('step1_logit_cosine')}, "
                  f"multi-step={cg_gate.get('multi_step_prefix_match')}/{cg_gate.get('multi_step_total')} "
                  f"(exact={cg_gate.get('multi_step_exact_match')}), "
                  f"eager {cg_gate.get('decode_tok_s_eager')} -> CUDAGraph {cg_gate.get('decode_tok_s_cudagraph')} tok/s "
                  f"({cg_gate.get('cudagraph_speedup')}x) | {'PASS' if cg_gate.get('parity_gate_pass') else 'FAIL'}")
        out.p(f"       graded vs source: 3-bit {serve['pass_3bit']}/{n}, BF16 {serve['pass_bf16']}/{n}; "
              f"first-token agreement {serve['first_token_match']}/{n}")
        seam_w = int(serve.get("hypic_seam_window", 0))
        seam_note = (f"HYPIC seam repair W_seam={seam_w} ({serve.get('hypic_recompute_fraction', 0) * 100:.1f}% total recompute)"
                     if seam_w > 0 else "0% seam recompute")
        unit_note = (f"independent <= {mint['segment_tokens']}-tok blocks minted with left_ctx={lctx} tok"
                     if int(mint["segment_tokens"]) <= 511
                     else f"<= {mint['segment_tokens']}-tok segments minted with left_ctx={lctx} tok")
        out.p("       " + out.dim(f"Honest scope: K==V single-buffer is Gemma-4-specific (global layers); {unit_note} "
                                  f"({seam_note}); sliding layers only see the live tail."))
        return {"backend": "3bit", "model_id": plan["model_id"], "kvimage_dir": str(img), "mint": mint, "serve": serve}
    finally:
        if not args.kvimage_dir and not args.keep:
            shutil.rmtree(work, ignore_errors=True)


def _version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:  # pragma: no cover
        return "?"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kvhawk demo", description="KVHawk 60-second demo")
    add_demo_arguments(ap)
    return run_demo(ap.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
