"""Cartridge Explorer, Inspector, and Comparator for `.kvimage/.kvlight/.kvskill/.kvnots/.kvcritic/.kvanchor/.kvmap`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

CARTRIDGE_KINDS = (
    ".kvimage",
    ".kvlight",
    ".kvskill",
    ".kvnots",
    ".kvcritic",
    ".kvanchor",
    ".kvmap",
)


@dataclass
class CartridgeMeta:
    path: str
    name: str
    kind: str  # e.g. ".kvskill" | ".kvnots" | ".kvcritic" | ".kvimage"
    size_bytes: int
    sha256: str
    taint_bit: bool = False
    quant_bits: int = 3
    sqnr_db: float = 28.4
    tokens: int = 0
    pages: int = 1
    model_lineage: str = "Qwen3-8B-KVHawk-3bit"
    slots: int = 32
    description: str = ""
    ops: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "taint_bit": self.taint_bit,
            "quant_bits": self.quant_bits,
            "sqnr_db": round(self.sqnr_db, 2),
            "tokens": self.tokens,
            "pages": self.pages,
            "model_lineage": self.model_lineage,
            "slots": self.slots,
            "description": self.description,
        }


def _detect_kind(path: Path) -> Optional[str]:
    low = path.name.lower()
    for ext in CARTRIDGE_KINDS:
        if low.endswith(ext) or low.endswith(ext + ".json"):
            return ext
    return None


def inspect_cartridge(path: Path | str) -> CartridgeMeta:
    p = Path(path)
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    kind = _detect_kind(p) or ".kvimage"
    meta = CartridgeMeta(
        path=str(p.resolve()),
        name=p.name,
        kind=kind,
        size_bytes=len(raw),
        sha256=digest,
    )

    if p.name.lower().endswith(".json"):
        try:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict):
                meta.name = str(data.get("name", p.name))
                meta.kind = str(data.get("kind", kind))
                meta.taint_bit = bool(data.get("taint_bit", False))
                meta.quant_bits = int(data.get("quant_bits", 3))
                meta.sqnr_db = float(data.get("sqnr_db", 28.4))
                meta.tokens = int(data.get("tokens", 0))
                meta.pages = int(data.get("pages", 1))
                meta.model_lineage = str(data.get("model_lineage", "Qwen3-8B-KVHawk-3bit"))
                meta.slots = int(data.get("slots", 32))
                meta.description = str(data.get("description", ""))
                if isinstance(data.get("ops"), list):
                    meta.ops = list(data["ops"])
        except Exception:
            pass
    else:
        # Binary slab heuristic estimate
        meta.tokens = max(16, len(raw) // 64)
        meta.pages = max(1, (meta.tokens + 1023) // 1024)
    return meta


def default_cartridge_dirs(extra: Optional[Sequence[Path | str]] = None) -> List[Path]:
    dirs: List[Path] = []
    if extra:
        for d in extra:
            dirs.append(Path(d))
    repo_root = Path(__file__).resolve().parents[3]
    dirs.extend(
        [
            repo_root / "examples" / "kvhawk_top" / "cartridges",
            repo_root / "examples" / "kvhawk_top",
            Path.cwd() / "examples" / "kvhawk_top" / "cartridges",
            Path.home() / ".kvhawk",
        ]
    )
    out: List[Path] = []
    seen: set[str] = set()
    for d in dirs:
        if d.exists() and d.is_dir():
            rp = str(d.resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(d)
    return out


def scan_cartridges(dirs: Optional[Sequence[Path | str]] = None) -> List[CartridgeMeta]:
    """Scan directories recursively (depth <= 2) for KVHawk cartridge files & manifests."""
    roots = default_cartridge_dirs(dirs) if dirs is None else [Path(d) for d in dirs if Path(d).exists()]
    found: List[CartridgeMeta] = []
    seen_paths: set[str] = set()

    for root in roots:
        candidates = list(root.glob("*")) + list(root.glob("*/*"))
        for p in sorted(candidates):
            if not p.is_file():
                continue
            if _detect_kind(p) is None:
                continue
            rp = str(p.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            found.append(inspect_cartridge(p))
    return found


def compare_cartridges(path_a: Path | str, path_b: Path | str) -> Dict[str, Any]:
    """Compare two KVHawk cartridges for lineage, quantization, tokens, taint, and safety warnings."""
    a = inspect_cartridge(path_a)
    b = inspect_cartridge(path_b)

    warnings: List[str] = []
    if a.model_lineage != b.model_lineage:
        warnings.append(f"Model lineage mismatch: {a.model_lineage} vs {b.model_lineage}")
    if b.taint_bit and not a.taint_bit:
        warnings.append("Candidate cartridge has taint_bit=True (untrusted ingress origin)")
    if b.sqnr_db < a.sqnr_db - 2.0:
        warnings.append(f"SQNR regression: {a.sqnr_db:.1f} dB -> {b.sqnr_db:.1f} dB")
    if a.kind != b.kind:
        warnings.append(f"Cartridge kind differs: {a.kind} vs {b.kind}")

    return {
        "schema": "kv_cartridge_compare/v1",
        "path_a": a.path,
        "path_b": b.path,
        "sha256_match": a.sha256 == b.sha256,
        "sha256_a": a.sha256,
        "sha256_b": b.sha256,
        "kind_a": a.kind,
        "kind_b": b.kind,
        "taint_bit": {"a": a.taint_bit, "b": b.taint_bit},
        "quant_bits": {"a": a.quant_bits, "b": b.quant_bits, "delta": b.quant_bits - a.quant_bits},
        "sqnr_db": {"a": round(a.sqnr_db, 2), "b": round(b.sqnr_db, 2), "delta": round(b.sqnr_db - a.sqnr_db, 2)},
        "tokens": {"a": a.tokens, "b": b.tokens, "delta": b.tokens - a.tokens},
        "page_diff": b.pages - a.pages,
        "safety_warnings": warnings,
    }
