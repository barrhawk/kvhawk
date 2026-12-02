"""Docker-style stacked neural memory layer (.kvlayer) primitives for KVHawk."""
from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

KVLAYER_SCHEMA = "kvhawk.kvlayer/v1"
KVLAYER_BID_STRIDE = 100_000_000


@dataclass
class LayerRecord:
    """Metadata tracking a single mounted overlay layer in a KVHawk workspace."""

    name: str
    parent: str | None
    mode: str
    base_bid: int
    added_bids: list[int] = field(default_factory=list)
    added_files: list[str] = field(default_factory=list)
    shadowed_bids: list[int] = field(default_factory=list)
    whiteout_paths: list[str] = field(default_factory=list)
    layer_dir: str | None = None
    content_sha256: str = ""
    schema: str = KVLAYER_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of this layer record."""
        data = asdict(self)
        data["n_added_blocks"] = len(self.added_bids)
        data["n_shadowed_blocks"] = len(self.shadowed_bids)
        return data

    def to_compact_dict(self) -> dict[str, Any]:
        """Return a compact, bounded-size summary without raw block-ID or file arrays."""
        return compact_layer_dict(self.to_dict())


def compact_layer_dict(lyr: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky raw bid/file arrays from a layer dict, preserving metadata and counts."""
    added_bids = lyr.get("added_bids")
    shadowed_bids = lyr.get("shadowed_bids")
    tombstoned_bids = lyr.get("tombstoned_bids")
    added_files = lyr.get("added_files")
    whiteout_paths = lyr.get("whiteout_paths")

    n_added = (
        len(added_bids)
        if isinstance(added_bids, list)
        else int(lyr.get("n_added_bids", lyr.get("n_added_blocks", 0)))
    )
    if isinstance(tombstoned_bids, list):
        n_tomb = len(tombstoned_bids)
    elif isinstance(shadowed_bids, list):
        n_tomb = len(shadowed_bids)
    else:
        n_tomb = int(lyr.get("n_tombstoned_bids", lyr.get("n_shadowed_blocks", 0)))
    n_files = (
        len(added_files)
        if isinstance(added_files, list)
        else int(lyr.get("n_files", 0))
    )
    n_whiteouts = (
        len(whiteout_paths)
        if isinstance(whiteout_paths, list)
        else int(lyr.get("n_whiteouts", 0))
    )

    out: dict[str, Any] = {
        "name": lyr.get("name"),
        "parent": lyr.get("parent"),
        "mode": lyr.get("mode"),
        "base_bid": lyr.get("base_bid"),
        "n_added_bids": n_added,
        "n_tombstoned_bids": n_tomb,
        "n_files": n_files,
    }
    if n_whiteouts:
        out["n_whiteouts"] = n_whiteouts
    if lyr.get("content_sha256"):
        out["content_sha256"] = str(lyr["content_sha256"])[:16]
    return out


def layer_base_bid(name: str, used_bases: Iterable[int] | None = None) -> int:
    """Compute a deterministic, collision-free block-ID base for a named layer."""
    used = {int(b) for b in (used_bases or ())}
    bucket = (zlib.crc32(name.encode("utf-8")) & 0x7FFF) + 1
    base = bucket * KVLAYER_BID_STRIDE
    while base in used:
        base += KVLAYER_BID_STRIDE
    return int(base)


def compute_layer_digest(manifest_core: dict[str, Any], layer_dir: str | Path | None = None) -> str:
    """Compute a deterministic SHA-256 digest over canonical manifest metadata and bundle files."""
    hasher = hashlib.sha256()
    canonical = json.dumps(
        manifest_core,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    hasher.update(b"manifest\x00")
    hasher.update(canonical)

    if layer_dir is not None:
        root = Path(layer_dir)
        if root.is_dir():
            files = sorted(
                (p for p in root.rglob("*") if p.is_file()),
                key=lambda p: p.relative_to(root).as_posix(),
            )
            for path in files:
                rel = path.relative_to(root).as_posix()
                if rel == "layer_manifest.json":
                    continue
                hasher.update(b"\x00file\x00")
                hasher.update(rel.encode("utf-8"))
                hasher.update(b"\x00")
                hasher.update(str(path.stat().st_size).encode("ascii"))
                hasher.update(b"\x00")
                with path.open("rb") as fh:
                    while True:
                        chunk = fh.read(1024 * 1024)
                        if not chunk:
                            break
                        hasher.update(chunk)

    return hasher.hexdigest()
