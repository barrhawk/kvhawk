"""Pure-Python (Zero-PyTorch) manifest & SHA-256 integrity helpers for pre-packed W4A16 checkpoints.

Used by `gemma4_26b_engine.save_packed_w4a16_checkpoint` and `load_packed_w4a16_checkpoint`
so cache metadata validation and SHA-256 verification work cleanly with zero PyTorch dependency.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

W4A16_CHECKPOINT_SCHEMA = "kvhawk.gemma4_w4a16_checkpoint/v1"
MANIFEST_FILENAME = "w4a16_manifest.json"


def sha256_file(path: Path) -> str:
    """Stream-compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_w4a16_preset_key(meta: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 key binding model_id + quantization preset + dtype."""
    canonical = {
        "model_id": str(meta.get("model_id", "")),
        "group_size": int(meta.get("group_size", 128)),
        "quant_attn_shared": bool(meta.get("quant_attn_shared", False)),
        "lm_head_bits": int(meta.get("lm_head_bits", 16)),
        "tied_lm_head": bool(meta.get("tied_lm_head", False)),
        "dtype": str(meta.get("dtype", "torch.bfloat16")),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_w4a16_cache_manifest(
    *,
    meta: Mapping[str, Any],
    shards: Sequence[Mapping[str, Any]],
    w4a16_linears: Sequence[Mapping[str, Any]],
    w8a16_lm_head: Mapping[str, Any] | None,
    tied_lm_head: bool,
    tensor_count: int,
    total_bytes: int,
    config_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a schema-valid W4A16 packed checkpoint manifest dict."""
    meta_clean = {
        "model_id": str(meta.get("model_id", "")),
        "group_size": int(meta.get("group_size", 128)),
        "quant_attn_shared": bool(meta.get("quant_attn_shared", False)),
        "lm_head_bits": int(meta.get("lm_head_bits", 16)),
        "tied_lm_head": bool(tied_lm_head),
        "dtype": str(meta.get("dtype", "torch.bfloat16")),
    }
    for k, v in meta.items():
        if k not in meta_clean and isinstance(v, (str, int, float, bool, type(None))):
            meta_clean[k] = v

    shard_list = [
        {
            "filename": str(s["filename"]),
            "sha256": str(s["sha256"]),
            "nbytes": int(s["nbytes"]),
            "n_tensors": int(s.get("n_tensors", 0)),
        }
        for s in shards
    ]
    files_sha = {s["filename"]: s["sha256"] for s in shard_list}
    content_sha = hashlib.sha256(
        "".join(f"{k}:{files_sha[k]}\n" for k in sorted(files_sha)).encode("utf-8")
    ).hexdigest()

    return {
        "schema": W4A16_CHECKPOINT_SCHEMA,
        "preset_key": compute_w4a16_preset_key(meta_clean),
        "meta": meta_clean,
        "shards": shard_list,
        "files_sha256": files_sha,
        "content_sha256": content_sha,
        "w4a16_linears": [dict(x) for x in w4a16_linears],
        "w8a16_lm_head": dict(w8a16_lm_head) if w8a16_lm_head is not None else None,
        "tied_lm_head": bool(tied_lm_head),
        "tensor_count": int(tensor_count),
        "total_bytes": int(total_bytes),
        "config_dict": dict(config_dict) if config_dict is not None else None,
    }


def write_w4a16_cache_manifest(cache_dir: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Atomically write `w4a16_manifest.json` inside `cache_dir`."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / MANIFEST_FILENAME
    tmp = root / f".{MANIFEST_FILENAME}.tmp.{os.getpid()}"
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(payload)
        fh.flush()
    os.replace(tmp, target)
    return target


def read_and_validate_w4a16_cache_manifest(
    cache_dir: str | Path,
    *,
    expected_meta: Mapping[str, Any] | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Read and validate `w4a16_manifest.json`, shard byte lengths, preset key, and optional SHA-256."""
    root = Path(cache_dir)
    mpath = root / MANIFEST_FILENAME
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing W4A16 cache manifest: {mpath}")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man.get("schema") != W4A16_CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported W4A16 cache schema: {man.get('schema')!r}")

    if expected_meta is not None:
        exp_key = compute_w4a16_preset_key(expected_meta)
        got_key = str(man.get("preset_key", ""))
        if got_key != exp_key:
            raise ValueError(
                f"W4A16 cache preset mismatch: expected key {exp_key[:12]} ({expected_meta}), "
                f"got {got_key[:12]} ({man.get('meta')})"
            )

    shards = man.get("shards") or []
    if not shards:
        raise ValueError(f"W4A16 cache manifest has zero shards: {mpath}")

    for s in shards:
        fname = str(s["filename"])
        p = root / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing W4A16 cache shard: {p}")
        actual_size = p.stat().st_size
        expected_size = int(s["nbytes"])
        if actual_size != expected_size:
            raise ValueError(
                f"W4A16 cache shard size mismatch for {fname}: disk={actual_size}, manifest={expected_size}"
            )
        if verify_sha256:
            digest = sha256_file(p)
            if digest != str(s["sha256"]):
                raise ValueError(
                    f"W4A16 cache shard SHA-256 mismatch for {fname}: expected {s['sha256']}, got {digest}"
                )
    return man


__all__ = [
    "MANIFEST_FILENAME",
    "W4A16_CHECKPOINT_SCHEMA",
    "build_w4a16_cache_manifest",
    "compute_w4a16_preset_key",
    "read_and_validate_w4a16_cache_manifest",
    "sha256_file",
    "write_w4a16_cache_manifest",
]
