"""Portable signed `.kvimage` registry, tar export/import, signing, OCI Distribution v2, and SHA-256 verification."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

from .git_layers import git_head_sha, is_git_repo

KVIMAGE_SCHEMA = "kvhawk.kvimage/v1"
KVIMAGE_FORMAT_VERSION = "1.1"
KVIMAGE_SIG_SCHEMA = "kvhawk.kvimage.sig/v1"
OCI_MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG_MEDIA_TYPE = "application/vnd.kvhawk.image.manifest.v1+json"
OCI_LAYER_MEDIA_TYPE = "application/vnd.kvhawk.artifact.v1"
def _safe_default_kvhawk_home() -> Path:
    env_home = os.environ.get("KVHAWK_HOME")
    if env_home:
        return Path(env_home)
    try:
        return Path.home() / ".kvhawk"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / ".kvhawk"


DEFAULT_IMAGE_STORE = _safe_default_kvhawk_home() / "images"

_IMAGE_ARTIFACT_FILES: tuple[str, ...] = (
    "cache_manifest.json",
    "chunk_records.bin",
    "string_pool.bin",
    "token_ids.bin",
    "edge_ids.bin",
    "tlb_idf.bin",
    "tlb_offsets.bin",
    "tlb_postings.bin",
    "dense_i8.bin",
    "dense_sc.bin",
    "file_stats.json",
    "symbol_graph.json",
    "symbol_graph.bin",
    "ann_centroids.bin",
    "ann_offsets.bin",
    "ann_ids.bin",
    "ann_vecs.bin",
    "ann_scales.bin",
    "shortlist.json",
)


def parse_image_ref(ref: str) -> tuple[str, str]:
    """Parse `<name>[:tag]` image reference, rejecting path traversal or invalid separators."""
    raw = str(ref or "").strip()
    if not raw:
        raise ValueError("Image reference cannot be empty.")
    if any(bad in raw for bad in ("..", "/", "\\", "\x00")) or any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid image reference {ref!r}: forbidden characters or path traversal.")
    if ":" in raw:
        name, tag = raw.split(":", 1)
    else:
        name, tag = raw, "latest"
    name = name.strip()
    tag = tag.strip() or "latest"
    if not name or ":" in tag or name.startswith(".") or tag.startswith("."):
        raise ValueError(f"Invalid image reference {ref!r}.")
    return name, tag


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_image_digest(image_dir: Path, file_list: list[str] | None = None) -> tuple[dict[str, str], str]:
    """Compute per-artifact SHA-256 checksums and deterministic aggregate image digest."""
    root = Path(image_dir).resolve()
    names = sorted(file_list) if file_list is not None else [
        fn for fn in sorted(_IMAGE_ARTIFACT_FILES) if (root / fn).is_file()
    ]
    files_sha: dict[str, str] = {}
    agg = hashlib.sha256()
    for fn in names:
        fp = root / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing image artifact {fn!r} in {root}")
        digest = _sha256_file(fp)
        files_sha[fn] = digest
        agg.update(f"{fn}:{digest}\n".encode("utf-8"))
    return files_sha, agg.hexdigest()


def _ed25519_backend():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
        return Ed25519PrivateKey, Ed25519PublicKey, serialization
    except Exception:
        return None


def generate_signing_key(out_dir: str | Path, scheme: str = "auto") -> dict[str, Any]:
    """Generate an Ed25519 PEM keypair (if `cryptography` is installed) or a `0600` HMAC-SHA256 key."""
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    req_scheme = str(scheme or "auto").strip().lower()
    if req_scheme == "hmac":
        req_scheme = "hmac-sha256"

    backend = _ed25519_backend()
    if req_scheme == "auto":
        chosen = "ed25519" if backend is not None else "hmac-sha256"
    elif req_scheme in ("ed25519", "hmac-sha256"):
        chosen = req_scheme
    else:
        raise ValueError(f"Unsupported signing key scheme {scheme!r}; expected 'auto', 'ed25519', or 'hmac-sha256'.")

    if chosen == "ed25519":
        if backend is None:
            raise RuntimeError("cryptography package is required for 'ed25519' signing keys.")
        Ed25519PrivateKey, _Ed25519PublicKey, serialization = backend
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        priv_pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_pem = pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        key_id = hashlib.sha256(pub_pem).hexdigest()[:16]
        priv_path = dest / "kvhawk_signing_key.pem"
        pub_path = dest / "kvhawk_signing_key.pub.pem"
        priv_path.write_bytes(priv_pem)
        os.chmod(priv_path, 0o600)
        pub_path.write_bytes(pub_pem)
        os.chmod(pub_path, 0o644)
        return {
            "scheme": "ed25519",
            "key_id": key_id,
            "key_path": str(priv_path),
            "private_key_path": str(priv_path),
            "public_key_path": str(pub_path),
            "permissions": "0600",
        }

    secret_hex = secrets.token_hex(32)
    secret_bytes = secret_hex.encode("utf-8")
    key_id = hashlib.sha256(secret_bytes).hexdigest()[:16]
    secret_path = dest / "kvhawk_signing_key.hmac"
    secret_path.write_bytes(secret_bytes)
    os.chmod(secret_path, 0o600)
    return {
        "scheme": "hmac-sha256",
        "key_id": key_id,
        "key_path": str(secret_path),
        "private_key_path": str(secret_path),
        "public_key_path": None,
        "permissions": "0600",
    }


def _resolve_key_material(
    key_path: str | Path | None,
    key_env: str,
    *,
    prefer_public: bool = False,
) -> bytes | None:
    """Resolve raw key bytes from `key_path` (file or key dir) or `key_env` (path or inline key)."""
    if key_path is not None:
        kp = Path(key_path).resolve()
        if kp.is_dir():
            order = (
                ("kvhawk_signing_key.pub.pem", "kvhawk_signing_key.pem", "kvhawk_signing_key.hmac")
                if prefer_public
                else ("kvhawk_signing_key.pem", "kvhawk_signing_key.hmac", "kvhawk_signing_key.pub.pem")
            )
            for cand in order:
                cp = kp / cand
                if cp.is_file():
                    return cp.read_bytes().strip()
            raise FileNotFoundError(f"No signing key found in directory {kp}")
        if not kp.is_file():
            raise FileNotFoundError(f"Signing key file not found: {kp}")
        return kp.read_bytes().strip()

    env_val = os.environ.get(key_env, "").strip()
    if not env_val:
        return None
    cand_p = Path(env_val)
    try:
        if cand_p.is_file():
            return cand_p.read_bytes().strip()
    except OSError:
        pass
    return env_val.encode("utf-8")


def _canonical_signature_payload(
    *,
    ref: str,
    content_sha256: str,
    scheme: str,
    key_id: str,
) -> bytes:
    payload = {
        "schema": KVIMAGE_SIG_SCHEMA,
        "ref": str(ref),
        "content_sha256": str(content_sha256),
        "scheme": str(scheme),
        "key_id": str(key_id),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _fsync_file(path: Path) -> None:
    try:
        with path.open("rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_tree(root: Path) -> None:
    """Recursively fsync all files and directories under `root` before atomic publish."""
    dirs: list[Path] = [root]
    for p in sorted(root.rglob("*")):
        if p.is_file():
            _fsync_file(p)
        elif p.is_dir():
            dirs.append(p)
    for d in reversed(dirs):
        _fsync_dir(d)


@contextlib.contextmanager
def atomic_write_lock(lock_path: Path, timeout_s: float = 30.0) -> Iterator[None]:
    """Portable single-writer lock (`fcntl.flock` on POSIX, exclusive lockfile fallback on Windows)."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.1, float(timeout_s))

    if _fcntl is not None:
        fh = lp.open("a+b")
        try:
            while True:
                try:
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for KVHawk write lock: {lp}")
                    time.sleep(0.01)
            yield
        finally:
            try:
                _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
            except OSError:
                pass
            fh.close()
    else:  # pragma: no cover - Windows exclusive lockfile fallback
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for KVHawk write lock: {lp}")
                time.sleep(0.01)
        try:
            yield
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                lp.unlink(missing_ok=True)
            except OSError:
                pass


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
        _fsync_dir(dest.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_commit_dir(stage_dir: Path, dest_dir: Path, lock_path: Path | None = None) -> None:
    """Crash-safe, locked atomic directory publish: fsync tree, swap into `dest_dir`, fsync parent."""
    stage = Path(stage_dir).resolve()
    dest = Path(dest_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    lp = Path(lock_path) if lock_path is not None else (dest.parent / f".{dest.name}.lock")
    with atomic_write_lock(lp):
        _fsync_tree(stage)
        backup: Path | None = None
        if dest.exists():
            backup = dest.with_name(f".{dest.name}.old.{os.getpid()}.{secrets.token_hex(4)}")
            os.replace(dest, backup)
        try:
            os.replace(stage, dest)
            _fsync_dir(dest.parent)
        except Exception:
            if backup is not None and backup.exists() and not dest.exists():
                try:
                    os.replace(backup, dest)
                except OSError:
                    pass
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def check_image_compatibility(
    image_dir: str | Path,
    *,
    expected_format_version: str = KVIMAGE_FORMAT_VERSION,
    expected_model_weight_sha: str | None = None,
    fcd_verdict: str | None = None,
) -> dict[str, Any]:
    """Verify on-disk `.kvimage` schema version and Ridge-KV -> FCD weight-drift compatibility gate.

    Returns a structured decision dict with `action` in:
      - `"mount"`                  : exact format_version & weight match; safe to mount directly.
      - `"bridge_ridge_ok"`        : weight drifted, but FCD gate passed; Ridge-KV bridge allowed.
      - `"remint_fcd_blocked"`     : weight drifted & FCD gate blocked/unverified; clean re-mint required.
      - `"remint_format_mismatch"` : format_version mismatch or unreadable manifest; clean re-mint required.
    """
    img_d = Path(image_dir).resolve()
    man_path = img_d / "image_manifest.json"
    if not man_path.is_file():
        return {
            "action": "remint_format_mismatch",
            "compatible": False,
            "reason": f"Missing image_manifest.json in {img_d}",
            "actual_format_version": None,
            "expected_format_version": expected_format_version,
            "actual_model_weight_sha": None,
            "expected_model_weight_sha": expected_model_weight_sha,
            "fcd_verdict": fcd_verdict,
        }
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "action": "remint_format_mismatch",
            "compatible": False,
            "reason": f"Unreadable image_manifest.json in {img_d}: {exc}",
            "actual_format_version": None,
            "expected_format_version": expected_format_version,
            "actual_model_weight_sha": None,
            "expected_model_weight_sha": expected_model_weight_sha,
            "fcd_verdict": fcd_verdict,
        }

    actual_fmt = man.get("format_version")
    actual_wsha = man.get("model_weight_sha")

    if expected_format_version is not None and str(actual_fmt or "") != str(expected_format_version):
        return {
            "action": "remint_format_mismatch",
            "compatible": False,
            "reason": (
                f"format_version mismatch: image has {actual_fmt!r}, "
                f"expected {expected_format_version!r}"
            ),
            "actual_format_version": actual_fmt,
            "expected_format_version": expected_format_version,
            "actual_model_weight_sha": actual_wsha,
            "expected_model_weight_sha": expected_model_weight_sha,
            "fcd_verdict": fcd_verdict,
        }

    if expected_model_weight_sha is not None and actual_wsha != expected_model_weight_sha:
        verdict_norm = str(fcd_verdict or "").strip().upper()
        if verdict_norm in ("PASS", "OK", "BRIDGE_OK", "BRIDGE_RIDGE_OK"):
            return {
                "action": "bridge_ridge_ok",
                "compatible": True,
                "reason": (
                    f"model_weight_sha drifted ({actual_wsha!r} -> {expected_model_weight_sha!r}) "
                    f"with FCD gate verdict={verdict_norm}; Ridge-KV bridge permitted"
                ),
                "actual_format_version": actual_fmt,
                "expected_format_version": expected_format_version,
                "actual_model_weight_sha": actual_wsha,
                "expected_model_weight_sha": expected_model_weight_sha,
                "fcd_verdict": fcd_verdict,
            }
        return {
            "action": "remint_fcd_blocked",
            "compatible": False,
            "reason": (
                f"model_weight_sha drifted ({actual_wsha!r} -> {expected_model_weight_sha!r}) "
                f"and FCD gate verdict={verdict_norm or 'UNVERIFIED'}; clean re-mint required"
            ),
            "actual_format_version": actual_fmt,
            "expected_format_version": expected_format_version,
            "actual_model_weight_sha": actual_wsha,
            "expected_model_weight_sha": expected_model_weight_sha,
            "fcd_verdict": fcd_verdict,
        }

    return {
        "action": "mount",
        "compatible": True,
        "reason": f"format_version={actual_fmt!r} and model_weight_sha verified; safe to mount",
        "actual_format_version": actual_fmt,
        "expected_format_version": expected_format_version,
        "actual_model_weight_sha": actual_wsha,
        "expected_model_weight_sha": expected_model_weight_sha,
        "fcd_verdict": fcd_verdict,
    }


_SHORTLIST_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,63}")
_SHORTLIST_STOPWORDS: frozenset[str] = frozenset({
    "self", "cls", "this", "super", "true", "false", "none", "null", "void",
    "def", "class", "return", "import", "from", "as", "if", "elif", "else",
    "for", "while", "in", "not", "and", "or", "is", "try", "except", "finally",
    "with", "raise", "pass", "break", "continue", "yield", "lambda", "async",
    "await", "let", "const", "var", "fn", "pub", "struct", "enum", "impl",
    "int", "str", "float", "bool", "dict", "list", "set", "tuple", "any",
    "object", "type", "print", "len", "range", "isinstance", "none",
})


def extract_repo_token_shortlist(ws: Any, shortlist_k: int = 1024) -> dict[str, Any]:
    """Extract top-K AST/TLB domain & symbol tokens and frequencies from an indexed workspace."""
    k = max(1, int(shortlist_k))
    blocks = getattr(ws, "blocks", {}) or {}
    graph_meta = getattr(ws, "_last_graph_meta", None) or {}
    tf: dict[str, int] = {}
    df: dict[str, int] = {}
    symbol_tokens: set[str] = set()

    for bid, bm in blocks.items():
        block_seen: set[str] = set()

        def _add_tok(raw_tok: str, weight: int, is_sym: bool) -> None:
            tok = str(raw_tok or "").strip()
            if len(tok) < 2 or tok.lower() in _SHORTLIST_STOPWORDS:
                return
            tf[tok] = tf.get(tok, 0) + weight
            if is_sym:
                symbol_tokens.add(tok)
            if tok not in block_seen:
                block_seen.add(tok)
                df[tok] = df.get(tok, 0) + 1

        sym = str(getattr(bm, "symbol_name", "") or "").strip()
        scope = str(getattr(bm, "enclosing_scope", "") or "").strip()
        if sym:
            _add_tok(sym, 3, True)
        if scope:
            _add_tok(scope, 2, True)
        gm = graph_meta.get(bid)
        if gm and len(gm) >= 1:
            for d_sym in gm[0]:
                _add_tok(d_sym, 2, True)
            if len(gm) >= 3:
                for ref_sym in gm[2]:
                    _add_tok(ref_sym, 1, False)

        txt = str(getattr(bm, "text", "") or "")
        if txt.startswith("/* === FILE:"):
            nl = txt.find("\n")
            txt = txt[nl + 1 :] if nl >= 0 else ""
        for m in _SHORTLIST_IDENT_RE.finditer(txt):
            _add_tok(m.group(0), 1, False)

    n_blocks = max(1, len(blocks))
    ranked = sorted(
        tf.keys(),
        key=lambda tok: (
            -(
                float(tf[tok])
                * (1.5 if tok in symbol_tokens else 1.0)
                * math.log1p(float(n_blocks) / (1.0 + float(df.get(tok, 1))))
            ),
            -tf[tok],
            tok,
        ),
    )
    selected = ranked[:k]
    top_tokens = [
        {
            "token": tok,
            "freq": int(tf[tok]),
            "df": int(df.get(tok, 1)),
            "symbol": tok in symbol_tokens,
        }
        for tok in selected
    ]
    tlb = getattr(ws, "_lex_tlb", None)
    tlb_active = 0
    if tlb is not None and getattr(tlb, "offsets", None) is not None:
        try:
            tlb_active = int((tlb.offsets[1:] > tlb.offsets[:-1]).sum())
        except Exception:
            tlb_active = 0
    return {
        "schema": "kvhawk.shortlist/v1",
        "shortlist_k": int(k),
        "actual_k": len(top_tokens),
        "total_unique_tokens": len(tf),
        "n_blocks": len(blocks),
        "tlb_active_tokens": tlb_active,
        "top_tokens": top_tokens,
    }


def _parse_oci_ref(ref: str) -> tuple[str, str]:
    """Parse `<repo>[/subrepo][:tag]` OCI reference, rejecting path traversal or invalid separators."""
    raw = str(ref or "").strip()
    if not raw:
        raise ValueError("OCI image reference cannot be empty.")
    if any(bad in raw for bad in ("..", "\\", "\x00")) or any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid OCI image reference {ref!r}: forbidden characters.")
    if raw.startswith("/") or raw.endswith("/"):
        raise ValueError(f"Invalid OCI image reference {ref!r}: leading/trailing slash.")
    slash_idx = raw.rfind("/")
    colon_idx = raw.rfind(":")
    if colon_idx > slash_idx:
        repo = raw[:colon_idx].strip()
        tag = raw[colon_idx + 1 :].strip() or "latest"
    else:
        repo = raw
        tag = "latest"
    parts = repo.split("/")
    if not repo or any((not seg or seg.startswith(".") or ":" in seg) for seg in parts):
        raise ValueError(f"Invalid OCI repository path in {ref!r}.")
    if not tag or ":" in tag or tag.startswith("."):
        raise ValueError(f"Invalid OCI tag in {ref!r}.")
    return repo, tag


class KVImageStore:
    """Docker-style local registry for portable, SHA-256 verified `.kvimage` context snapshots."""

    def __init__(self, store_dir: str | Path | None = None):
        self.root = Path(store_dir).resolve() if store_dir is not None else DEFAULT_IMAGE_STORE.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def image_dir_for(self, ref: str) -> Path:
        name, tag = parse_image_ref(ref)
        return self.root / name / tag

    def resolve_image_dir(self, ref_or_path: str | Path) -> Path:
        cand = Path(ref_or_path)
        if cand.exists() and cand.is_dir() and (cand / "image_manifest.json").is_file():
            return cand.resolve()
        img_d = self.image_dir_for(str(ref_or_path))
        if not img_d.is_dir() or not (img_d / "image_manifest.json").is_file():
            raise FileNotFoundError(f"KVImage not found: {ref_or_path!r} (looked in {img_d})")
        return img_d.resolve()

    def build_image(
        self,
        repo_path: str | Path,
        ref: str,
        mode: str = "hybrid_cpu",
        dense_model: str | None = None,
        dense_max_tokens: int | None = None,
        dense_dim: int | None = None,
        ast_chunking: bool = True,
        secret_firewall: bool = True,
        secret_policy: str = "block",
        out_tar: str | Path | None = None,
        use_coreml: bool = False,
        accelerator: str | None = None,
        openvino_device: str | None = None,
        max_blocks: int = 50000,
        format_version: str = KVIMAGE_FORMAT_VERSION,
        model_weight_sha: str | None = None,
        shortlist: bool = False,
        shortlist_k: int = 1024,
    ) -> dict[str, Any]:
        """Compile a repository on CPU / Intel Iris Xe / Apple CoreML into a portable `.kvimage` (zero PyTorch)."""
        from .workspace import KVHawkWorkspace

        t0 = time.perf_counter()
        name, tag = parse_image_ref(ref)
        src = Path(repo_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Repository path not found: {src}")

        dest = self.image_dir_for(f"{name}:{tag}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{tag}.kvhawk_img_build_", dir=str(dest.parent)))
        try:
            ws = KVHawkWorkspace(
                repo_path=src,
                mode=mode,
                dense_model=dense_model,
                dense_max_tokens=dense_max_tokens,
                dense_dim=dense_dim,
                persist=True,
                cache_dir=stage,
                watch=False,
                git_layers=False,
                secret_firewall=secret_firewall,
                secret_policy=secret_policy,
                ast_chunking=ast_chunking,
                use_coreml=use_coreml,
                accelerator=accelerator,
                openvino_device=openvino_device,
                max_blocks=max_blocks,
            )
            shortlist_doc: dict[str, Any] | None = None
            try:
                st = ws.stats()
                if shortlist:
                    shortlist_doc = extract_repo_token_shortlist(ws, shortlist_k=shortlist_k)
            finally:
                ws.close()

            # Drop transient rebuild blobs directory inside portable `.kvimage`; retain self-contained mmap snapshot
            shutil.rmtree(stage / "blobs", ignore_errors=True)
            if shortlist_doc is not None:
                (stage / "shortlist.json").write_text(json.dumps(shortlist_doc, indent=2), encoding="utf-8")
            man_cache = json.loads((stage / "cache_manifest.json").read_text(encoding="utf-8"))
            files_sha, agg_sha = compute_image_digest(stage)
            total_bytes = sum((stage / fn).stat().st_size for fn in files_sha)
            commit_sha = git_head_sha(src) if (src.is_dir() and is_git_repo(src)) else None

            img_manifest = {
                "schema": KVIMAGE_SCHEMA,
                "format_version": str(format_version),
                "model_weight_sha": model_weight_sha,
                "name": name,
                "tag": tag,
                "ref": f"{name}:{tag}",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source_name": src.name,
                "commit_sha": commit_sha,
                "mode": str(st["mode"]),
                "model_id": str(man_cache.get("model_id", "none")),
                "vector_dim": int(man_cache.get("vector_dim", 0)),
                "quant_dtype": str(man_cache.get("quant_dtype", "none")),
                "max_tokens": int(man_cache.get("max_tokens", 0)),
                "block_size": int(man_cache.get("block_size", 511)),
                "chunker_version": str(man_cache.get("chunker_version", "line_v1")),
                "ast_parsed_files": int(st.get("ast_parsed_files", 0)),
                "n_files": int(st["n_files"]),
                "n_blocks": int(st["n_blocks"]),
                "n_symbols": int(st.get("n_symbols", 0)),
                "n_graph_edges": int(st.get("n_graph_edges", 0)),
                "total_bytes": int(total_bytes),
                "files_sha256": files_sha,
                "content_sha256": agg_sha,
            }
            if shortlist_doc is not None:
                img_manifest["shortlist_k"] = int(shortlist_doc["shortlist_k"])
                img_manifest["shortlist_sha256"] = files_sha["shortlist.json"]
                img_manifest["top_tokens"] = shortlist_doc["top_tokens"][: min(128, len(shortlist_doc["top_tokens"]))]
            (stage / "image_manifest.json").write_text(json.dumps(img_manifest, indent=2), encoding="utf-8")

            atomic_commit_dir(stage, dest)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise

        out = dict(img_manifest)
        out["image_dir"] = str(dest)
        out["build_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if out_tar is not None:
            exp = self.export_image(f"{name}:{tag}", out_tar)
            out["tar_path"] = exp["tar_path"]
            out["tar_bytes"] = exp["tar_bytes"]
        return out

    def inspect_image(self, ref_or_path: str | Path) -> dict[str, Any]:
        img_d = self.resolve_image_dir(ref_or_path)
        data = json.loads((img_d / "image_manifest.json").read_text(encoding="utf-8"))
        data["image_dir"] = str(img_d)
        return data

    def list_images(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return out
        for name_dir in sorted(self.root.iterdir()):
            if not name_dir.is_dir() or name_dir.name.startswith("."):
                continue
            for tag_dir in sorted(name_dir.iterdir()):
                mp = tag_dir / "image_manifest.json"
                if tag_dir.is_dir() and mp.is_file():
                    try:
                        data = json.loads(mp.read_text(encoding="utf-8"))
                        data["image_dir"] = str(tag_dir.resolve())
                        out.append(data)
                    except Exception:
                        continue
        out.sort(key=lambda d: (str(d.get("name", "")), str(d.get("tag", ""))))
        return out

    def _verify_content(self, img_d: Path) -> dict[str, Any]:
        man = json.loads((img_d / "image_manifest.json").read_text(encoding="utf-8"))
        if man.get("schema") != KVIMAGE_SCHEMA:
            raise ValueError(f"Unsupported KVImage schema {man.get('schema')!r}; expected {KVIMAGE_SCHEMA!r}.")
        expected_files: dict[str, str] = dict(man.get("files_sha256", {}))
        expected_agg = str(man.get("content_sha256", ""))
        if not expected_files or not expected_agg:
            raise ValueError(f"KVImage manifest missing checksum metadata in {img_d}.")

        actual_files, actual_agg = compute_image_digest(img_d, file_list=list(expected_files.keys()))
        for fn, exp_hex in expected_files.items():
            if actual_files.get(fn) != exp_hex:
                raise ValueError(
                    f"KVImage checksum mismatch on {fn!r} in {img_d}: expected {exp_hex}, got {actual_files.get(fn)}."
                )
        if actual_agg != expected_agg:
            raise ValueError(f"KVImage aggregate checksum mismatch in {img_d}: expected {expected_agg}, got {actual_agg}.")
        return man

    def sign_image(
        self,
        ref_or_path: str | Path,
        key_path: str | Path | None = None,
        key_env: str = "KVHAWK_SIGNING_KEY",
    ) -> dict[str, Any]:
        """Sign a verified `.kvimage` writing `image_signature.json` bound to `content_sha256` and `ref`."""
        img_d = self.resolve_image_dir(ref_or_path)
        man = self._verify_content(img_d)
        key_bytes = _resolve_key_material(key_path, key_env, prefer_public=False)
        if not key_bytes:
            raise ValueError(f"Signing key required via key_path or environment variable {key_env!r}.")

        ref_str = str(man["ref"])
        content_sha = str(man["content_sha256"])

        if b"-----BEGIN " in key_bytes:
            backend = _ed25519_backend()
            if backend is None:
                raise RuntimeError("cryptography package is required to sign with Ed25519 PEM keys.")
            Ed25519PrivateKey, _Ed25519PublicKey, serialization = backend
            try:
                priv = serialization.load_pem_private_key(key_bytes, password=None)
            except Exception as exc:
                raise ValueError(f"Failed loading Ed25519 private key: {exc}") from exc
            if not isinstance(priv, Ed25519PrivateKey):
                raise ValueError("Unsupported PEM key type; expected Ed25519 private key.")
            pub_pem = priv.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            scheme = "ed25519"
            key_id = hashlib.sha256(pub_pem).hexdigest()[:16]
            canonical = _canonical_signature_payload(
                ref=ref_str,
                content_sha256=content_sha,
                scheme=scheme,
                key_id=key_id,
            )
            sig_b64 = base64.b64encode(priv.sign(canonical)).decode("ascii")
            sig_doc: dict[str, Any] = {
                "schema": KVIMAGE_SIG_SCHEMA,
                "ref": ref_str,
                "content_sha256": content_sha,
                "scheme": scheme,
                "key_id": key_id,
                "signed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "signature": sig_b64,
                "public_key_pem": pub_pem.decode("utf-8"),
            }
        else:
            scheme = "hmac-sha256"
            key_id = hashlib.sha256(key_bytes).hexdigest()[:16]
            canonical = _canonical_signature_payload(
                ref=ref_str,
                content_sha256=content_sha,
                scheme=scheme,
                key_id=key_id,
            )
            mac = hmac.new(key_bytes, canonical, hashlib.sha256).digest()
            sig_doc = {
                "schema": KVIMAGE_SIG_SCHEMA,
                "ref": ref_str,
                "content_sha256": content_sha,
                "scheme": scheme,
                "key_id": key_id,
                "signed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "signature": base64.b64encode(mac).decode("ascii"),
            }

        sig_path = img_d / "image_signature.json"
        _atomic_write_bytes(sig_path, (json.dumps(sig_doc, indent=2) + "\n").encode("utf-8"))
        out = dict(sig_doc)
        out["image_dir"] = str(img_d)
        out["signature_path"] = str(sig_path)
        return out

    def verify_image(
        self,
        ref_or_path: str | Path,
        key_path: str | Path | None = None,
        key_env: str = "KVHAWK_SIGNING_KEY",
        require_signature: bool = False,
    ) -> dict[str, Any]:
        img_d = self.resolve_image_dir(ref_or_path)
        man = self._verify_content(img_d)

        sig_path = img_d / "image_signature.json"
        sig_verified = False
        sig_scheme: str | None = None
        sig_key_id: str | None = None

        if not sig_path.is_file():
            if require_signature:
                raise ValueError(f"KVImage missing required image_signature.json in {img_d}.")
        else:
            try:
                sig_doc = json.loads(sig_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Malformed image_signature.json in {img_d}: {exc}") from exc
            if not isinstance(sig_doc, dict) or sig_doc.get("schema") != KVIMAGE_SIG_SCHEMA:
                raise ValueError(f"Unsupported or invalid image_signature.json schema in {img_d}.")
            if str(sig_doc.get("content_sha256", "")) != str(man["content_sha256"]):
                raise ValueError(
                    f"KVImage signature content_sha256 mismatch in {img_d}: "
                    f"expected {man['content_sha256']}, got {sig_doc.get('content_sha256')}."
                )
            if str(sig_doc.get("ref", "")) != str(man["ref"]):
                raise ValueError(
                    f"KVImage signature ref mismatch in {img_d}: "
                    f"expected {man['ref']!r}, got {sig_doc.get('ref')!r}."
                )

            sig_scheme = str(sig_doc.get("scheme", "")).strip().lower()
            sig_key_id = str(sig_doc.get("key_id", "")).strip()
            raw_sig_b64 = str(sig_doc.get("signature", "")).strip()
            if not sig_scheme or not sig_key_id or not raw_sig_b64:
                raise ValueError(f"KVImage signature missing required fields in {img_d}.")
            try:
                sig_bytes = base64.b64decode(raw_sig_b64, validate=True)
            except Exception as exc:
                raise ValueError(f"Invalid base64 signature encoding in {img_d}: {exc}") from exc

            canonical = _canonical_signature_payload(
                ref=str(man["ref"]),
                content_sha256=str(man["content_sha256"]),
                scheme=sig_scheme,
                key_id=sig_key_id,
            )
            key_bytes = _resolve_key_material(key_path, key_env, prefer_public=True)

            if sig_scheme == "ed25519":
                backend = _ed25519_backend()
                if backend is None:
                    raise RuntimeError("cryptography package is required to verify Ed25519 signatures.")
                _Ed25519PrivateKey, Ed25519PublicKey, serialization = backend

                if key_bytes is not None:
                    pem_bytes = key_bytes
                else:
                    embedded_pem = str(sig_doc.get("public_key_pem", "")).strip()
                    if not embedded_pem:
                        raise ValueError(f"Missing public key for Ed25519 signature verification in {img_d}.")
                    pem_bytes = embedded_pem.encode("utf-8")

                try:
                    try:
                        pub = serialization.load_pem_public_key(pem_bytes)
                    except Exception:
                        priv = serialization.load_pem_private_key(pem_bytes, password=None)
                        pub = priv.public_key()
                except Exception as exc:
                    raise ValueError(f"Failed loading Ed25519 verification key: {exc}") from exc
                if not isinstance(pub, Ed25519PublicKey):
                    raise ValueError("Unsupported key type for Ed25519 verification.")

                pub_pem = pub.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                )
                actual_key_id = hashlib.sha256(pub_pem).hexdigest()[:16]
                if actual_key_id != sig_key_id:
                    raise ValueError(
                        f"KVImage signature key_id mismatch in {img_d}: expected {sig_key_id}, got {actual_key_id}."
                    )
                try:
                    pub.verify(sig_bytes, canonical)
                except Exception as exc:
                    raise ValueError(f"Invalid Ed25519 signature for KVImage in {img_d}.") from exc
                sig_verified = True

            elif sig_scheme == "hmac-sha256":
                if key_bytes is None:
                    if require_signature:
                        raise ValueError(
                            f"Verification key required via key_path or {key_env!r} for hmac-sha256 signature in {img_d}."
                        )
                    sig_verified = False
                else:
                    actual_key_id = hashlib.sha256(key_bytes).hexdigest()[:16]
                    if actual_key_id != sig_key_id:
                        raise ValueError(
                            f"KVImage HMAC key_id mismatch in {img_d}: expected {sig_key_id}, got {actual_key_id}."
                        )
                    expected_mac = hmac.new(key_bytes, canonical, hashlib.sha256).digest()
                    if not hmac.compare_digest(sig_bytes, expected_mac):
                        raise ValueError(f"Invalid HMAC-SHA256 signature for KVImage in {img_d}.")
                    sig_verified = True
            else:
                raise ValueError(f"Unsupported KVImage signature scheme {sig_scheme!r} in {img_d}.")

        man["image_dir"] = str(img_d)
        man["verified"] = True
        man["signature_verified"] = bool(sig_verified)
        if sig_scheme is not None:
            man["signature_scheme"] = sig_scheme
            man["key_id"] = sig_key_id
        return man

    def remove_image(self, ref: str) -> dict[str, Any]:
        name, tag = parse_image_ref(ref)
        img_d = self.image_dir_for(f"{name}:{tag}")
        if not img_d.exists():
            raise FileNotFoundError(f"KVImage not found: {name}:{tag}")
        shutil.rmtree(img_d)
        parent = img_d.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
        return {"removed": f"{name}:{tag}", "image_dir": str(img_d)}

    def export_image(self, ref_or_path: str | Path, out_path: str | Path) -> dict[str, Any]:
        man = self.verify_image(ref_or_path)
        img_d = Path(man["image_dir"])
        out_p = Path(out_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
        include_files = ["image_manifest.json", *sorted(man["files_sha256"].keys())]
        has_sig = (img_d / "image_signature.json").is_file()
        if has_sig:
            include_files.append("image_signature.json")
        try:
            with tarfile.open(tmp_p, "w:gz") as tf:
                for fn in include_files:
                    tf.add(img_d / fn, arcname=fn, recursive=False)
            os.replace(tmp_p, out_p)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise
        return {
            "ref": man["ref"],
            "tar_path": str(out_p),
            "tar_bytes": int(out_p.stat().st_size),
            "content_sha256": man["content_sha256"],
            "signed": has_sig,
        }

    def import_image(
        self,
        source: str | Path,
        ref: str | None = None,
        verify: bool = True,
        key_path: str | Path | None = None,
        key_env: str = "KVHAWK_SIGNING_KEY",
        require_signature: bool = False,
    ) -> dict[str, Any]:
        """Import a `.kvimg.tar.gz`, image directory, or `http(s)://` URL cleanly after SHA-256 check."""
        src_str = str(source).strip()
        dl_tmp: Path | None = None
        stage = Path(tempfile.mkdtemp(prefix="kvhawk_img_import_", dir=str(self.root)))
        try:
            if src_str.startswith("http://") or src_str.startswith("https://"):
                fd, dl_name = tempfile.mkstemp(prefix="kvhawk_dl_", suffix=".kvimg.tar.gz", dir=str(self.root))
                os.close(fd)
                dl_tmp = Path(dl_name)
                req = urllib.request.Request(src_str, headers={"Accept": "application/gzip, application/octet-stream"})
                with urllib.request.urlopen(req, timeout=120.0) as resp, dl_tmp.open("wb") as out_fh:
                    shutil.copyfileobj(resp, out_fh)
                src_p = dl_tmp
            else:
                src_p = Path(src_str).resolve()

            if not src_p.exists():
                raise FileNotFoundError(f"KVImage import source not found: {source}")

            if src_p.is_dir():
                man_p = src_p / "image_manifest.json"
                if not man_p.is_file():
                    raise FileNotFoundError(f"Missing image_manifest.json in {src_p}")
                raw_man = json.loads(man_p.read_text(encoding="utf-8"))
                copy_names = ["image_manifest.json", *list(raw_man.get("files_sha256", {}).keys())]
                if (src_p / "image_signature.json").is_file():
                    copy_names.append("image_signature.json")
                for fn in copy_names:
                    fp = src_p / fn
                    if not fp.is_file():
                        raise FileNotFoundError(f"Missing image artifact {fn!r} in {src_p}")
                    shutil.copy2(fp, stage / Path(fn).name)
            else:
                with tarfile.open(src_p, "r:gz") as tf:
                    for member in tf.getmembers():
                        mname = member.name
                        if (
                            not mname
                            or mname.startswith("/")
                            or mname.startswith("\\")
                            or ".." in Path(mname).parts
                            or member.issym()
                            or member.islnk()
                            or member.isdir()
                            or "/" in mname
                        ):
                            raise ValueError(f"Blocked unsafe tar member in KVImage archive: {mname!r}")
                        if not member.isfile():
                            raise ValueError(f"Blocked non-regular tar member in KVImage archive: {mname!r}")
                        src_fh = tf.extractfile(member)
                        if src_fh is None:
                            raise ValueError(f"Failed reading archive member: {mname!r}")
                        with src_fh, (stage / mname).open("wb") as dst_fh:
                            shutil.copyfileobj(src_fh, dst_fh)

            man_stage = json.loads((stage / "image_manifest.json").read_text(encoding="utf-8"))
            if verify:
                man_stage = self.verify_image(
                    stage,
                    key_path=key_path,
                    key_env=key_env,
                    require_signature=require_signature,
                )
            else:
                man_stage["signature_verified"] = False

            target_ref = ref or man_stage.get("ref") or f"{man_stage.get('name', 'image')}:{man_stage.get('tag', 'latest')}"
            t_name, t_tag = parse_image_ref(str(target_ref))
            man_stage["name"] = t_name
            man_stage["tag"] = t_tag
            man_stage["ref"] = f"{t_name}:{t_tag}"
            (stage / "image_manifest.json").write_text(json.dumps(man_stage, indent=2), encoding="utf-8")

            dest = self.image_dir_for(f"{t_name}:{t_tag}")
            atomic_commit_dir(stage, dest)
            man_stage["image_dir"] = str(dest)
            man_stage["verified"] = bool(verify)
            return man_stage
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        finally:
            if dl_tmp is not None:
                dl_tmp.unlink(missing_ok=True)


class OCIRegistryClient:
    """OCI Distribution v2 & local `file://` content-addressed registry client for `.kvimage` snapshots."""

    def __init__(
        self,
        registry_url: str,
        token: str | None = None,
        store: KVImageStore | None = None,
        timeout: float = 60.0,
    ):
        raw_url = str(registry_url or "").strip()
        if not raw_url:
            raise ValueError("registry_url cannot be empty.")
        norm_url = raw_url.replace("\\", "/") if raw_url.lower().startswith("file://") else raw_url
        parsed = urllib.parse.urlparse(norm_url)
        if parsed.scheme == "file":
            self._is_file = True
            if len(parsed.netloc) == 2 and parsed.netloc[1] == ":" and parsed.netloc[0].isalpha():
                raw_p = f"{parsed.netloc}{parsed.path}"
            else:
                raw_p = parsed.path
            self._file_root = Path(urllib.request.url2pathname(raw_p)).resolve()
            self.registry_url = self._file_root.as_uri()
        elif parsed.scheme in ("http", "https"):
            self._is_file = False
            self._file_root = None
            self.registry_url = raw_url.rstrip("/")
        else:
            raise ValueError(f"Unsupported OCI registry URL scheme {parsed.scheme!r} in {registry_url!r}.")
        self.token = token
        self.store = store if store is not None else KVImageStore()
        self.timeout = float(timeout)

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _http_request(
        self,
        method: str,
        url: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._auth_headers(headers),
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = int(getattr(resp, "status", resp.getcode()))
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read()
            return status, resp_headers, body

    def _http_blob_exists(self, repo: str, hex_digest: str) -> bool:
        url = f"{self.registry_url}/v2/{repo}/blobs/sha256:{hex_digest}"
        try:
            status, _hdrs, _body = self._http_request("HEAD", url)
            return status == 200
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def _http_upload_blob(self, repo: str, hex_digest: str, data: bytes) -> None:
        init_url = f"{self.registry_url}/v2/{repo}/blobs/uploads/"
        status, hdrs, _body = self._http_request("POST", init_url, data=b"", headers={"Content-Length": "0"})
        if status not in (200, 201, 202):
            raise RuntimeError(f"OCI upload initiation failed ({status}) for {repo}")
        location = hdrs.get("location")
        if not location:
            raise RuntimeError(f"OCI registry missing Location header on upload initiation for {repo}")
        upload_url = urllib.parse.urljoin(f"{self.registry_url}/", location)
        sep = "&" if "?" in upload_url else "?"
        put_url = f"{upload_url}{sep}digest=sha256:{hex_digest}"
        put_status, _put_hdrs, _put_body = self._http_request(
            "PUT",
            put_url,
            data=data,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(data)),
            },
        )
        if put_status not in (200, 201, 202, 204):
            raise RuntimeError(f"OCI blob PUT failed ({put_status}) for sha256:{hex_digest}")

    def push_image(self, ref: str | Path, remote_ref: str | None = None) -> dict[str, Any]:
        """Push a verified `.kvimage` to `file://` or OCI Distribution v2 HTTP(S) registry with blob dedup."""
        man = self.store.verify_image(ref)
        img_d = Path(man["image_dir"])
        target_remote = remote_ref or str(man["ref"])
        repo, tag = _parse_oci_ref(target_remote)

        # Collect config blob (`image_manifest.json`) + artifact layers (+ optional `image_signature.json`)
        config_bytes = (img_d / "image_manifest.json").read_bytes()
        config_hex = hashlib.sha256(config_bytes).hexdigest()
        config_desc = {
            "mediaType": OCI_CONFIG_MEDIA_TYPE,
            "digest": f"sha256:{config_hex}",
            "size": len(config_bytes),
        }

        layer_names = list(sorted(man["files_sha256"].keys()))
        if (img_d / "image_signature.json").is_file():
            layer_names.append("image_signature.json")

        blobs_to_push: list[tuple[str, str, bytes]] = [("image_manifest.json", config_hex, config_bytes)]
        layers_desc: list[dict[str, Any]] = []
        for fn in layer_names:
            raw = (img_d / fn).read_bytes()
            hex_d = hashlib.sha256(raw).hexdigest()
            blobs_to_push.append((fn, hex_d, raw))
            layers_desc.append(
                {
                    "mediaType": OCI_LAYER_MEDIA_TYPE,
                    "digest": f"sha256:{hex_d}",
                    "size": len(raw),
                    "annotations": {
                        "org.opencontainers.image.title": fn,
                    },
                }
            )

        oci_manifest = {
            "schemaVersion": 2,
            "mediaType": OCI_MANIFEST_MEDIA_TYPE,
            "config": config_desc,
            "layers": layers_desc,
            "annotations": {
                "org.kvhawk.ref": str(man["ref"]),
                "org.kvhawk.content_sha256": str(man["content_sha256"]),
            },
        }
        manifest_bytes = (json.dumps(oci_manifest, indent=2) + "\n").encode("utf-8")
        manifest_hex = hashlib.sha256(manifest_bytes).hexdigest()

        uploaded_blobs = 0
        skipped_blobs = 0
        bytes_uploaded = 0
        bytes_skipped = 0

        if self._is_file:
            assert self._file_root is not None
            blobs_dir = self._file_root / "blobs" / "sha256"
            blobs_dir.mkdir(parents=True, exist_ok=True)
            for _fn, hex_d, raw in blobs_to_push:
                blob_p = blobs_dir / hex_d
                if blob_p.is_file() and blob_p.stat().st_size == len(raw):
                    skipped_blobs += 1
                    bytes_skipped += len(raw)
                else:
                    _atomic_write_bytes(blob_p, raw)
                    uploaded_blobs += 1
                    bytes_uploaded += len(raw)
            man_p = self._file_root / "manifests" / repo / f"{tag}.json"
            _atomic_write_bytes(man_p, manifest_bytes)
        else:
            for _fn, hex_d, raw in blobs_to_push:
                if self._http_blob_exists(repo, hex_d):
                    skipped_blobs += 1
                    bytes_skipped += len(raw)
                else:
                    self._http_upload_blob(repo, hex_d, raw)
                    uploaded_blobs += 1
                    bytes_uploaded += len(raw)
            man_url = f"{self.registry_url}/v2/{repo}/manifests/{tag}"
            st_code, _hdrs, _body = self._http_request(
                "PUT",
                man_url,
                data=manifest_bytes,
                headers={
                    "Content-Type": OCI_MANIFEST_MEDIA_TYPE,
                    "Content-Length": str(len(manifest_bytes)),
                },
            )
            if st_code not in (200, 201, 202):
                raise RuntimeError(f"OCI manifest PUT failed ({st_code}) for {repo}:{tag}")

        return {
            "registry": self.registry_url,
            "local_ref": man["ref"],
            "remote_ref": f"{repo}:{tag}",
            "manifest_digest": f"sha256:{manifest_hex}",
            "content_sha256": man["content_sha256"],
            "total_blobs": len(blobs_to_push),
            "uploaded_blobs": uploaded_blobs,
            "skipped_blobs": skipped_blobs,
            "bytes_uploaded": bytes_uploaded,
            "bytes_skipped": bytes_skipped,
        }

    def _fetch_blob(self, repo: str, digest: str) -> bytes:
        if not digest.startswith("sha256:"):
            raise ValueError(f"Unsupported OCI blob digest {digest!r}; expected sha256:<hex>.")
        hex_d = digest.split(":", 1)[1].strip().lower()
        if self._is_file:
            assert self._file_root is not None
            blob_p = self._file_root / "blobs" / "sha256" / hex_d
            if not blob_p.is_file():
                raise FileNotFoundError(f"Missing OCI blob sha256:{hex_d} in {self._file_root}")
            raw = blob_p.read_bytes()
        else:
            url = f"{self.registry_url}/v2/{repo}/blobs/sha256:{hex_d}"
            _st, _hdrs, raw = self._http_request("GET", url)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != hex_d:
            raise ValueError(f"OCI blob digest mismatch for {digest}: got sha256:{actual}")
        return raw

    def pull_image(
        self,
        remote_ref: str,
        local_ref: str | None = None,
        verify: bool = True,
        require_signature: bool = False,
        key_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Pull a `.kvimage` from `file://` or OCI Distribution v2 HTTP(S) registry into local store."""
        repo, tag = _parse_oci_ref(remote_ref)
        if self._is_file:
            assert self._file_root is not None
            man_p = self._file_root / "manifests" / repo / f"{tag}.json"
            if not man_p.is_file():
                raise FileNotFoundError(f"OCI manifest not found for {repo}:{tag} in {self._file_root}")
            oci_man = json.loads(man_p.read_text(encoding="utf-8"))
        else:
            man_url = f"{self.registry_url}/v2/{repo}/manifests/{tag}"
            _st, _hdrs, man_raw = self._http_request(
                "GET",
                man_url,
                headers={
                    "Accept": f"{OCI_MANIFEST_MEDIA_TYPE}, application/vnd.docker.distribution.manifest.v2+json, application/json",
                },
            )
            oci_man = json.loads(man_raw.decode("utf-8"))

        cfg_desc = oci_man.get("config") or {}
        layers = oci_man.get("layers") or []
        if not cfg_desc.get("digest"):
            raise ValueError(f"OCI manifest missing config digest for {repo}:{tag}")

        stage = Path(tempfile.mkdtemp(prefix="kvhawk_oci_pull_", dir=str(self.store.root)))
        pulled_blobs = 0
        try:
            cfg_raw = self._fetch_blob(repo, str(cfg_desc["digest"]))
            (stage / "image_manifest.json").write_bytes(cfg_raw)
            pulled_blobs += 1

            for layer in layers:
                ann = layer.get("annotations") or {}
                fn = str(ann.get("org.opencontainers.image.title", "")).strip()
                if (
                    not fn
                    or "/" in fn
                    or "\\" in fn
                    or ".." in Path(fn).parts
                    or fn.startswith(".")
                ):
                    raise ValueError(f"Unsafe or missing layer filename annotation in OCI manifest: {fn!r}")
                blob_raw = self._fetch_blob(repo, str(layer["digest"]))
                (stage / fn).write_bytes(blob_raw)
                pulled_blobs += 1

            man_stage = json.loads((stage / "image_manifest.json").read_text(encoding="utf-8"))
            if verify:
                man_stage = self.store.verify_image(
                    stage,
                    key_path=key_path,
                    require_signature=require_signature,
                )
            else:
                man_stage["signature_verified"] = False

            default_local = f"{repo.rsplit('/', 1)[-1]}:{tag}"
            target_ref = local_ref or default_local
            t_name, t_tag = parse_image_ref(str(target_ref))
            man_stage["name"] = t_name
            man_stage["tag"] = t_tag
            man_stage["ref"] = f"{t_name}:{t_tag}"
            (stage / "image_manifest.json").write_text(json.dumps(man_stage, indent=2), encoding="utf-8")

            dest = self.store.image_dir_for(f"{t_name}:{t_tag}")
            atomic_commit_dir(stage, dest)

            man_stage["image_dir"] = str(dest)
            man_stage["verified"] = bool(verify)
            man_stage["remote_ref"] = f"{repo}:{tag}"
            man_stage["pulled_blobs"] = pulled_blobs
            return man_stage
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
