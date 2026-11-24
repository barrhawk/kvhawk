"""Portable signed `.kvimage` registry, tar export/import, and SHA-256 verification."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from .git_layers import git_head_sha, is_git_repo

KVIMAGE_SCHEMA = "kvhawk.kvimage/v1"
DEFAULT_IMAGE_STORE = Path(os.environ.get("KVHAWK_HOME", str(Path.home() / ".kvhawk"))) / "images"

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
        dense_max_tokens: int = 128,
        ast_chunking: bool = True,
        secret_firewall: bool = True,
        secret_policy: str = "block",
        out_tar: str | Path | None = None,
    ) -> dict[str, Any]:
        """Compile a repository on CPU into a portable signed `.kvimage` directory (zero PyTorch)."""
        from .workspace import KVHawkWorkspace

        t0 = time.perf_counter()
        name, tag = parse_image_ref(ref)
        src = Path(repo_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Repository path not found: {src}")

        dest = self.image_dir_for(f"{name}:{tag}")
        stage = Path(tempfile.mkdtemp(prefix="kvhawk_img_build_", dir=str(self.root)))
        try:
            ws = KVHawkWorkspace(
                repo_path=src,
                mode=mode,
                dense_model=dense_model,
                dense_max_tokens=dense_max_tokens,
                persist=True,
                cache_dir=stage,
                watch=False,
                git_layers=False,
                secret_firewall=secret_firewall,
                secret_policy=secret_policy,
                ast_chunking=ast_chunking,
            )
            try:
                st = ws.stats()
            finally:
                ws.close()

            # Drop transient rebuild blobs directory inside portable `.kvimage`; retain self-contained mmap snapshot
            shutil.rmtree(stage / "blobs", ignore_errors=True)
            man_cache = json.loads((stage / "cache_manifest.json").read_text(encoding="utf-8"))
            files_sha, agg_sha = compute_image_digest(stage)
            total_bytes = sum((stage / fn).stat().st_size for fn in files_sha)
            commit_sha = git_head_sha(src) if (src.is_dir() and is_git_repo(src)) else None

            img_manifest = {
                "schema": KVIMAGE_SCHEMA,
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
            (stage / "image_manifest.json").write_text(json.dumps(img_manifest, indent=2), encoding="utf-8")

            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            os.replace(stage, dest)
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

    def verify_image(self, ref_or_path: str | Path) -> dict[str, Any]:
        img_d = self.resolve_image_dir(ref_or_path)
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
        man["image_dir"] = str(img_d)
        man["verified"] = True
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
        }

    def import_image(
        self,
        source: str | Path,
        ref: str | None = None,
        verify: bool = True,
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
                man_stage = self.verify_image(stage)

            target_ref = ref or man_stage.get("ref") or f"{man_stage.get('name', 'image')}:{man_stage.get('tag', 'latest')}"
            t_name, t_tag = parse_image_ref(str(target_ref))
            man_stage["name"] = t_name
            man_stage["tag"] = t_tag
            man_stage["ref"] = f"{t_name}:{t_tag}"
            (stage / "image_manifest.json").write_text(json.dumps(man_stage, indent=2), encoding="utf-8")

            dest = self.image_dir_for(f"{t_name}:{t_tag}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            os.replace(stage, dest)
            man_stage["image_dir"] = str(dest)
            man_stage["verified"] = bool(verify)
            return man_stage
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        finally:
            if dl_tmp is not None:
                dl_tmp.unlink(missing_ok=True)
