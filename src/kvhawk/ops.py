"""Production operational utilities: `run_doctor`, `pull_onnx_model`, and `init_mcp_config` (zero PyTorch)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import re
import socket
import stat
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Iterable

from .colbert_reranker import is_colbert_model_path
from .images import KVImageStore, _atomic_write_bytes, _sha256_file
from .lean_colbert_reranker import _LEAN_COLBERT_ONNX_CANDIDATES, is_lean_colbert_model_path
from .onnx_embedder import (
    ONNX_MODEL_PRESETS,
    _physical_cpu_cores,
    _recommended_cpu_threads,
    _select_onnx_candidates,
    detect_intel_hardware,
    resolve_onnx_model_spec,
)
from .onnx_reranker import (
    ONNX_RERANKER_METADATA,
    ONNX_RERANKER_PRESETS,
    _MIRROR_BY_REPO,
    _PRESET_ALIASES,
    is_colbert_reranker_spec,
    is_lean_colbert_reranker_spec,
)

MCP_CLIENT_RELATIVE_PATHS: dict[str, str] = {
    "claude": ".mcp.json",
    "claude_code": ".mcp.json",
    "claude_desktop": "claude_desktop_config.json",
    "cursor": ".cursor/mcp.json",
    "antigravity": ".gemini/antigravity/mcp_config.json",
    "hermes": ".hermes/mcp.json",
    "codex": ".codex/config.toml",
    "opencode": ".config/opencode/opencode.json",
    "windsurf": ".codeium/windsurf/mcp_config.json",
}

MCP_PROFILES: tuple[str, ...] = ("agent", "daily", "full")


def _check_uds_daemon(socket_path: str | Path | None = None) -> dict[str, Any]:
    """Check UDS daemon health via `UnixSocketKVHawkClient` when `local_daemon.py` is available."""
    sock_str = str(socket_path) if socket_path is not None else None
    has_mod = "kvhawk.local_daemon" in sys.modules or importlib.util.find_spec("kvhawk.local_daemon") is not None
    if not has_mod:
        return {
            "available": False,
            "healthy": False,
            "socket_path": sock_str,
            "reason": "local_daemon_not_present",
        }
    try:
        mod = importlib.import_module("kvhawk.local_daemon")
        client_cls = getattr(mod, "UnixSocketKVHawkClient", None)
        if client_cls is None:
            return {
                "available": False,
                "healthy": False,
                "socket_path": sock_str,
                "reason": "UnixSocketKVHawkClient_missing",
            }
        client = client_cls(sock_str) if sock_str is not None else client_cls()
        payload: Any = None
        for meth_name in ("health", "ping", "stats"):
            meth = getattr(client, meth_name, None)
            if callable(meth):
                payload = meth()
                break
        if isinstance(payload, dict):
            healthy = bool(payload.get("ok", payload.get("healthy", True)))
        else:
            healthy = bool(payload) if payload is not None else True
        return {
            "available": True,
            "healthy": healthy,
            "socket_path": str(getattr(client, "socket_path", sock_str or "")),
            "details": payload,
        }
    except Exception as exc:
        return {
            "available": True,
            "healthy": False,
            "socket_path": sock_str,
            "error": str(exc),
        }


def run_doctor(
    store_dir: str | Path | None = None,
    socket_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect host CPU/ONNX/Tree-sitter/KVImage/UDS health without importing torch, triton, or transformers."""
    ort_spec = importlib.util.find_spec("onnxruntime")
    ort_available = ort_spec is not None
    ort_version: str | None = None
    ort_providers: list[str] = []
    if ort_available:
        try:
            import onnxruntime as ort

            ort_version = str(getattr(ort, "__version__", "unknown"))
            ort_providers = list(ort.get_available_providers())
        except Exception:
            ort_available = False

    ts_available = importlib.util.find_spec("tree_sitter") is not None
    tslp_available = importlib.util.find_spec("tree_sitter_language_pack") is not None
    ts_lang_count = 0
    ts_manifest_count = 0
    ts_parser_ok = False
    if tslp_available:
        try:
            import tree_sitter_language_pack as tslp

            lc = getattr(tslp, "language_count", None)
            if callable(lc):
                ts_lang_count = int(lc())
            else:
                avail = getattr(tslp, "available_languages", None)
                if callable(avail):
                    ts_lang_count = len(avail())
            man_fn = getattr(tslp, "manifest_languages", None)
            if callable(man_fn):
                ts_manifest_count = len(man_fn())
            if ts_lang_count == 0 and ts_manifest_count > 0:
                ts_lang_count = ts_manifest_count
            get_lang = getattr(tslp, "get_language", None)
            if callable(get_lang):
                try:
                    ts_parser_ok = get_lang("python") is not None
                except Exception:
                    ts_parser_ok = False
        except Exception:
            pass

    store = KVImageStore(store_dir)
    images = store.list_images()

    torch_spec = importlib.util.find_spec("torch")
    triton_spec = importlib.util.find_spec("triton")
    transformers_spec = importlib.util.find_spec("transformers")
    crypto_spec = importlib.util.find_spec("cryptography")
    tokenizers_spec = importlib.util.find_spec("tokenizers")
    hf_hub_spec = importlib.util.find_spec("huggingface_hub")

    daemon_info = _check_uds_daemon(socket_path)
    phys_cores = _physical_cpu_cores()
    intel_hw = detect_intel_hardware()
    ov_available = "OpenVINOExecutionProvider" in ort_providers
    coreml_available = "CoreMLExecutionProvider" in ort_providers
    if intel_hw.get("has_avx_vnni"):
        rec_acc = "cpu_avx_vnni"
        if ov_available and intel_hw.get("intel_render_rw"):
            intel_hint = "Raptor Lake AVX-VNNI INT8 is default (3.8x faster than dynamic OpenVINO GPU on 22M encoders); pass --iris-xe to offload ingestion onto iGPU."
        else:
            intel_hint = "Raptor Lake AVX-VNNI INT8 active (optimal default for zero-PyTorch CPU ingestion)."
    elif ov_available and intel_hw.get("intel_render_rw"):
        rec_acc = "openvino:GPU_FP16"
        intel_hint = "Intel iGPU OpenVINO GPU EP ready (use --iris-xe or auto)."
    elif intel_hw.get("intel_igpu_detected") and not ov_available:
        rec_acc = "cpu_avx_vnni" if intel_hw.get("has_avx_vnni") else "cpu"
        intel_hint = "Intel iGPU detected; install `pip install 'kvhawk[intel]'` (onnxruntime-openvino) + Intel compute-runtime for Iris Xe FP16 ingestion."
    elif intel_hw.get("intel_igpu_detected") and not intel_hw.get("intel_render_rw"):
        rec_acc = "cpu_avx_vnni" if intel_hw.get("has_avx_vnni") else "cpu"
        intel_hint = "Intel iGPU detected but /dev/dri/renderD* is not read/write; add user to `render`/`video` group (`sudo usermod -aG render,video $USER`)."
    elif coreml_available:
        rec_acc = "coreml"
        intel_hint = "Apple CoreML EP available (use --use-coreml)."
    else:
        rec_acc = "cpu_avx_vnni" if intel_hw.get("has_avx_vnni") else "cpu"
        intel_hint = None

    ok = (
        sys.version_info >= (3, 11)
        and ort_available
        and ts_available
        and tslp_available
        and (ts_lang_count > 0 or ts_manifest_count > 0 or ts_parser_ok)
    )

    return {
        "ok": bool(ok),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "physical_cpu_cores": int(phys_cores),
            "logical_cpu_cores": int(os.cpu_count() or phys_cores),
            "recommended_cpu_threads": int(_recommended_cpu_threads(intel_hw)),
        },
        "hardware": {
            **intel_hw,
            "openvino_ep_available": bool(ov_available),
            "coreml_ep_available": bool(coreml_available),
            "recommended_accelerator": rec_acc,
            "hint": intel_hint,
        },
        "onnxruntime": {
            "available": ort_available,
            "version": ort_version,
            "providers": ort_providers,
        },
        "tree_sitter": {
            "available": ts_available,
            "language_pack_available": tslp_available,
            "language_count": ts_lang_count,
            "manifest_language_count": ts_manifest_count,
            "parser_smoke_ok": ts_parser_ok,
        },
        "dependencies": {
            "tokenizers": tokenizers_spec is not None,
            "huggingface_hub": hf_hub_spec is not None,
            "cryptography": crypto_spec is not None,
        },
        "image_store": {
            "store_dir": str(store.root),
            "kvimage_count": len(images),
        },
        "uds_daemon": daemon_info,
        "optional_gpu": {
            "torch_available": torch_spec is not None,
            "triton_available": triton_spec is not None,
            "transformers_available": transformers_spec is not None,
            "torch_imported": "torch" in sys.modules,
            "triton_imported": "triton" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
        },
    }


def pull_onnx_model(
    preset_or_id: str,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve an ONNX preset/repo/local path, fetch weights + tokenizer, and write a SHA-256 pin receipt."""
    raw_spec = str(preset_or_id or "").strip()
    if not raw_spec:
        raise ValueError("preset_or_id cannot be empty.")
    preset_key = raw_spec.lower()
    preset_name: str | None = None
    repos_to_try: list[str]
    if preset_key in ONNX_MODEL_PRESETS:
        preset_name = preset_key
        model_id, max_tokens = resolve_onnx_model_spec(raw_spec, None)
        repos_to_try = [model_id]
    else:
        rr_alias = _PRESET_ALIASES.get(preset_key, preset_key)
        if rr_alias in ONNX_RERANKER_PRESETS:
            preset_name = rr_alias
            model_id, max_tokens = ONNX_RERANKER_PRESETS[rr_alias]
            meta = ONNX_RERANKER_METADATA.get(rr_alias, {})
            repos_to_try = [model_id]
            mirror = meta.get("onnx_mirror")
            if isinstance(mirror, str) and mirror and mirror not in repos_to_try:
                repos_to_try.append(mirror)
        else:
            model_id, max_tokens = resolve_onnx_model_spec(raw_spec, None)
            repos_to_try = [model_id]
            mirror = _MIRROR_BY_REPO.get(model_id.lower())
            if mirror and mirror not in repos_to_try:
                repos_to_try.append(mirror)

    out_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else Path(os.environ.get("KVHAWK_ONNX_CACHE", str(Path.home() / ".cache" / "kvhawk_onnx_int8"))).resolve()
    )
    out_cache.mkdir(parents=True, exist_ok=True)

    local_dir = Path(model_id)
    is_lean_cb = is_lean_colbert_reranker_spec(raw_spec) or is_lean_colbert_model_path(local_dir)
    is_code_cb = (not is_lean_cb) and (is_colbert_reranker_spec(raw_spec) or is_colbert_model_path(local_dir))
    if is_lean_cb:
        raw_cands = [*_LEAN_COLBERT_ONNX_CANDIDATES, *_select_onnx_candidates(model_id=model_id)]
    elif is_code_cb:
        raw_cands = [
            "onnx/model_fp16.onnx",
            "model_fp16.onnx",
            "onnx/model.onnx",
            "model.onnx",
            *_select_onnx_candidates(model_id=model_id),
        ]
    else:
        raw_cands = _select_onnx_candidates(model_id=model_id)
    seen_cands: set[str] = set()
    onnx_cands = [c for c in raw_cands if not (c in seen_cands or seen_cands.add(c))]

    onnx_path: Path | None = None
    tok_path: Path | None = None
    cfg_path: Path | None = None
    platt_path: Path | None = None
    colbert_cfg_path: Path | None = None
    selected_name = ""

    if local_dir.is_dir():
        source = "local"
        for tok_cand in ("tokenizer.json", "onnx/tokenizer.json"):
            if (local_dir / tok_cand).is_file():
                tok_path = (local_dir / tok_cand).resolve()
                break
        for cfg_cand in ("config.json", "onnx/config.json"):
            if (local_dir / cfg_cand).is_file():
                cfg_path = (local_dir / cfg_cand).resolve()
                break
        for pl_cand in ("platt_calibration.json", "onnx/platt_calibration.json"):
            if (local_dir / pl_cand).is_file():
                platt_path = (local_dir / pl_cand).resolve()
                break
        for cb_cand in ("colbert_config.json", "onnx/colbert_config.json"):
            if (local_dir / cb_cand).is_file():
                colbert_cfg_path = (local_dir / cb_cand).resolve()
                break
        for cand in onnx_cands:
            cand_p = local_dir / cand
            if cand_p.is_file():
                onnx_path = cand_p.resolve()
                selected_name = cand
                break
        if onnx_path is None:
            for pattern in ("*.onnx", "onnx/*.onnx"):
                matches = sorted(local_dir.glob(pattern))
                if matches:
                    onnx_path = matches[0].resolve()
                    selected_name = str(matches[0].relative_to(local_dir))
                    break
    else:
        source = "huggingface_hub"
        from huggingface_hub import hf_hub_download

        for repo_cand in repos_to_try:
            cand_tok: Path | None = None
            for tok_cand in ("tokenizer.json", "onnx/tokenizer.json"):
                try:
                    p = Path(hf_hub_download(repo_id=repo_cand, filename=tok_cand, cache_dir=str(out_cache))).resolve()
                    if p.is_file():
                        cand_tok = p
                        break
                except Exception:
                    continue
            if cand_tok is None:
                continue

            cand_onnx: Path | None = None
            cand_sel = ""
            for cand in onnx_cands:
                try:
                    p = Path(hf_hub_download(repo_id=repo_cand, filename=cand, cache_dir=str(out_cache))).resolve()
                    if p.is_file():
                        cand_onnx = p
                        cand_sel = cand
                        break
                except Exception:
                    continue
            if cand_onnx is None:
                continue

            tok_path = cand_tok
            onnx_path = cand_onnx
            selected_name = cand_sel
            model_id = repo_cand
            for cfg_cand in ("config.json", "onnx/config.json"):
                try:
                    p = Path(hf_hub_download(repo_id=repo_cand, filename=cfg_cand, cache_dir=str(out_cache))).resolve()
                    if p.is_file():
                        cfg_path = p
                        break
                except Exception:
                    continue
            for pl_cand in ("platt_calibration.json", "onnx/platt_calibration.json"):
                try:
                    p = Path(hf_hub_download(repo_id=repo_cand, filename=pl_cand, cache_dir=str(out_cache))).resolve()
                    if p.is_file():
                        platt_path = p
                        break
                except Exception:
                    continue
            for cb_cand in ("colbert_config.json", "onnx/colbert_config.json"):
                try:
                    p = Path(hf_hub_download(repo_id=repo_cand, filename=cb_cand, cache_dir=str(out_cache))).resolve()
                    if p.is_file():
                        colbert_cfg_path = p
                        break
                except Exception:
                    continue
            break

    if tok_path is None or not tok_path.is_file():
        raise FileNotFoundError(f"Could not resolve tokenizer.json for ONNX model {model_id!r}.")
    if onnx_path is None or not onnx_path.is_file():
        raise FileNotFoundError(f"Could not resolve ONNX model weights for {model_id!r}.")

    onnx_sha = _sha256_file(onnx_path)
    tok_sha = _sha256_file(tok_path)
    cfg_sha = _sha256_file(cfg_path) if (cfg_path is not None and cfg_path.is_file()) else None

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", preset_name or model_id).strip("_") or "onnx_model"
    receipt_path = out_cache / f"{safe_name}.pin.json"
    receipt: dict[str, Any] = {
        "schema": "kvhawk.onnx_pin/v1",
        "preset": preset_name,
        "model_id": model_id,
        "max_tokens": int(max_tokens),
        "source": source,
        "selected_onnx": selected_name,
        "onnx_path": str(onnx_path),
        "onnx_sha256": onnx_sha,
        "onnx_bytes": int(onnx_path.stat().st_size),
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": tok_sha,
        "tokenizer_bytes": int(tok_path.stat().st_size),
        "config_path": str(cfg_path) if (cfg_path is not None and cfg_path.is_file()) else None,
        "config_sha256": cfg_sha,
        "platt_calibration_path": str(platt_path) if (platt_path is not None and platt_path.is_file()) else None,
        "colbert_config_path": str(colbert_cfg_path) if (colbert_cfg_path is not None and colbert_cfg_path.is_file()) else None,
        "pinned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "receipt_path": str(receipt_path),
    }
    _atomic_write_bytes(receipt_path, (json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    return receipt


def _merge_mcp_config_file(cfg_path: Path, entry: dict[str, Any], write: bool) -> dict[str, Any]:
    existed = cfg_path.is_file()
    if existed:
        raw_txt = cfg_path.read_text(encoding="utf-8").strip()
        if raw_txt:
            parsed = json.loads(raw_txt)
            if not isinstance(parsed, dict):
                raise ValueError(f"Existing MCP config {cfg_path} must be a JSON object.")
            merged = dict(parsed)
        else:
            merged = {}
    else:
        merged = {}

    existing_servers = merged.get("mcpServers")
    if existing_servers is None:
        servers_dict: dict[str, Any] = {}
    elif isinstance(existing_servers, dict):
        servers_dict = dict(existing_servers)
    else:
        raise ValueError(f"Existing 'mcpServers' in {cfg_path} must be a JSON object.")

    preserved = [k for k in servers_dict.keys() if k != "kvhawk"]
    servers_dict["kvhawk"] = dict(entry)
    merged["mcpServers"] = servers_dict

    if write:
        _atomic_write_bytes(cfg_path, (json.dumps(merged, indent=2) + "\n").encode("utf-8"))

    return {
        "path": str(cfg_path),
        "written": bool(write),
        "existed": existed,
        "preserved_servers": preserved,
        "config": merged,
    }


def _merge_opencode_config_file(cfg_path: Path, entry: dict[str, Any], write: bool) -> dict[str, Any]:
    existed = cfg_path.is_file()
    if existed:
        raw_txt = cfg_path.read_text(encoding="utf-8").strip()
        if raw_txt:
            parsed = json.loads(raw_txt)
            if not isinstance(parsed, dict):
                raise ValueError(f"Existing OpenCode config {cfg_path} must be a JSON object.")
            merged = dict(parsed)
        else:
            merged = {}
    else:
        merged = {}

    merged.setdefault("$schema", "https://opencode.ai/config.json")
    existing_mcp = merged.get("mcp")
    if existing_mcp is None:
        mcp_dict: dict[str, Any] = {}
    elif isinstance(existing_mcp, dict):
        mcp_dict = dict(existing_mcp)
    else:
        raise ValueError(f"Existing 'mcp' in {cfg_path} must be a JSON object.")

    preserved = [k for k in mcp_dict.keys() if k != "kvhawk"]
    oc_entry: dict[str, Any] = {
        "type": "local",
        "command": [str(entry["command"]), *[str(a) for a in entry.get("args", ())]],
        "enabled": True,
    }
    if entry.get("env"):
        oc_entry["environment"] = dict(entry["env"])
    mcp_dict["kvhawk"] = oc_entry
    merged["mcp"] = mcp_dict

    if write:
        _atomic_write_bytes(cfg_path, (json.dumps(merged, indent=2) + "\n").encode("utf-8"))

    return {
        "path": str(cfg_path),
        "format": "json",
        "written": bool(write),
        "existed": existed,
        "preserved_servers": preserved,
        "config": merged,
    }


def _strip_toml_table_prefix(raw_toml: str, table_prefix: str) -> str:
    """Remove `[table_prefix]` and `[table_prefix.*]` sections while keeping all other TOML intact."""
    out_lines: list[str] = []
    skipping = False
    for line in raw_toml.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            hdr = stripped.split("#", 1)[0].strip()
            if hdr.startswith("[") and hdr.endswith("]"):
                sec_name = hdr[1:-1].strip()
                if sec_name == table_prefix or sec_name.startswith(f"{table_prefix}."):
                    skipping = True
                    continue
                skipping = False
        if not skipping:
            out_lines.append(line)
    return "\n".join(out_lines).rstrip()


def _merge_codex_toml_file(cfg_path: Path, entry: dict[str, Any], write: bool) -> dict[str, Any]:
    existed = cfg_path.is_file()
    raw_existing = ""
    parsed: dict[str, Any] = {}
    if existed:
        raw_existing = cfg_path.read_text(encoding="utf-8")
        if raw_existing.strip():
            loaded = tomllib.loads(raw_existing)
            if not isinstance(loaded, dict):
                raise ValueError(f"Existing Codex config {cfg_path} must parse to a TOML table.")
            parsed = dict(loaded)

    existing_servers = parsed.get("mcp_servers")
    if existing_servers is None:
        servers_dict: dict[str, Any] = {}
    elif isinstance(existing_servers, dict):
        servers_dict = dict(existing_servers)
    else:
        raise ValueError(f"Existing 'mcp_servers' in {cfg_path} must be a TOML table.")

    preserved = [k for k in servers_dict.keys() if k != "kvhawk"]
    codex_entry: dict[str, Any] = {
        "command": str(entry["command"]),
        "args": [str(a) for a in entry.get("args", ())],
    }
    if entry.get("env"):
        codex_entry["env"] = {str(k): str(v) for k, v in entry["env"].items()}
    servers_dict["kvhawk"] = codex_entry
    merged_dict = dict(parsed)
    merged_dict["mcp_servers"] = servers_dict

    args_toml = ", ".join(json.dumps(a) for a in codex_entry["args"])
    snippet_lines = [
        "[mcp_servers.kvhawk]",
        f"command = {json.dumps(codex_entry['command'])}",
        f"args = [{args_toml}]",
    ]
    if "env" in codex_entry:
        snippet_lines.append("")
        snippet_lines.append("[mcp_servers.kvhawk.env]")
        for ek, ev in codex_entry["env"].items():
            snippet_lines.append(f"{ek} = {json.dumps(ev)}")
    snippet = "\n".join(snippet_lines)

    base_txt = _strip_toml_table_prefix(raw_existing, "mcp_servers.kvhawk") if raw_existing.strip() else ""
    full_toml = (f"{base_txt}\n\n{snippet}\n" if base_txt else f"{snippet}\n")

    if write:
        _atomic_write_bytes(cfg_path, full_toml.encode("utf-8"))

    return {
        "path": str(cfg_path),
        "format": "toml",
        "written": bool(write),
        "existed": existed,
        "preserved_servers": preserved,
        "toml": full_toml,
        "config": merged_dict,
    }


def init_mcp_config(
    target: str | Path,
    clients: Iterable[str] = ("claude", "cursor", "antigravity"),
    project_dir: str | Path = ".",
    mode: str = "hybrid_cpu",
    write: bool = False,
    resolve_python: bool = False,
    remote_url: str | None = None,
    token: str | None = None,
    *,
    profile: str = "agent",
    install_skills: bool = False,
    skills_scope: str = "project",
    install_git_hooks: bool = False,
    remove_git_hooks: bool = False,
    dense_model: str | None = None,
    dense_dim: int | None = None,
) -> dict[str, Any]:
    """Build slim `kvhawk run ... --profile <agent|daily|full>` (or remote proxy) MCP configs and merge atomically.

    With ``install_skills=True`` also installs the packaged KVHawk agent skill/rules via
    ``kvhawk.agent_kits.install_agent_kits`` (honouring ``write``) and returns the summary under ``"skills"``.
    """
    profile = str(profile or "agent").strip().lower()
    if profile not in MCP_PROFILES:
        raise ValueError(f"Unsupported MCP profile {profile!r}; expected one of {list(MCP_PROFILES)}.")
    client_list = (clients,) if isinstance(clients, str) else tuple(clients)
    if not client_list:
        raise ValueError("clients cannot be empty.")

    src_root = Path(__file__).resolve().parents[1]
    in_src_checkout = (src_root / "kvhawk").is_dir() and not (src_root.name == "site-packages")

    if remote_url:
        r_args = ["-m", "kvhawk.mcp_server", "--remote-url", str(remote_url), "--profile", profile]
        if token:
            r_args.extend(["--token", str(token)])
        entry: dict[str, Any] = {
            "command": sys.executable,
            "args": r_args,
        }
        if in_src_checkout:
            entry["env"] = {"PYTHONPATH": str(src_root)}
    elif resolve_python:
        proj_p = Path(project_dir)
        proj_resolved = str(proj_p.resolve()) if proj_p.exists() else str(project_dir)
        bin_name = "kvhawk.exe" if os.name == "nt" else "kvhawk"
        cand = Path(sys.executable).resolve().parent / bin_name
        if cand.is_file() and os.access(cand, os.X_OK):
            entry = {
                "command": str(cand),
                "args": ["run", proj_resolved, "--mode", str(mode), "--profile", profile],
            }
        else:
            entry = {
                "command": sys.executable,
                "args": ["-m", "kvhawk.cli", "run", proj_resolved, "--mode", str(mode), "--profile", profile],
            }
            if in_src_checkout:
                entry["env"] = {"PYTHONPATH": str(src_root)}
    else:
        entry = {
            "command": "kvhawk",
            "args": ["run", str(project_dir), "--mode", str(mode), "--profile", profile],
        }
    if dense_model is not None and str(dense_model).strip() and not remote_url:
        entry["args"] = [*entry["args"], "--dense-model", str(dense_model).strip()]
    if dense_dim is not None and not remote_url:
        entry["args"] = [*entry["args"], "--dense-dim", str(int(dense_dim))]

    target_p = Path(target).resolve()
    is_single_file = target_p.suffix.lower() in (".json", ".toml") or (target_p.exists() and target_p.is_file())

    configs: dict[str, dict[str, Any]] = {}
    if is_single_file:
        key = client_list[0] if len(client_list) == 1 else "+".join(client_list)
        cname_0 = str(client_list[0]).strip().lower()
        if target_p.suffix.lower() == ".toml" or cname_0 == "codex":
            configs[key] = _merge_codex_toml_file(target_p, entry, write=bool(write))
        elif cname_0 == "opencode" or target_p.name == "opencode.json":
            configs[key] = _merge_opencode_config_file(target_p, entry, write=bool(write))
        else:
            configs[key] = _merge_mcp_config_file(target_p, entry, write=bool(write))
    else:
        for raw_client in client_list:
            cname = str(raw_client).strip().lower()
            rel = MCP_CLIENT_RELATIVE_PATHS.get(cname)
            if rel is None:
                raise ValueError(
                    f"Unsupported MCP client {raw_client!r}; expected one of {sorted(MCP_CLIENT_RELATIVE_PATHS)}."
                )
            cfg_p = (target_p / rel).resolve()
            if cname == "codex":
                configs[cname] = _merge_codex_toml_file(cfg_p, entry, write=bool(write))
            elif cname == "opencode":
                configs[cname] = _merge_opencode_config_file(cfg_p, entry, write=bool(write))
            else:
                configs[cname] = _merge_mcp_config_file(cfg_p, entry, write=bool(write))

    result: dict[str, Any] = {
        "entry": entry,
        "project_dir": str(project_dir),
        "mode": str(mode),
        "write": bool(write),
        "configs": configs,
    }
    if profile != "agent":
        result["profile"] = profile
    if dense_model is not None and str(dense_model).strip():
        result["dense_model"] = str(dense_model).strip()
    if dense_dim is not None:
        result["dense_dim"] = int(dense_dim)
    if install_skills:
        from .agent_kits import install_agent_kits

        skill_clients = [c for c in (str(x).strip().lower() for x in client_list) if c in MCP_CLIENT_RELATIVE_PATHS]
        result["skills"] = install_agent_kits(
            project_dir,
            clients=skill_clients or None,
            scope=skills_scope,
            write=bool(write),
        )
    if remove_git_hooks or install_git_hooks:
        from .git_hooks import install_git_hooks as _manage_git_hooks

        hook_root = Path(project_dir) if str(project_dir) != "." or is_single_file else target_p
        result["git_hooks"] = _manage_git_hooks(
            hook_root,
            remove=bool(remove_git_hooks),
        )
    return result


# ---------------------------------------------------------------------------
# `kvhawk doctor --fix` One-Command Self-Heal (v2.7.5)
# ---------------------------------------------------------------------------

def _resolve_kvhawk_home_dir(kvhawk_home: str | Path | None = None) -> Path:
    if kvhawk_home is not None:
        return Path(kvhawk_home).expanduser().resolve()
    env_home = os.environ.get("KVHAWK_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".kvhawk").resolve()


def _resolve_onnx_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_cache = os.environ.get("KVHAWK_ONNX_CACHE", "").strip()
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    return (Path.home() / ".cache" / "kvhawk_onnx_int8").resolve()


def _is_tcp_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            if s.connect_ex((host, int(port))) == 0:
                return True
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, int(port)))
        return False
    except OSError:
        return True


def _find_free_tcp_port(start_port: int, host: str = "127.0.0.1") -> int:
    for cand in range(int(start_port) + 1, min(65535, int(start_port) + 100)):
        if not _is_tcp_port_in_use(cand, host=host):
            return cand
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _is_uds_socket_alive(sock_path: Path) -> bool:
    if not hasattr(socket, "AF_UNIX"):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(sock_path))
        return True
    except OSError:
        return False


def _path_exists_as_socket_or_file(p: Path) -> bool:
    try:
        st = os.lstat(p)
        return stat.S_ISSOCK(st.st_mode) or p.exists()
    except OSError:
        return False


def _extract_mcp_kvhawk_entry(
    cfg_path: Path,
    client_hint: str,
) -> tuple[str, dict[str, Any] | None]:
    """Return (kind, kvhawk_entry_dict) where kind is 'json' | 'opencode' | 'codex'."""
    raw = cfg_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return ("codex" if cfg_path.suffix.lower() == ".toml" else "json"), None
    if cfg_path.suffix.lower() == ".toml" or client_hint == "codex":
        parsed = tomllib.loads(raw)
        servers = parsed.get("mcp_servers")
        if isinstance(servers, dict) and isinstance(servers.get("kvhawk"), dict):
            return "codex", dict(servers["kvhawk"])
        return "codex", None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return "json", None
    if cfg_path.name == "opencode.json" or client_hint == "opencode":
        mcp = parsed.get("mcp")
        if isinstance(mcp, dict) and isinstance(mcp.get("kvhawk"), dict):
            return "opencode", dict(mcp["kvhawk"])
        return "opencode", None
    servers = parsed.get("mcpServers")
    if isinstance(servers, dict) and isinstance(servers.get("kvhawk"), dict):
        return "json", dict(servers["kvhawk"])
    return "json", None


def _detect_stale_mcp_issues(kind: str, entry: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if kind == "opencode":
        cmd_list = entry.get("command")
        if isinstance(cmd_list, list) and cmd_list:
            cmd = str(cmd_list[0])
            args = [str(a) for a in cmd_list[1:]]
        else:
            cmd = str(cmd_list or "")
            args = []
        env = entry.get("environment") if isinstance(entry.get("environment"), dict) else {}
    else:
        cmd = str(entry.get("command") or "")
        raw_args = entry.get("args")
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        env = entry.get("env") if isinstance(entry.get("env"), dict) else {}

    cmd_s = cmd.strip()
    if cmd_s and ("/" in cmd_s or "\\" in cmd_s or Path(cmd_s).is_absolute()):
        if not Path(cmd_s).exists():
            issues.append(f"missing_executable:{cmd_s}")

    if "run" in args:
        idx = args.index("run")
        if idx + 1 < len(args):
            proj_arg = args[idx + 1].strip()
            if (
                proj_arg
                and proj_arg != "."
                and not proj_arg.startswith("-")
                and ("/" in proj_arg or "\\" in proj_arg or Path(proj_arg).is_absolute())
                and not Path(proj_arg).exists()
            ):
                issues.append(f"missing_project_dir:{proj_arg}")

    py_path = str(env.get("PYTHONPATH") or "").strip()
    if py_path:
        for seg in py_path.split(os.pathsep):
            seg_s = seg.strip()
            if seg_s and not Path(seg_s).exists():
                issues.append(f"missing_pythonpath:{seg_s}")

    return issues


def _build_repaired_mcp_entry(
    kind: str,
    old_entry: dict[str, Any],
    fallback_project_dir: Path,
) -> dict[str, Any]:
    if kind == "opencode":
        raw_cmd = old_entry.get("command")
        old_args = [str(a) for a in raw_cmd[1:]] if isinstance(raw_cmd, list) and len(raw_cmd) > 1 else []
    else:
        raw_args = old_entry.get("args")
        old_args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []

    mode = "hybrid_cpu"
    profile = "agent"
    proj_dir = str(fallback_project_dir)
    if "--mode" in old_args:
        mi = old_args.index("--mode")
        if mi + 1 < len(old_args):
            mode = old_args[mi + 1]
    if "--profile" in old_args:
        pi = old_args.index("--profile")
        if pi + 1 < len(old_args):
            profile = old_args[pi + 1]
    if "run" in old_args:
        ri = old_args.index("run")
        if ri + 1 < len(old_args):
            cand_proj = old_args[ri + 1]
            if cand_proj == "." or Path(cand_proj).exists():
                proj_dir = cand_proj

    src_root = Path(__file__).resolve().parents[1]
    in_src_checkout = (src_root / "kvhawk").is_dir() and not (src_root.name == "site-packages")
    bin_name = "kvhawk.exe" if os.name == "nt" else "kvhawk"
    cand_bin = Path(sys.executable).resolve().parent / bin_name
    if cand_bin.is_file() and os.access(cand_bin, os.X_OK):
        entry: dict[str, Any] = {
            "command": str(cand_bin),
            "args": ["run", proj_dir, "--mode", mode, "--profile", profile],
        }
    else:
        entry = {
            "command": sys.executable,
            "args": ["-m", "kvhawk.cli", "run", proj_dir, "--mode", mode, "--profile", profile],
        }
        if in_src_checkout:
            entry["env"] = {"PYTHONPATH": str(src_root)}
    return entry


def _backup_file_bytes(cfg_path: Path) -> Path:
    bak_path = cfg_path.with_name(f"{cfg_path.name}.bak")
    if bak_path.exists():
        bak_path = cfg_path.with_name(f"{cfg_path.name}.{int(time.time())}.bak")
    _atomic_write_bytes(bak_path, cfg_path.read_bytes())
    return bak_path


def run_doctor_fix(
    store_dir: str | Path | None = None,
    socket_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    kvhawk_home: str | Path | None = None,
    mcp_roots: Iterable[str | Path] | None = None,
    port: int = 8420,
    fix: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Check and safely self-heal stale UDS sockets, cache dirs, port collisions, and stale MCP configs."""
    apply_fix = bool(fix) and not bool(dry_run)
    home_p = _resolve_kvhawk_home_dir(kvhawk_home)
    onnx_cache_p = _resolve_onnx_cache_dir(cache_dir)
    store_p = Path(store_dir).expanduser().resolve() if store_dir is not None else KVImageStore(None).root
    sock_p = Path(socket_path).expanduser().resolve() if socket_path is not None else (home_p / "kvhawkd.sock")

    checks: list[dict[str, Any]] = []
    repaired_count = 0

    # 1. Stale/dead kvhawkd Unix domain socket guard
    sock_exists = _path_exists_as_socket_or_file(sock_p)
    if sock_exists:
        if _is_uds_socket_alive(sock_p):
            checks.append({
                "name": "uds_socket",
                "before": "healthy",
                "after": "healthy",
                "action": "none",
                "detail": f"live daemon listening at {sock_p}",
                "path": str(sock_p),
            })
        else:
            if apply_fix:
                sock_p.unlink(missing_ok=True)
                repaired_count += 1
                after_s, act_s = "repaired", "removed_stale_socket"
            else:
                after_s, act_s = "stale", "would_remove_stale_socket"
            checks.append({
                "name": "uds_socket",
                "before": "stale",
                "after": after_s,
                "action": act_s,
                "detail": f"dead socket {sock_p}",
                "path": str(sock_p),
            })
    else:
        checks.append({
            "name": "uds_socket",
            "before": "clean",
            "after": "clean",
            "action": "none",
            "detail": f"no stale socket at {sock_p}",
            "path": str(sock_p),
        })

    # 2. Missing ONNX / KVHawk cache directories
    dir_targets: list[Path] = []
    for d in (home_p, onnx_cache_p, store_p):
        if d not in dir_targets:
            dir_targets.append(d)
    missing_dirs = [d for d in dir_targets if not d.is_dir()]
    if missing_dirs:
        if apply_fix:
            for d in missing_dirs:
                d.mkdir(parents=True, exist_ok=True)
            repaired_count += 1
            after_d, act_d = "repaired", "created_cache_dirs"
        else:
            after_d, act_d = "missing", "would_create_cache_dirs"
        checks.append({
            "name": "cache_dirs",
            "before": "missing",
            "after": after_d,
            "action": act_d,
            "detail": ", ".join(str(d) for d in missing_dirs),
            "missing_dirs": [str(d) for d in missing_dirs],
        })
    else:
        checks.append({
            "name": "cache_dirs",
            "before": "ok",
            "after": "ok",
            "action": "none",
            "detail": f"{len(dir_targets)} cache dirs ready",
            "missing_dirs": [],
        })

    # 3. Port :8420 collision detection + fallback port in config.json
    target_port = int(port)
    cfg_path = home_p / "config.json"
    if _is_tcp_port_in_use(target_port):
        fallback_port = _find_free_tcp_port(target_port)
        if apply_fix:
            existing_cfg: dict[str, Any] = {}
            if cfg_path.is_file():
                try:
                    loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing_cfg = dict(loaded)
                except Exception:
                    existing_cfg = {}
            existing_cfg["daemon_port"] = fallback_port
            _atomic_write_bytes(cfg_path, (json.dumps(existing_cfg, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            repaired_count += 1
            after_p, act_p = "repaired", "wrote_fallback_port"
        else:
            after_p, act_p = "collision", "would_write_fallback_port"
        checks.append({
            "name": f"port_{target_port}",
            "before": "collision",
            "after": after_p,
            "action": act_p,
            "detail": f"port {target_port} in use -> fallback {fallback_port} ({cfg_path})",
            "port": target_port,
            "fallback_port": fallback_port,
            "config_path": str(cfg_path),
        })
    else:
        checks.append({
            "name": f"port_{target_port}",
            "before": "free",
            "after": "free",
            "action": "none",
            "detail": f"port {target_port} available",
            "port": target_port,
            "fallback_port": None,
            "config_path": str(cfg_path),
        })

    # 4. Stale MCP client config entries (backup before editing)
    scan_roots: list[Path] = []
    raw_roots = list(mcp_roots) if mcp_roots is not None else [Path.cwd(), Path.home()]
    for r in raw_roots:
        rp = Path(r).expanduser().resolve()
        if rp not in scan_roots:
            scan_roots.append(rp)

    seen_cfg_paths: set[Path] = set()
    mcp_repairs: list[dict[str, Any]] = []
    for root_p in scan_roots:
        for client_name, rel_p in MCP_CLIENT_RELATIVE_PATHS.items():
            cfg_p = (root_p / rel_p).resolve()
            if cfg_p in seen_cfg_paths or not cfg_p.is_file():
                continue
            seen_cfg_paths.add(cfg_p)
            try:
                kind, entry = _extract_mcp_kvhawk_entry(cfg_p, client_name)
            except Exception:
                continue
            if entry is None:
                continue
            issues = _detect_stale_mcp_issues(kind, entry)
            if not issues:
                continue
            bak_path: Path | None = None
            if apply_fix:
                bak_path = _backup_file_bytes(cfg_p)
                fallback_proj = root_p if root_p != Path.home().resolve() else Path.cwd().resolve()
                repaired_entry = _build_repaired_mcp_entry(kind, entry, fallback_proj)
                if kind == "codex":
                    _merge_codex_toml_file(cfg_p, repaired_entry, write=True)
                elif kind == "opencode":
                    _merge_opencode_config_file(cfg_p, repaired_entry, write=True)
                else:
                    _merge_mcp_config_file(cfg_p, repaired_entry, write=True)
                repaired_count += 1
            mcp_repairs.append({
                "client": client_name,
                "path": str(cfg_p),
                "kind": kind,
                "issues": issues,
                "repaired": bool(apply_fix),
                "backup_path": str(bak_path) if bak_path is not None else None,
            })

    if mcp_repairs:
        checks.append({
            "name": "mcp_configs",
            "before": f"stale({len(mcp_repairs)})",
            "after": "repaired" if apply_fix else "stale",
            "action": "repaired_with_backup" if apply_fix else "would_repair_with_backup",
            "detail": "; ".join(f"{r['path']} ({','.join(r['issues'])})" for r in mcp_repairs),
            "repairs": mcp_repairs,
        })
    else:
        checks.append({
            "name": "mcp_configs",
            "before": "ok",
            "after": "ok",
            "action": "none",
            "detail": f"checked {len(seen_cfg_paths)} config(s), 0 stale",
            "repairs": [],
        })

    if apply_fix or store_p.is_dir():
        doc = run_doctor(store_dir=store_p, socket_path=sock_p)
    else:
        doc = {
            "ok": True,
            "dry_run_skipped_store_init": True,
            "image_store": {"store_dir": str(store_p), "kvimage_count": 0},
        }
    unresolved = any(c["after"] in ("stale", "missing", "collision") for c in checks)
    return {
        "ok": bool(not unresolved),
        "fix": bool(fix),
        "dry_run": bool(dry_run),
        "repaired_count": repaired_count,
        "checks": checks,
        "mcp_repairs": mcp_repairs,
        "doctor": doc,
    }


def format_doctor_fix_table(res: dict[str, Any]) -> str:
    """Format a crisp before/after check table for `kvhawk doctor --fix` / `--dry-run`."""
    mode_lbl = "DRY-RUN" if res.get("dry_run") else ("FIX" if res.get("fix") else "CHECK")
    status_lbl = "OK" if res.get("ok") else "WARN"
    checks = res.get("checks") or []
    rows = [
        (
            str(c.get("name", "")),
            str(c.get("before", "")),
            str(c.get("after", "")),
            str(c.get("action", "")),
            str(c.get("detail", "")),
        )
        for c in checks
    ]
    headers = ("CHECK", "BEFORE", "AFTER", "ACTION", "DETAIL")
    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(val))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [
        f"kvhawk doctor [{mode_lbl}]: {status_lbl} (repaired={res.get('repaired_count', 0)})",
        fmt.format(*headers),
        "  ".join("-" * w for w in widths),
    ]
    for r in rows:
        lines.append(fmt.format(*r))
    return "\n".join(lines)
