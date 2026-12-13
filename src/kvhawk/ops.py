"""Production operational utilities: `run_doctor`, `pull_onnx_model`, and `init_mcp_config` (zero PyTorch)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Iterable

from .images import KVImageStore, _atomic_write_bytes, _sha256_file
from .onnx_embedder import (
    ONNX_MODEL_PRESETS,
    _physical_cpu_cores,
    _recommended_cpu_threads,
    _select_onnx_candidates,
    detect_intel_hardware,
    resolve_onnx_model_spec,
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
    preset_name = preset_key if preset_key in ONNX_MODEL_PRESETS else None
    model_id, max_tokens = resolve_onnx_model_spec(raw_spec, None)

    out_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else Path(os.environ.get("KVHAWK_ONNX_CACHE", str(Path.home() / ".cache" / "kvhawk_onnx_int8"))).resolve()
    )
    out_cache.mkdir(parents=True, exist_ok=True)

    local_dir = Path(model_id)
    onnx_path: Path | None = None
    tok_path: Path | None = None
    cfg_path: Path | None = None
    selected_name = ""

    if local_dir.is_dir():
        source = "local"
        if (local_dir / "tokenizer.json").is_file():
            tok_path = (local_dir / "tokenizer.json").resolve()
        if (local_dir / "config.json").is_file():
            cfg_path = (local_dir / "config.json").resolve()
        for cand in _select_onnx_candidates():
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

        tok_dl = hf_hub_download(repo_id=model_id, filename="tokenizer.json", cache_dir=str(out_cache))
        tok_path = Path(tok_dl).resolve()
        try:
            cfg_dl = hf_hub_download(repo_id=model_id, filename="config.json", cache_dir=str(out_cache))
            cfg_path = Path(cfg_dl).resolve()
        except Exception:
            cfg_path = None
        for cand in _select_onnx_candidates():
            try:
                onnx_dl = hf_hub_download(repo_id=model_id, filename=cand, cache_dir=str(out_cache))
                onnx_path = Path(onnx_dl).resolve()
                selected_name = cand
                break
            except Exception:
                continue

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
    if install_skills:
        from .agent_kits import install_agent_kits

        skill_clients = [c for c in (str(x).strip().lower() for x in client_list) if c in MCP_CLIENT_RELATIVE_PATHS]
        result["skills"] = install_agent_kits(
            project_dir,
            clients=skill_clients or None,
            scope=skills_scope,
            write=bool(write),
        )
    return result
