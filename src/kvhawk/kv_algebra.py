"""KVHawk v2.7.0 KV Algebra: cartridge inspector, composer, skeptic audit, Ollama wrapper.

Pure stdlib (ZERO torch / numpy required).
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

ALGEBRA_SCHEMA = "kvhawk.kvalgebra/v1.0"
ZONE1_SLOT_BUDGET = 256


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_npy_bytes(raw: bytes) -> bytes:
    """Return payload bytes of a 1-D uint8 .npy blob using stdlib only."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not an npy blob")
    major = raw[6]
    if major == 1:
        hl = int.from_bytes(raw[8:10], "little")
        off = 10 + hl
    else:
        hl = int.from_bytes(raw[8:12], "little")
        off = 12 + hl
    return raw[off:]


def _bool01(v: Any) -> int | None:
    if v is None:
        return None
    return 1 if v else 0


def inspect_cartridge(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    out: dict[str, Any] = {
        "kind": "unknown", "path": str(p), "size_bytes": None, "sha256": None,
        "header_meta": None, "bits": None, "layers": None,
        "taint_bit": None, "kv_impact_score": None,
    }
    if not p.is_file():
        out["error"] = "not_found"
        return out
    out["size_bytes"] = p.stat().st_size
    out["sha256"] = _sha256_file(p)
    name = p.name.lower()
    try:
        if name.endswith(".kvlight"):
            out["kind"] = "kvlight"
            with zipfile.ZipFile(p) as z:
                hdr = json.loads(_read_npy_bytes(z.read("header_json.npy")).decode("utf-8"))
            out["header_meta"] = hdr
            qm = str(hdr.get("quant_mode", ""))
            out["bits"] = 3 if "3b" in qm else None
            out["layers"] = list(hdr.get("global_band_indices", [])) or None
            out["taint_bit"] = _bool01(hdr.get("taint_bit", hdr.get("tainted", 0)))
        elif name.endswith(".kvalgebra.json"):
            out["kind"] = "kvalgebra"
            m = json.loads(p.read_text(encoding="utf-8"))
            out["header_meta"] = {k: m.get(k) for k in ("schema", "target_model", "digest", "total_slots")}
            out["layers"] = m.get("global_layers")
            out["taint_bit"] = _bool01(m.get("stack_taint"))
        elif name.endswith(".kvnot") or name.endswith(".json"):
            out["kind"] = "kvnot"
            m = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(m, dict):
                out["header_meta"] = {k: v for k, v in m.items() if isinstance(v, (str, int, float, bool))}
                out["taint_bit"] = _bool01(m.get("taint_bit"))
                out["kv_impact_score"] = m.get("kv_impact_score")
                out["bits"] = m.get("bits")
                out["layers"] = m.get("layers")
        elif name.endswith(".kvimage"):
            out["kind"] = "kvimage"
            mp = p
            if p.is_dir():
                mp = p / "manifest.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            out["header_meta"] = m if isinstance(m, dict) else None
            if isinstance(m, dict):
                out["bits"] = m.get("bits")
                out["layers"] = m.get("layers") or m.get("num_layers")
                out["taint_bit"] = _bool01(m.get("taint_bit"))
                out["kv_impact_score"] = m.get("kv_impact_score")
    except Exception as e:  # never crash
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _parse_spec(spec: str) -> tuple[int, str, float]:
    s = spec.strip()
    sign = 1
    if s[:1] in "+-":
        sign = -1 if s[0] == "-" else 1
        s = s[1:]
    weight = 1.0
    if ":" in s:
        head, _, tail = s.rpartition(":")
        try:
            weight = float(tail)
            s = head
        except ValueError:
            pass
    return sign, s, weight


def compose_primitives(
    specs: Sequence[str],
    out_path: str | Path,
    *,
    target_model: str = "google/gemma-4-E2B-it",
    global_layers: Sequence[int] = (4, 9, 14),
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_slots = 0
    for spec in specs:
        sign, path, weight = _parse_spec(spec)
        if not Path(path).is_file():
            raise FileNotFoundError(f"algebra input not found: {path}")
        info = inspect_cartridge(path)
        slots = None
        hm = info.get("header_meta") or {}
        if isinstance(hm, dict) and isinstance(hm.get("num_slots"), int):
            slots = hm["num_slots"]
        if slots and sign > 0:
            total_slots += int(slots)
        items.append({
            "sign": "+" if sign > 0 else "-", "weight": weight, "path": path,
            "kind": info["kind"], "sha256": info["sha256"],
            "taint_bit": int(info["taint_bit"] or 0), "num_slots": slots,
        })
    stack_taint = 0
    for it in items:
        stack_taint |= it["taint_bit"]
    if total_slots > ZONE1_SLOT_BUDGET:
        warnings.append(f"zone1 slot budget exceeded: {total_slots} > {ZONE1_SLOT_BUDGET}")
    body = {
        "schema": ALGEBRA_SCHEMA, "target_model": target_model,
        "global_layers": [int(i) for i in global_layers], "items": items,
        "stack_taint": stack_taint, "total_slots": total_slots,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = dict(body, digest=digest, warnings=warnings)
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest["out_path"] = str(op)
    return manifest


def run_skeptic_audit(
    repo_root: str | Path = ".", *, jsonl_paths: Sequence[str] | None = None
) -> dict[str, Any]:
    root = Path(repo_root)
    summary: dict[str, Any] = {"mode": "receipts", "script": None, "files": [], "ok": True,
                               "records": 0, "verified": 0, "failed": 0}
    script = root / "scripts" / "audit_platos_light_receipts.py"
    if script.is_file() and not jsonl_paths:
        summary["mode"] = "script"
        summary["script"] = str(script)
        try:
            r = subprocess.run([sys.executable, str(script)], cwd=str(root), capture_output=True,
                               text=True, encoding="utf-8", timeout=300)
            summary.update(returncode=r.returncode, ok=r.returncode == 0,
                           stdout_tail=r.stdout[-2000:], stderr_tail=r.stderr[-2000:])
        except Exception as e:
            summary.update(ok=False, error=f"{type(e).__name__}: {e}")
        return summary
    for jp in jsonl_paths or []:
        p = Path(jp)
        fs: dict[str, Any] = {"path": str(p), "records": 0, "verified": 0, "failed": 0}
        if not p.is_file():
            fs["error"] = "not_found"
            summary["failed"] += 1
            summary["files"].append(fs)
            continue
        text = p.read_text(encoding="utf-8")
        recs: list[Any] = []
        try:
            if p.suffix == ".jsonl":
                recs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            else:
                d = json.loads(text)
                recs = d if isinstance(d, list) else [d]
        except json.JSONDecodeError as e:
            fs["error"] = f"bad_json: {e}"
            fs["failed"] += 1
        for rec in recs:
            fs["records"] += 1
            if isinstance(rec, dict) and "sha256" in rec and "body" in rec:
                calc = hashlib.sha256(
                    json.dumps(rec["body"], sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if calc == rec["sha256"]:
                    fs["verified"] += 1
                else:
                    fs["failed"] += 1
        summary["records"] += fs["records"]
        summary["verified"] += fs["verified"]
        summary["failed"] += fs["failed"]
        summary["files"].append(fs)
    summary["ok"] = summary["failed"] == 0
    if not summary["files"]:
        summary["note"] = "no scripts/ audit script and no receipt files provided"
    return summary


def build_ollama_modelfile(
    base_model: str,
    *,
    name: str | None = None,
    out_path: str | Path | None = None,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    from kvhawk.agent_kits import render_local_system_prompt

    prompt = render_local_system_prompt().replace('"""', "'''")
    if proxy_url:
        prompt += f"\n\nKVHawk proxy: {proxy_url}\n"
    mf = f'FROM {base_model}\nPARAMETER num_ctx 8192\nSYSTEM """{prompt}"""\n'
    nm = name or "kvhawk-" + base_model.replace(":", "-").replace("/", "-")
    mp = Path(out_path) if out_path else Path("Modelfile")
    if out_path is not None:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(mf, encoding="utf-8")
    cmd = f"ollama create {nm} -f {mp}"
    print(cmd)
    return {"name": nm, "modelfile": mf, "out_path": str(mp) if out_path else None,
            "command": cmd, "executed": False}
