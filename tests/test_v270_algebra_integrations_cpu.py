from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

from kvhawk.kv_algebra import (
    build_ollama_modelfile, compose_primitives, inspect_cartridge, run_skeptic_audit,
)

ROOT = Path(__file__).resolve().parents[1]


def _npy(b: bytes) -> bytes:
    hd = ("{'descr': '|u1', 'fortran_order': False, 'shape': (%d,), }" % len(b)).encode()
    hd += b" " * ((64 - (10 + len(hd) + 1) % 64) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(hd).to_bytes(2, "little") + hd + b


def _kvlight(p: Path) -> None:
    hdr = {"global_band_indices": [4, 9, 14], "num_slots": 8, "quant_mode": "pure3b_lloyd_max_unit_sphere"}
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("header_json.npy", _npy(json.dumps(hdr).encode()))


def test_inspect_formats(tmp_path):
    n = tmp_path / "a.kvnot"
    n.write_text(json.dumps({"taint_bit": 1, "kv_impact_score": 0.5}), encoding="utf-8")
    r = inspect_cartridge(n)
    assert r["kind"] == "kvnot" and r["taint_bit"] == 1 and r["kv_impact_score"] == 0.5
    k = tmp_path / "x.kvlight"
    _kvlight(k)
    r = inspect_cartridge(k)
    assert r["kind"] == "kvlight" and r["bits"] == 3 and r["layers"] == [4, 9, 14]
    assert r["sha256"] == hashlib.sha256(k.read_bytes()).hexdigest()
    m = tmp_path / "s.kvalgebra.json"
    m.write_text(json.dumps({"schema": "s", "stack_taint": 1}), encoding="utf-8")
    assert inspect_cartridge(m)["kind"] == "kvalgebra"


def test_compose_taint_and_determinism(tmp_path):
    a = tmp_path / "a.kvlight"
    _kvlight(a)
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"taint_bit": 1}), encoding="utf-8")
    m1 = compose_primitives([f"+{a}", f"-{b}:4.5"], tmp_path / "o1.kvalgebra.json")
    m2 = compose_primitives([f"+{a}", f"-{b}:4.5"], tmp_path / "o2.kvalgebra.json")
    assert m1["stack_taint"] == 1 and m1["items"][1]["weight"] == 4.5
    assert m1["digest"] == m2["digest"]
    assert (tmp_path / "o1.kvalgebra.json").read_bytes() == (tmp_path / "o2.kvalgebra.json").read_bytes()


def test_skeptic_audit(tmp_path):
    body = {"x": 1}
    d = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps({"sha256": d, "body": body}) + "\n", encoding="utf-8")
    r = run_skeptic_audit(tmp_path, jsonl_paths=[str(f)])
    assert r["ok"] and r["verified"] == 1


def test_ollama(tmp_path):
    r = build_ollama_modelfile("llama3", out_path=tmp_path / "Modelfile")
    assert r["modelfile"].startswith("FROM llama3") and 'SYSTEM """' in r["modelfile"]
    assert "kvhawk_brief" in r["modelfile"] and not r["executed"]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_integrations(tmp_path):
    (tmp_path / "m.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    mod = _load(ROOT / "integrations" / "open-webui-kvhawk.py", "owui_kvhawk")
    t = mod.Tools()
    t.valves.repo_path = str(tmp_path)
    t.valves.mode = "lexical"
    assert isinstance(t.kvhawk_brief("foo"), str)
    y = (ROOT / "integrations/hermes-plugin-kvhawk/plugin.yaml").read_text(encoding="utf-8")
    kv = dict(ln.split(": ", 1) for ln in y.splitlines() if ": " in ln)
    assert kv["name"] == "kvhawk" and kv["kind"] == "tool" and kv["version"] == "2.7.0"
    h = _load(ROOT / "integrations/hermes-plugin-kvhawk/__init__.py", "hermes_kvhawk")
    assert set(h.TOOLS) >= {"kvhawk_brief", "kvhawk_pickup"}


def test_zero_torch():
    assert "torch" not in sys.modules
