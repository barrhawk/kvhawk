import json
import re
import subprocess
import sys

from kvhawk.scope_viz import collect_scope_graph, render_scope_html, run_scope


def _repo(tmp_path):
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("function nope(){}", encoding="utf-8")
    (tmp_path / "src" / "auth" / "core.py").write_text('def login():\n    return "</script><b>"\n', encoding="utf-8")
    (tmp_path / "src" / "auth" / "api.py").write_text("from src.auth.core import login\ndef handler():\n    return login()\n", encoding="utf-8")
    (tmp_path / "tests" / "test_api.py").write_text("from src.auth.api import handler\ndef test_h():\n    handler()\n", encoding="utf-8")
    return tmp_path


def test_collect(tmp_path):
    g = collect_scope_graph(_repo(tmp_path))
    ids = {n["id"] for n in g["nodes"]}
    assert "src/auth/core.py" in ids and not any("node_modules" in i for i in ids)
    assert {"src": "src/auth/api.py", "dst": "src/auth/core.py", "kind": "import"} in g["edges"]
    core = next(n for n in g["nodes"] if n["id"] == "src/auth/core.py")
    assert core["blast_radius"] == 2
    assert next(n for n in g["nodes"] if n["is_test"])["path"].startswith("tests")
    assert g["xray_sample"]["brief_files"]
    assert g["summary"]["total_files"] == 3


def test_render_safe(tmp_path):
    g = collect_scope_graph(_repo(tmp_path))
    g["nodes"][0]["symbols"].append("</script><img src=x>")
    h = render_scope_html(g)
    assert h.count("</script>") == 2
    assert not re.search(r"<script[^>]+src=", h)
    assert "http://" not in h and "https://" not in h
    blob = h.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(blob.replace("<\\/", "</"))["summary"]["total_files"] == 3
    assert "#090d16" in h and "Zero-PyTorch AST Brain Scan" in h


def test_run_and_empty(tmp_path):
    r = run_scope(_repo(tmp_path))
    assert r["ok"] and (tmp_path / ".kvhawk" / "kvhawk_scope.html").exists()
    e = tmp_path / "empty"
    e.mkdir()
    r2 = run_scope(e, out_path=e / "o.html")
    assert r2["ok"] and r2["summary"]["total_files"] == 0


def test_no_torch():
    code = "import sys, kvhawk.scope_viz as s; s.collect_scope_graph('.'); assert not {'torch','transformers','triton'} & set(sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
