import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "NO_COLOR": "1", "KVHAWK_NO_LOG": "1"}


def kv(*a, cwd=None):
    return subprocess.run([sys.executable, "-m", "kvhawk.cli", *a], capture_output=True, text=True,
                          encoding="utf-8", env=ENV, cwd=cwd)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "a.py").write_text("def login():\n    return 1\n", encoding="utf-8")
    (tmp_path / "test_a.py").write_text("from a import login\ndef test_l():\n    assert login()\n", encoding="utf-8")
    g = lambda *x: subprocess.run(["git", *x], cwd=tmp_path, capture_output=True)
    g("init"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
    g("add", "."); g("commit", "-m", "i")
    return tmp_path


def test_help_lists_commands():
    r = kv("--help")
    assert r.returncode == 0
    for c in ("scope", "bench", "check", "relay", "algebra", "audit", "ollama"):
        assert c in r.stdout


def test_scope(repo):
    out = repo / "s.html"
    r = kv("scope", str(repo), "-o", str(out), "--json")
    assert r.returncode == 0 and out.is_file()
    assert json.loads(r.stdout)["ok"]


def test_bench(repo):
    r = kv("bench", str(repo), "-n", "2", "--json")
    assert r.returncode == 0
    assert json.loads(r.stdout)["ok"]


def test_check_clean_and_blocked(repo):
    r = kv("check", str(repo), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["ok"]
    (repo / "k.py").write_text('K = "AKIAIOSFODNN7EXAMPLE"\nT = "ghp_' + "a" * 36 + '"\n', encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True)
    r = kv("check", str(repo), "--staged", "--json")
    assert r.returncode == 1 and not json.loads(r.stdout)["ok"]


def test_relay(repo):
    r = kv("relay", "finish login", "--path", str(repo), "--json")
    assert r.returncode == 0
    assert json.loads(r.stdout)["from_agent"] == "claude"


def test_algebra_inspect_compose(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    r = kv("algebra", "inspect", str(f), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["size_bytes"] == 3
    out = tmp_path / "o.json"
    r = kv("algebra", "compose", str(f), "-o", str(out), "--json")
    assert r.returncode == 0 and out.is_file()
    assert kv("algebra", "inspect", str(tmp_path / "nope")).returncode in (0, 1)


def test_audit(tmp_path):
    r = kv("audit", "--repo-root", str(tmp_path), "--json")
    assert "ok" in json.loads(r.stdout)


def test_ollama_wrap(tmp_path):
    out = tmp_path / "Modelfile"
    r = kv("ollama", "wrap", "llama3", "--name", "kv-llama3", "-o", str(out), "--json")
    assert r.returncode == 0
    assert "llama3" in out.read_text(encoding="utf-8")


def test_facade(repo):
    import kvhawk
    ws = kvhawk.open(str(repo), mode="lexical")
    try:
        assert ws.check()["ok"]
        assert ws.scope(out_path=repo / "z.html")["ok"]
        assert ws.bench(n_queries=1)["ok"]
        assert "resume_prompt" in ws.relay("t")
    finally:
        ws.close()


def test_leaderboard(tmp_path):
    out = tmp_path / "i.html"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_leaderboard.py"), "-o", str(out)],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0
    h = out.read_text(encoding="utf-8")
    assert "<table" in h and "http://" not in h.replace("https://", "") and "<script" not in h
    assert (ROOT / "docs" / "leaderboard" / "index.html").is_file()


def test_zero_torch():
    code = ("import sys, kvhawk.cli_daily, kvhawk.facade, kvhawk.scope_viz, kvhawk.bench_cli, "
            "kvhawk.precommit_check, kvhawk.kv_algebra\nassert 'torch' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
