import subprocess
import sys

import pytest

from kvhawk.bench_cli import render_bench_card, run_repo_bench
from kvhawk.precommit_check import render_check_card, run_precommit_check, run_quota_relay

FAKE = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


def _git(p, *a):
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a", *a], cwd=p, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "auth.py").write_text("def login(u):\n    return u\n\nclass Auth:\n    pass\n", encoding="utf-8")
    (tmp_path / "test_auth.py").write_text("from auth import login\n\ndef test_login():\n    assert login(1) == 1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "i")
    return tmp_path


def test_bench_and_cards(repo, monkeypatch):
    r = run_repo_bench(repo, n_queries=3)
    assert r["n_files"] == 2 and r["n_test_files"] == 1 and r["n_queries"] >= 1
    assert "ESTIMATE" in r["est_note"]
    assert "KVHawk" in render_bench_card(r, color=True) and "\x1b[" in render_bench_card(r, color=True)
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b[" not in render_bench_card(r)
    md = render_bench_card(r, markdown=True)
    assert md.startswith("| Metric")


def test_bench_empty(tmp_path):
    r = run_repo_bench(tmp_path)
    assert r["n_queries"] == 0 and r["saved_pct"] == 0.0
    assert render_bench_card(r, color=False)


def test_check_clean_secret_and_tests(repo):
    assert run_precommit_check(repo)["ok"] is True
    (repo / "auth.py").write_text("def login(u):\n    return u + 1\n", encoding="utf-8")
    r = run_precommit_check(repo)
    assert "test_auth.py" in r["affected_tests"] and r["pytest_command"].startswith("pytest -q")
    (repo / "cfg.py").write_text(f'KEY = "{FAKE}"\n', encoding="utf-8")
    _git(repo, "add", "cfg.py")
    r = run_precommit_check(repo, staged=True)
    assert r["ok"] is False and r["secrets_found"][0]["file"] == "cfg.py"
    assert FAKE not in repr(r) and FAKE not in render_check_card(r)


def test_relay(repo):
    from kvhawk.facade import open_workspace

    ws = open_workspace(repo, mode="lexical")
    ws.remember("never edit vendor.py")
    ws.close()
    (repo / "auth.py").write_text(f"def login(u):\n    return '{FAKE}'\n", encoding="utf-8")
    r = run_quota_relay(repo, task="fix login", note="halfway")
    assert r["ok"] and r["packet_id"]
    p = r["resume_prompt"]
    assert "fix login" in p and "halfway" in p and "never edit vendor.py" in p and FAKE not in p


def test_zero_torch():
    code = "import sys, kvhawk.bench_cli, kvhawk.precommit_check; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
