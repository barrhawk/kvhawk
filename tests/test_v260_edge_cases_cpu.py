"""Nasty real-world edge cases for the v2.6.0 daily-driver surface (pure CPU)."""
from __future__ import annotations

import io
import os
import re
import sys

import pytest

import kvhawk
from kvhawk import tui

ANSI = re.compile(r"\x1b\[")


def _search_all(ws):
    ws.search("auth")
    ws.brief("fix auth")
    return ws


def test_empty_directory(tmp_path):
    ws = kvhawk.open(tmp_path, mode="lexical")
    ws.search("anything")
    ws.brief("anything")
    ws.status()
    buf = io.StringIO()
    tui.run_skipcutscene(tmp_path, stream=buf)
    ws.close()


def test_binary_and_invalid_utf8(tmp_path):
    (tmp_path / "blob.bin").write_bytes(b"\x80\xff\xfe\x00")
    (tmp_path / "bad.py").write_bytes(b"def auth():\n    x = '\xff\xfe\x80'\n    return 1\n")
    (tmp_path / "ok.py").write_text("def auth_ok():\n    return 1\n", encoding="utf-8")
    ws = _search_all(kvhawk.open(tmp_path, mode="lexical"))
    ws.close()
    assert isinstance(tui.run_live_smoke_diagnostic(tmp_path), dict)


def test_broken_and_cyclic_symlinks(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "m.py").write_text("def auth():\n    pass\n", encoding="utf-8")
    try:
        os.symlink(tmp_path / "nope", tmp_path / "dangling")
        os.symlink("..", a / "loop")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    assert isinstance(tui.run_live_smoke_diagnostic(tmp_path), dict)
    ws = kvhawk.open(tmp_path, mode="lexical")
    ws.search("auth")
    ws.close()


def test_huge_single_line_js(tmp_path):
    line = "var a=function(){return 1};" * 10000
    (tmp_path / "min.js").write_text(line[:250_000], encoding="utf-8")
    (tmp_path / "x.py").write_text("def auth():\n    pass\n", encoding="utf-8")
    ws = _search_all(kvhawk.open(tmp_path, mode="lexical"))
    ws.close()


def test_spaces_and_unicode_path(tmp_path):
    repo = tmp_path / "my repo"
    repo.mkdir()
    (repo / "café_auth.py").write_text("def café_auth():\n    return 'é'\n", encoding="utf-8")
    ws = kvhawk.open(repo, mode="lexical")
    ws.search("auth")
    ws.brief("fix auth")
    ws.remember("café auth uses tokens")
    ws.recall("auth")
    ws.install_skills()
    ws.close()


def test_narrow_no_color_dumb(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "60")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    (tmp_path / "a.py").write_text("def auth():\n    pass\n", encoding="utf-8")
    assert not ANSI.search(tui.render_fancy_help())
    for fn in (
        lambda s: tui.run_skipcutscene(tmp_path, stream=s),
        lambda s: tui.run_walkthrough(tmp_path, non_interactive=True, stream=s),
        lambda s: tui.run_walkthrough(tmp_path, stream=s, input_fn=lambda: ""),
    ):
        buf = io.StringIO()
        fn(buf)
        assert not ANSI.search(buf.getvalue())


def test_zero_pytorch_purity():
    for m in ("torch", "transformers", "triton"):
        assert m not in sys.modules
