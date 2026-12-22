"""v2.6.0 Daily Driver + TUI + Agent Skills CPU suite (strict Zero-PyTorch, fast)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import kvhawk  # noqa: E402
from kvhawk import agent_kits, cli, tui  # noqa: E402

ANSI = "\x1b["


def _env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    env["NO_COLOR"] = "1"
    env.update(extra)
    return env


def _run_cli(*argv: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", *argv],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=_env(),
    )


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "auth.py").write_text(
        'def login(user, pw):\n    """Log in."""\n    return check(user, pw)\n\n\ndef check(user, pw):\n    return pw == "x"\n'
    )
    (tmp_path / "test_auth.py").write_text(
        "from auth import login\n\n\ndef test_login():\n    assert login('a', 'x')\n"
    )
    return tmp_path


def _main(capsys, *argv: str):
    try:
        cli.main(list(argv))
        rc = 0
    except SystemExit as e:
        rc = e.code or 0
    return rc, capsys.readouterr().out


# ---------------------------------------------------------------- 1. version + purity
def test_version_and_zero_torch_purity():
    assert kvhawk.__version__ == kvhawk.__version__
    code = (
        "import sys, kvhawk, kvhawk.cli, kvhawk.tui, kvhawk.agent_kits, kvhawk.facade\n"
        "bad=[m for m in ('torch','transformers','triton') if m in sys.modules]\n"
        "print(','.join(bad)); print(kvhawk.__version__)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.split("\n")
    assert lines[0] == "" and lines[1] == kvhawk.__version__
    assert 'version = "' + kvhawk.__version__ + '"' in (Path(SRC).parent / "pyproject.toml").read_text()


# ---------------------------------------------------------------- 2. help
@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_top_level_help_fancy_nonblocking(flag):
    r = _run_cli(flag, timeout=20)
    assert r.returncode == 0
    assert ("╭" in r.stdout or "+---" in r.stdout) and "KVHAWK" in r.stdout
    assert ANSI not in r.stdout


def test_help_no_color_inprocess(capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    rc, out = _main(capsys, "--help")
    assert rc == 0 and ("╭" in out or "+---" in out) and ANSI not in out


def test_subcommand_help_still_argparse(capsys):
    rc, out = _main(capsys, "search", "-h")
    assert rc == 0 and out.startswith("usage: kvhawk search")


# ---------------------------------------------------------------- 3. skipcutscene / bare
def test_skipcutscene_text_and_json_and_bare():
    r = _run_cli("--skipcutscene")
    assert r.returncode == 0 and "KVHAWK" in r.stdout and ANSI not in r.stdout
    r = _run_cli("--skipcutscene", "--json")
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert data["version"] == kvhawk.__version__
    r = _run_cli()  # bare, stdin=DEVNULL, non-TTY -> skipcutscene fallback
    assert r.returncode == 0 and "KVHAWK" in r.stdout


def test_setup_skipcutscene_json():
    r = _run_cli("setup", "--skipcutscene", "--json")
    assert r.returncode == 0
    assert json.loads(r.stdout)["version"] == kvhawk.__version__


# ---------------------------------------------------------------- 4. walkthrough
def _walk(keys, monkeypatch, tmp_path, *, isolate_home: bool = True):
    if isolate_home and "KVHAWK_HOME" not in os.environ:
        monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / ".kvhawk_home"))
    monkeypatch.setattr(tui, "_copy_to_clipboard", lambda text: None, raising=False)
    it = iter(keys)
    buf = io.StringIO()
    rc = tui.run_walkthrough(tmp_path, stream=buf, input_fn=lambda: next(it))
    return rc, buf.getvalue()


def test_walkthrough_quit(monkeypatch, tmp_path):
    rc, out = _walk(["q"], monkeypatch, tmp_path)
    assert rc == 0 and "Aborted" in out


@pytest.mark.parametrize("key,tier", [("1", "SMALL"), ("2", "BIG"), ("0", "OFFLINE")])
def test_walkthrough_tier_selection_then_accept(key, tier, monkeypatch, tmp_path):
    rc, out = _walk(["1", key, "enter", "n", "enter", "enter"], monkeypatch, tmp_path)
    assert rc == 0
    assert tier in out.upper()
    assert "KVHAWK setup" in out and "action: none" in out


def test_walkthrough_research_card_and_prompt(monkeypatch, tmp_path):
    rc, out = _walk(["1", "1", "enter", "r", "esc", "p", "enter", "enter"], monkeypatch, tmp_path)
    assert rc == 0 and "action: prompt" in out
    assert "kvhawk" in out.lower()


def test_walkthrough_step0_persona_and_back_navigation(monkeypatch, tmp_path):
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / ".kvhawk_home"))
    # Press 2 on Step 0 -> Step 1, left back to Step 0, down -> kv_research, enter -> Step 1, then complete
    rc, out = _walk(["2", "left", "down", "enter", "1", "enter", "n", "enter", "enter"], monkeypatch, tmp_path, isolate_home=False)
    assert rc == 0
    assert "[1] Coding Agents (0 GPU)" in out
    assert "[2] Local LLM Builder" in out
    assert "[3] KV-Native / Research" in out
    assert "33.1 MiB" in out and "22.8 MiB" in out and "0 MB" in out
    assert "KV-Native / Research" in out
    assert "kvhawk demo --gpu" in out


def test_persona_persistence_and_skipcutscene_default(monkeypatch, tmp_path):
    kv_home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(kv_home))

    # Fresh environment: default is coding_agents
    buf = io.StringIO()
    assert tui.run_skipcutscene(tmp_path, stream=buf) == 0
    assert "Coding Agents (0 GPU)" in buf.getvalue()
    jbuf = io.StringIO()
    assert tui.run_skipcutscene(tmp_path, json_out=True, stream=jbuf) == 0
    assert json.loads(jbuf.getvalue())["persona"] == "coding_agents"

    # Interactive Step 0 pick [2] Local LLM Builder persists to config.json
    rc, out = _walk(["2", "1", "enter", "n", "enter", "enter"], monkeypatch, tmp_path, isolate_home=False)
    assert rc == 0
    cfg = json.loads((kv_home / "config.json").read_text(encoding="utf-8"))
    assert cfg["persona"] == "local_llm"
    assert "kvhawk prompt --local" in out

    # Subsequent --skipcutscene remembers persisted persona
    buf2 = io.StringIO()
    assert tui.run_skipcutscene(tmp_path, stream=buf2) == 0
    text2 = buf2.getvalue()
    assert "Local LLM Builder" in text2
    assert "kvhawk prompt --local" in text2
    assert "kvhawk up ." in text2
    jbuf2 = io.StringIO()
    assert tui.run_skipcutscene(tmp_path, json_out=True, stream=jbuf2) == 0
    assert json.loads(jbuf2.getvalue())["persona"] == "local_llm"


@pytest.mark.parametrize(
    "persona,expected_cmd",
    [
        ("coding_agents", "kvhawk handoff --to codex"),
        ("local_llm", "kvhawk prompt --local"),
        ("kv_research", "audit_platos_light_receipts.py"),
    ],
)
def test_persona_tailored_three_command_cheatsheet(persona, expected_cmd, monkeypatch, tmp_path):
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / ".kvhawk_home"))
    assert len(tui.PERSONA_CHEATSHEETS[persona]) == 3
    buf = io.StringIO()
    assert tui.run_skipcutscene(tmp_path, persona=persona, stream=buf) == 0
    assert expected_cmd in buf.getvalue()
    assert "~33 MB" in tui.TIERS["small"][1]
    assert "~56 MB" in tui.TIERS["big"][1]
    assert "0 MB" in tui.TIERS["offline"][1]


def test_walkthrough_skip_and_eof(monkeypatch, tmp_path):
    rc, out = _walk(["s"], monkeypatch, tmp_path)
    assert rc == 0 and "--skipcutscene" in out
    rc, out = _walk([], monkeypatch, tmp_path)  # StopIteration -> quit
    assert rc == 0


# ---------------------------------------------------------------- 5. agent_kits
def test_detect_installed_clients_mocked_home(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_kits.shutil, "which", lambda b: None)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".hermes").mkdir()
    det = {d["id"]: d for d in agent_kits.detect_installed_clients(tmp_path)}
    assert det["claude"]["detected"] and det["hermes"]["detected"]
    assert not det["cursor"]["detected"]


def test_render_skill_and_rules():
    md = agent_kits.render_skill_md()
    assert md.startswith("---\n") and "\nname: kvhawk\n" in md and "\ndescription:" in md
    assert md.count("---\n") >= 2
    mdc = agent_kits.render_cursor_mdc()
    assert mdc.startswith("---") and "kvhawk" in mdc.lower()
    local = agent_kits.render_local_system_prompt()
    assert "kvhawk" in local and "kvhawk_brief" in local
    for size in ("small", "big", "offline"):
        assert "kvhawk" in agent_kits.render_agent_setup_prompt(size=size, project_dir=".").lower()
    with pytest.raises(ValueError):
        agent_kits.render_agent_setup_prompt(size="huge")


def test_upsert_fenced_block_idempotent(tmp_path):
    f = tmp_path / "AGENTS.md"
    f.write_text("# Mine\n\nkeep this\n")
    block = agent_kits.render_repo_rules_block("generic")
    agent_kits.upsert_fenced_block(f, block)
    first = f.read_text()
    r2 = agent_kits.upsert_fenced_block(f, block)
    assert f.read_text() == first and not r2["changed"]
    assert first.startswith("# Mine\n\nkeep this\n")
    assert agent_kits.KVHAWK_FENCE_START in first


def test_install_agent_kits_tmp_repo(tmp_path):
    dry = agent_kits.install_agent_kits(tmp_path, write=False, home_dir=tmp_path / "home")
    assert dry["dry_run"] and not (tmp_path / ".cursor").exists()
    res = agent_kits.install_agent_kits(tmp_path, write=True, home_dir=tmp_path / "home")
    assert res["written"]
    assert (tmp_path / ".cursor" / "rules" / "kvhawk.mdc").is_file()
    assert (tmp_path / ".agents" / "skills" / "kvhawk" / "SKILL.md").is_file()
    again = agent_kits.install_agent_kits(tmp_path, write=True, home_dir=tmp_path / "home")
    assert again["scope"] == "project"


# ---------------------------------------------------------------- 6. MCP
def test_mcp_instructions_prompts_and_daily_profile(repo):
    from kvhawk.mcp_server import MCPServer

    ws = kvhawk.open(repo, mode="lexical")
    try:
        srv = MCPServer(ws.engine, profile="daily")
        init = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]
        assert init["instructions"] and "prompts" in init["capabilities"]
        pl = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "prompts/list"})["result"]["prompts"]
        assert pl
        pg = srv.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "prompts/get", "params": {"name": pl[0]["name"], "arguments": {}}}
        )
        assert "result" in pg or "error" in pg
        tools = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})["result"]["tools"]
        names = {t["name"] for t in tools}
        assert {"kvhawk_brief", "kvhawk_handoff", "kvhawk_pickup", "kvhawk_remember", "kvhawk_recall",
                "kvhawk_select_tests", "kvhawk_impact", "kvhawk_status",
                "kvhawk_find_references", "kvhawk_edit_symbol"} <= names
        assert len(names) <= 15
    finally:
        ws.close()


# ---------------------------------------------------------------- 7. new CLI commands
def test_cli_daily_commands(repo, capsys):
    p = str(repo)
    rc, out = _main(capsys, "brief", "fix login", p, "--mode", "lexical")
    assert rc == 0 and "login" in out and "[kvhawk]" in out
    rc, out = _main(capsys, "brief", "fix login", p, "--mode", "lexical", "--json")
    assert json.loads(out)["ok"]

    rc, out = _main(capsys, "remember", "login uses check()", "--key", "k1", "--tags", "a,b",
                    "--path", p, "--mode", "lexical", "--json")
    assert rc == 0 and json.loads(out)["key"] == "k1"
    rc, out = _main(capsys, "recall", "login", "--path", p, "--mode", "lexical")
    assert rc == 0 and "login uses check()" in out

    rc, out = _main(capsys, "handoff", "wip on login", "--to", "bob", "--path", p, "--mode", "lexical", "--json")
    assert rc == 0 and json.loads(out)["to_agent"] == "bob"
    rc, out = _main(capsys, "handoff", "--from", "a", "--to", "carol", "--task", "t", "--note", "n",
                    "--path", p, "--mode", "lexical")
    assert rc == 0 and "carol" in out
    rc, out = _main(capsys, "pickup", "bob", "--path", p, "--mode", "lexical")
    assert rc == 0 and "1 packet" in out
    rc, out = _main(capsys, "pickup", "--agent", "carol", "--path", p, "--mode", "lexical", "--json")
    assert json.loads(out)["count"] == 1

    rc, out = _main(capsys, "test", p, "--mode", "lexical", "--json")
    assert rc == 0 and json.loads(out)["ok"]

    rc, out = _main(capsys, "stats", p, "--savings", "--mode", "lexical", "--json")
    assert rc == 0 and json.loads(out)["n_files"] == 2


def test_cli_test_select_with_base(repo, capsys):
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "-c", "user.email=a@b", "-c", "user.name=n", "add", "-A"], check=True)
    subprocess.run([*git, "-c", "user.email=a@b", "-c", "user.name=n", "commit", "-qm", "i"], check=True)
    (repo / "auth.py").write_text((repo / "auth.py").read_text() + "\n# edit\n")
    for flag in ("--base", "--base-ref"):
        rc, out = _main(capsys, "test", str(repo), flag, "HEAD", "--mode", "lexical", "--json")
        data = json.loads(out)
        assert rc == 0 and "auth.py" in data["changed_files"]
        assert any(t["test_file"] == "test_auth.py" for t in data["selected_tests"])
    rc, out = _main(capsys, "test", str(repo), "--base", "HEAD", "--run", "--mode", "lexical")
    assert rc == 0


def test_cli_prompt_and_install_skills(repo, capsys):
    rc, out = _main(capsys, "prompt", "--local")
    assert rc == 0 and "kvhawk_brief" in out
    rc, out = _main(capsys, "prompt", "--agent", "--size", "big", "--path", str(repo))
    assert rc == 0 and "kvhawk" in out.lower()
    rc, out = _main(capsys, "prompt")
    assert rc == 0 and out.strip()
    rc, out = _main(capsys, "install-skills", str(repo), "--dry-run", "--json", "--client", "cursor")
    data = json.loads(out)
    assert rc == 0 and data["dry_run"] and not (repo / ".cursor").exists()
    rc, out = _main(capsys, "install-skills", str(repo), "--dry-run")
    assert rc == 0 and "dry-run" in out


def test_init_backcompat_and_new_flags(tmp_path, capsys):
    rc, out = _main(capsys, "init", str(tmp_path), "--client", "cursor")
    d = json.loads(out)
    assert rc == 0 and d
    rc, out = _main(capsys, "init", str(tmp_path), "--client", "hermes", "--client", "codex", "--client", "windsurf",
                    "--profile", "daily")
    assert rc == 0 and json.loads(out)
    rc, out = _main(capsys, "init", str(tmp_path), "--client", "cursor", "--skills")
    assert rc == 0 and "skills" in json.loads(out)


# ---------------------------------------------------------------- 8. python facade
def test_python_facade_end_to_end(repo):
    assert kvhawk.open is kvhawk.open_workspace
    assert {"open_workspace", "open"} <= set(kvhawk.__all__)
    with kvhawk.open(repo, mode="lexical") as ws:
        assert ws.search("login")["hits"]
        b = ws.brief("fix login")
        assert b["ok"] and "login" in b["context_packet"]
        ws.remember("login uses check()", key="k1")
        assert ws.recall("login")["n_matches"] == 1
        ws.handoff("wip", from_agent="a", to_agent="b", task="t")
        pk = ws.pickup(agent_id="b")
        assert pk["count"] == 1
        st = ws.status()
        assert st["n_files"] == 2 and "session_savings" in st
        assert ws.graph("login") is not None
        assert ws.select_tests(changed_files=["auth.py"])["selected_tests"]
        assert ws.impact(changed_files=["auth.py"])["ok"]
        assert ws.install_skills(write=False, home_dir=repo / "h")["dry_run"]
    assert callable(open)  # built-in open() untouched in this namespace


def test_install_skills_dry_run_zero_files_and_exact_actions(tmp_path, capsys):
    proj = tmp_path / "proj"
    proj.mkdir()
    home = tmp_path / "home"
    home.mkdir()

    # 1. Clean repo dry-run via agent_kits & CLI: 0 files created on disk
    dry = agent_kits.install_agent_kits(proj, dry_run=True, home_dir=home)
    assert dry["dry_run"] is True
    assert [p for p in proj.rglob("*") if p.is_file()] == []
    by_path = {a["path"]: a["action"] for a in dry["actions"]}
    assert by_path[str(proj / ".agents" / "skills" / "kvhawk" / "SKILL.md")] == "create"
    assert by_path[str(proj / ".cursor" / "rules" / "kvhawk.mdc")] == "create"
    assert by_path[str(proj / "AGENTS.md")] == "create"

    rc, out = _main(capsys, "install-skills", str(proj), "--dry-run")
    assert rc == 0 and "dry-run" in out
    assert "[create]" in out and "SKILL.md" in out and "AGENTS.md" in out
    assert [p for p in proj.rglob("*") if p.is_file()] == []

    # 2. Pre-populated SKILL.md (identical) + custom AGENTS.md (needs fence append -> update)
    skill_p = proj / ".agents" / "skills" / "kvhawk" / "SKILL.md"
    skill_p.parent.mkdir(parents=True)
    skill_p.write_text(agent_kits.render_skill_md(), encoding="utf-8")
    agents_p = proj / "AGENTS.md"
    agents_p.write_text("# Existing Repo Rules\n", encoding="utf-8")

    with kvhawk.open(proj, mode="lexical") as ws:
        prev = ws.install_skills(dry_run=True, home_dir=home)
    prev_map = {a["path"]: a["action"] for a in prev["actions"]}
    assert prev_map[str(skill_p)] == "unchanged"
    assert prev_map[str(agents_p)] == "update"
    assert prev_map[str(proj / ".cursor" / "rules" / "kvhawk.mdc")] == "create"
    assert agents_p.read_text(encoding="utf-8") == "# Existing Repo Rules\n"
    assert not (proj / ".cursor").exists()


@pytest.mark.parametrize("flag", ["--help", "--skipcutscene"])
def test_cp1252_stdout_never_raises_unicode_encode_error(flag):
    env = _env()
    env["PYTHONIOENCODING"] = "cp1252"
    r = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", flag],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=120, env=env,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert b"UnicodeEncodeError" not in r.stderr
