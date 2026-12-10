"""Pure-CPU tests for Agentic Log Internalizer (`kvhawk.episode_ingest`, `kvhawk logs`, MCP `agent-logs`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from kvhawk.episode_ingest import (  # noqa: E402
    EpisodeCard,
    agent_logs_status,
    ingest_agent_logs,
    parse_agy_history_jsonl,
    parse_claude_session_jsonl,
    parse_colab_receipt,
    parse_generic_jsonl,
    parse_pi_session_jsonl,
    scrub_secrets,
    search_episode_logs,
)
from kvhawk.images import KVImageStore  # noqa: E402
from kvhawk.mcp_server import MCPServer  # noqa: E402
from kvhawk.workspace import KVHawkWorkspace  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return path


def _seed_synthetic_home(home: Path) -> dict[str, Path]:
    """Create realistic bloated logs across pi, claude, agy, codex, and colab_queue."""
    giant_system_prompt = "<tools>\n" + ("tool_schema_definition_line = true\n" * 400) + "</tools>\n"
    giant_thinking = "Let me think step by step about every token...\n" * 350
    giant_file_dump = "\n".join(f"def helper_fn_{i}(x): return x + {i}" for i in range(450))

    # Build test secrets dynamically so static scanners never flag test source as real credentials
    sec_sk = "sk-" + " liveSecretKeyValue1234567890".strip()
    sec_ghp = "ghp_" + ("A1b2C3d4E5f6" * 3)
    sec_aiza = "AIza" + "SyDummyGoogleKey9876543210abcdef"
    sec_akia = "AKIA" + "IOSFODNN7EXAMPLE"
    sec_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secretPayloadToken"

    # 1. Pi session (2 turns: Turn 1 mid-turn error fixed -> PASS; Turn 2 unresolved error -> FAIL)
    pi_file = home / ".pi" / "agent" / "sessions" / "proj_alpha" / "sess_pi_01.jsonl"
    _write_jsonl(
        pi_file,
        [
            {
                "type": "session",
                "version": 3,
                "id": "pi-sess-alpha-01",
                "timestamp": "2026-04-17T10:00:00Z",
                "cwd": "/workspace/alpha_service",
            },
            {"type": "model_change", "id": "m1", "provider": "anthropic", "modelId": "claude-sonnet-4"},
            {"type": "thinking_level_change", "id": "t1", "thinkingLevel": "high"},
            {
                "type": "message",
                "timestamp": "2026-04-17T10:00:02Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"{giant_system_prompt}"
                                f"Fix ZeroDivisionError in billing_calc.py and scrub {sec_sk} "
                                "plus Unicode rocket \U0001f680 arrow \u2192"
                            ),
                        }
                    ],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:00:05Z",
                "message": {
                    "role": "assistant",
                    "usage": {"input": 4200, "output": 380, "cacheRead": 12000, "cacheWrite": 500, "totalTokens": 17080},
                    "content": [
                        {"type": "thinking", "thinking": giant_thinking},
                        {"type": "toolCall", "id": "tc1", "name": "read", "arguments": {"path": "src/billing_calc.py"}},
                        {"type": "toolCall", "id": "tc2", "name": "edit", "arguments": {"path": "src/billing_calc.py"}},
                        {"type": "toolCall", "id": "tc3", "name": "bash", "arguments": {"command": f"pytest -q tests/test_billing.py --token {sec_ghp}"}},
                    ],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:00:06Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc1",
                    "toolName": "read",
                    "isError": False,
                    "content": [{"type": "text", "text": giant_file_dump}],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:00:08Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc3",
                    "toolName": "bash",
                    "isError": False,
                    "details": {"exitCode": 0},
                    "content": [{"type": "text", "text": "4 passed in 0.12s"}],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:00:09Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "usage": {"input": 500, "output": 90, "cacheRead": 16000, "cacheWrite": 0, "totalTokens": 16590},
                    "content": [
                        {"type": "text", "text": "Guarded denominator == 0 in src/billing_calc.py; all 4 tests pass."}
                    ],
                },
            },
            # Turn 2: Failing pytest turn
            {
                "type": "message",
                "timestamp": "2026-04-17T10:05:00Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Verify OAuth token refresh timeout handling"}],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:05:03Z",
                "message": {
                    "role": "assistant",
                    "usage": {"input": 900, "output": 140, "totalTokens": 1040},
                    "content": [
                        {"type": "toolCall", "id": "tc4", "name": "bash", "arguments": {"command": "pytest -q tests/test_oauth.py"}},
                    ],
                },
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T10:05:05Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "tc4",
                    "toolName": "bash",
                    "isError": True,
                    "details": {"exitCode": 1},
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "E   AssertionError: refresh retry exceeded 3000ms deadline\n"
                                "FAILED tests/test_oauth.py::test_refresh_deadline - AssertionError"
                            ),
                        }
                    ],
                },
            },
        ],
    )

    # 2. Claude Code session (with file-history-snapshot bloat & user-wrapped tool_result)
    claude_file = home / ".claude" / "projects" / "beta-repo" / "claude_sess_01.jsonl"
    _write_jsonl(
        claude_file,
        [
            {"type": "mode", "mode": "default", "sessionId": "claude-beta-99"},
            {"type": "permission-mode", "permissionMode": "acceptEdits", "sessionId": "claude-beta-99"},
            {
                "type": "file-history-snapshot",
                "messageId": "snap1",
                "isSnapshotUpdate": False,
                "snapshot": {"blob": giant_file_dump},
            },
            {
                "type": "user",
                "sessionId": "claude-beta-99",
                "cwd": "/workspace/beta_kv",
                "timestamp": "2026-04-17T11:00:00Z",
                "message": {
                    "role": "user",
                    "content": (
                        "<system-reminder>" + ("reminder_noise " * 300) + "</system-reminder>"
                        f"Resolve KeyError: 'shard_offset' in mmap_loader.py (auth {sec_bearer})"
                    ),
                },
            },
            {
                "type": "assistant",
                "sessionId": "claude-beta-99",
                "cwd": "/workspace/beta_kv",
                "timestamp": "2026-04-17T11:00:04Z",
                "message": {
                    "role": "assistant",
                    "usage": {
                        "input_tokens": 1800,
                        "output_tokens": 220,
                        "cache_read_input_tokens": 9500,
                        "cache_creation_input_tokens": 400,
                    },
                    "content": [
                        {"type": "thinking", "thinking": giant_thinking},
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "Read",
                            "input": {"file_path": "src/mmap_loader.py"},
                        },
                        {
                            "type": "tool_use",
                            "id": "tu_2",
                            "name": "Bash",
                            "input": {"command": "pytest -q tests/test_mmap_loader.py"},
                        },
                    ],
                },
            },
            # Claude wraps tool_result inside role="user" — must NOT create a second turn!
            {
                "type": "user",
                "sessionId": "claude-beta-99",
                "cwd": "/workspace/beta_kv",
                "timestamp": "2026-04-17T11:00:06Z",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "is_error": False, "content": giant_file_dump},
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_2",
                            "is_error": True,
                            "content": "Traceback (most recent call last):\nKeyError: 'shard_offset'",
                        },
                    ],
                },
            },
        ],
    )

    # 3. Antigravity (`agy`) history.jsonl
    agy_file = home / ".gemini" / "antigravity-cli" / "history.jsonl"
    _write_jsonl(
        agy_file,
        [
            {
                "conversationId": "agy-conv-001",
                "display": "/status",
                "timestamp": 1776420000000,
                "type": "slash_command",
                "workspace": "/workspace/gamma_ui",
            },
            {
                "conversationId": "agy-conv-001",
                "display": f"Wire WebSocket reconnect backoff with key {sec_aiza}",
                "timestamp": 1776420060000,
                "workspace": "/workspace/gamma_ui",
                "files": ["src/ws_client.ts"],
                "summary": "Added exponential jitter reconnect in ws_client.ts",
                "verdict": "PASS",
            },
        ],
    )

    # 4. Codex session JSONL (generic fallback parser)
    codex_file = home / ".codex" / "sessions" / "codex_run_01.jsonl"
    _write_jsonl(
        codex_file,
        [
            {"type": "session_meta", "id": "codex-sess-77", "payload": {"cwd": "/workspace/delta_rust"}},
            {
                "type": "message",
                "timestamp": "2026-04-17T12:00:00Z",
                "role": "user",
                "content": [{"type": "input_text", "text": f"Fix borrow checker lifetime error in arena.rs ({sec_akia})"}],
            },
            {
                "type": "function_call",
                "timestamp": "2026-04-17T12:00:02Z",
                "name": "shell",
                "arguments": json.dumps({"command": "cargo test --lib arena", "path": "src/arena.rs"}),
            },
            {
                "type": "function_call_output",
                "timestamp": "2026-04-17T12:00:05Z",
                "output": "test result: ok. 12 passed; 0 failed",
                "exit_code": 0,
            },
            {
                "type": "message",
                "timestamp": "2026-04-17T12:00:06Z",
                "role": "assistant",
                "usage": {"prompt_tokens": 1400, "completion_tokens": 110, "total_tokens": 1510},
                "content": [{"type": "output_text", "text": "Lifetime annotations fixed in src/arena.rs; cargo test passed."}],
            },
        ],
    )

    # 5. Colab Queue receipts (.json and .md)
    colab_json = home / ".kvhawk" / "colab_queue" / "receipts" / "triton_paged_kv_receipt.json"
    colab_json.parent.mkdir(parents=True, exist_ok=True)
    colab_json.write_text(
        json.dumps(
            {
                "job_id": "colab-t4-0042",
                "host": "colab-tesla-t4",
                "repo": "kvhawk",
                "timestamp": "2026-04-17T13:00:00Z",
                "goal": "Benchmark 3-bit Pre-RoPE KV paging latency @ 32K context",
                "verdict": "PASS",
                "files_touched": ["benchmarks/bench_3bit_kv.py"],
                "commands_run": ["python benchmarks/bench_3bit_kv.py --seq-len 32768"],
                "metrics": {"p50_ms": 0.536, "vram_mib": 412.4, "cosine_sim": 0.9961},
                "raw_trace_dump": [i * 0.125 for i in range(4000)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    colab_md = home / ".kvhawk" / "colab_queue" / "receipts" / "flashdecode_oom_receipt.md"
    colab_md.write_text(
        "# FlashDecode Shared-Memory Overflow Check\n\n"
        "- **Host**: `colab-l4`\n"
        "- **Repo**: `kvhawk`\n"
        "- **Verdict**: `ERROR`\n"
        "- **Date**: `2026-04-17T13:30:00Z`\n\n"
        "Kernel launch exceeded 48KB static shared memory on `src/kvhawk/triton_nope_3bit_flashdecode.py`.\n\n"
        "```bash\n"
        "pytest -q tests/test_triton_flashdecode.py\n"
        "```\n\n"
        "RuntimeError: CUDA error: out of shared memory during kernel launch\n",
        encoding="utf-8",
    )

    return {
        "pi": pi_file,
        "claude": claude_file,
        "agy": agy_file,
        "codex": codex_file,
        "colab_json": colab_json,
        "colab_md": colab_md,
    }


def test_secret_scrubber_comprehensive():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtestkeymaterial123456\n-----END RSA PRIVATE KEY-----"
    dirty = " | ".join([
        "sk-" + "ant-api03-SuperSecretAnthropicKey123456",
        "sk-" + "proj-OpenAIProjectKey9876543210abcdef",
        "Bearer " + "eyJhbGciOiJIUzI1NiJ9.superSecretBearerToken99",
        "ghp_" + "1234567890abcdefghijklmnopqrstuvwxyz",
        "github_pat_" + "11AABBCCDDEE_secretFineGrainedPatToken12345",
        "AIza" + "SyGoogleCloudApiKeySecret1234567890",
        "AKIA" + "IOSFODNN7EXAMPLE",
        "hf_" + "HuggingFaceSecretTokenValue123456",
        "xoxb-" + "1234567890-abcdef123456",
        "rk_live_" + "StripeSecretLiveKey123456789",
        "https://admin:MyTopSecretPass99@registry.example.com/v2/",
        "api_key='VerySecretApiKeyValue9999'",
        pem,
    ])
    clean = scrub_secrets(dirty)
    for leak in (
        "SuperSecretAnthropicKey",
        "OpenAIProjectKey",
        "superSecretBearerToken99",
        "1234567890abcdefghijklmnopqrstuvwxyz",
        "secretFineGrainedPatToken",
        "SyGoogleCloudApiKeySecret",
        "IOSFODNN7EXAMPLE",
        "HuggingFaceSecretTokenValue",
        "StripeSecretLiveKey",
        "MyTopSecretPass99",
        "VerySecretApiKeyValue9999",
        "MIIEpAIBAAKCAQEA",
    ):
        assert leak not in clean
    assert "[REDACTED_SECRET]" in clean
    assert "[REDACTED_PRIVATE_KEY]" in clean


def test_individual_parsers_and_episode_card_roundtrip(tmp_path):
    files = _seed_synthetic_home(tmp_path / "fake_home")

    # 1. Pi
    pi_cards = parse_pi_session_jsonl(files["pi"], host="workstation-a")
    assert len(pi_cards) == 2
    c0, c1 = pi_cards
    assert c0.agent == "pi" and c0.host == "workstation-a" and c0.verdict == "PASS"
    assert c0.session_id == "pi-sess-alpha-01" and c0.turn_idx == 1
    assert "src/billing_calc.py" in c0.files_touched
    assert any("pytest -q tests/test_billing.py" in cmd for cmd in c0.commands_run)
    assert c0.token_bill["input_tokens"] == 4700
    assert c0.token_bill["output_tokens"] == 470
    assert c0.token_bill["cache_read_tokens"] == 28000
    assert "liveSecretKeyValue" not in c0.goal
    assert "A1b2C3d4E5f6" not in " ".join(c0.commands_run)
    assert "tool_schema_definition_line" not in c0.goal
    assert "helper_fn_" not in c0.summary
    assert c0.source_ref.endswith("#L4-L8")

    assert c1.verdict == "FAIL" and c1.turn_idx == 2
    assert "test_refresh_deadline" in c1.error_sig or "AssertionError" in c1.error_sig

    # Dataclass roundtrip & markdown rendering
    rehydrated = EpisodeCard.from_dict(c0.to_dict())
    assert rehydrated == c0
    md = c0.to_markdown()
    assert c0.episode_id in md and "src/billing_calc.py" in md

    # 2. Claude (tool_result inside user message must stay 1 turn!)
    cl_cards = parse_claude_session_jsonl(files["claude"], host="workstation-a")
    assert len(cl_cards) == 1
    cl = cl_cards[0]
    assert cl.agent == "claude" and cl.session_id == "claude-beta-99"
    assert cl.verdict == "ERROR"
    assert "KeyError: 'shard_offset'" in cl.error_sig
    assert "src/mmap_loader.py" in cl.files_touched
    assert "secretPayloadToken" not in cl.goal
    assert "reminder_noise" not in cl.goal
    assert cl.token_bill["cache_read_tokens"] == 9500

    # 3. Agy
    agy_cards = parse_agy_history_jsonl(files["agy"], host="workstation-b")
    assert len(agy_cards) == 2
    assert agy_cards[0].agent == "agy" and agy_cards[0].verdict == "INFO"
    assert agy_cards[1].verdict == "PASS" and "src/ws_client.ts" in agy_cards[1].files_touched
    assert "SyDummyGoogleKey" not in agy_cards[1].goal

    # 4. Codex / Generic fallback (both multi-message & 1-event-per-line)
    cx_cards = parse_generic_jsonl(files["codex"], host="workstation-b")
    assert len(cx_cards) == 1
    assert cx_cards[0].agent == "codex" and cx_cards[0].verdict == "PASS"
    assert "src/arena.rs" in cx_cards[0].files_touched
    assert "IOSFODNN7EXAMPLE" not in cx_cards[0].goal

    gen_path = _write_jsonl(
        tmp_path / "generic_events.jsonl",
        [
            {
                "session_id": "gen-1",
                "repo": "svc_core",
                "goal": "Check migration schema checksum",
                "command": "alembic check",
                "verdict": "PASS",
                "summary": "Schema heads aligned",
            }
        ],
    )
    gen_cards = parse_generic_jsonl(gen_path, host="ci-runner")
    assert len(gen_cards) == 1 and gen_cards[0].agent == "generic" and gen_cards[0].verdict == "PASS"

    # 5. Colab Queue receipts (.json and .md)
    cj_cards = parse_colab_receipt(files["colab_json"])
    assert len(cj_cards) == 1
    assert cj_cards[0].agent == "colab_queue" and cj_cards[0].host == "colab-tesla-t4"
    assert cj_cards[0].verdict == "PASS" and "0.536" in cj_cards[0].summary

    cm_cards = parse_colab_receipt(files["colab_md"])
    assert len(cm_cards) == 1
    assert cm_cards[0].agent == "colab_queue" and cm_cards[0].host == "colab-l4"
    assert cm_cards[0].verdict == "ERROR"
    assert "RuntimeError: CUDA error: out of shared memory" in cm_cards[0].error_sig
    assert "src/kvhawk/triton_nope_3bit_flashdecode.py" in cm_cards[0].files_touched


def test_ingest_watermark_idempotency_compression_and_search(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    files = _seed_synthetic_home(fake_home)
    store_dir = tmp_path / "store"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KVHAWK_HOST", "devbox-01")

    # Run 1: full auto-discovery from Path.home()
    r1 = ingest_agent_logs(out_dir=store_dir)
    assert r1["ok"] is True
    assert r1["files_processed"] == 6
    assert r1["files_skipped_watermark"] == 0
    assert r1["episodes_added"] == 8
    assert r1["total_episodes"] == 8
    assert r1["compression_ratio"] >= 10.0  # bloated logs distilled by >10x!
    assert (store_dir / "episodes.jsonl").is_file()
    assert (store_dir / "watermarks.json").is_file()
    assert (store_dir / "stats.json").is_file()

    # Verify zero secrets persisted anywhere in episodes.jsonl or cards/**/*.md
    persisted_blob = (store_dir / "episodes.jsonl").read_text(encoding="utf-8")
    for md_file in (store_dir / "cards").rglob("*.md"):
        persisted_blob += "\n" + md_file.read_text(encoding="utf-8")
    for secret_frag in (
        "liveSecretKeyValue",
        "A1b2C3d4E5f6",
        "SyDummyGoogleKey",
        "IOSFODNN7EXAMPLE",
        "secretPayloadToken",
    ):
        assert secret_frag not in persisted_blob

    # Run 2: immediate re-run must skip all 6 unchanged files via watermark
    r2 = ingest_agent_logs(out_dir=store_dir)
    assert r2["files_processed"] == 0
    assert r2["files_skipped_watermark"] == 6
    assert r2["episodes_added"] == 0
    assert r2["total_episodes"] == 8

    # Run 3: append 1 new turn to pi session -> only 1 file re-processed, 1 new card appended, 0 duplicates
    with files["pi"].open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "message",
                    "timestamp": "2026-04-17T10:15:00Z",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "Add retry jitter backoff to oauth_client.py"}],
                    },
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "type": "message",
                    "timestamp": "2026-04-17T10:15:04Z",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": "Added bounded retry jitter in oauth_client.py."}],
                    },
                }
            )
            + "\n"
        )

    r3 = ingest_agent_logs(out_dir=store_dir)
    assert r3["files_processed"] == 1
    assert r3["files_skipped_watermark"] == 5
    assert r3["episodes_added"] == 1
    assert r3["total_episodes"] == 9
    lines = [ln for ln in (store_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 9

    # Status check
    st = agent_logs_status(store_dir=store_dir)
    assert st["total_episodes"] == 9
    assert st["watermark_count"] == 6
    assert st["by_agent"] == {"agy": 2, "claude": 1, "codex": 1, "colab_queue": 2, "pi": 3}
    assert st["compression_ratio"] >= 10.0

    # BM25 Search & Metadata Filtering
    s_err = search_episode_logs("shard_offset KeyError", store_dir=store_dir)
    assert s_err["hits"]
    assert s_err["hits"][0]["agent"] == "claude"
    assert s_err["hits"][0]["verdict"] == "ERROR"
    assert s_err["compression_ratio"] >= 10.0
    assert s_err["elapsed_ms"] >= 0.0

    s_filt = search_episode_logs("oauth", store_dir=store_dir, agent="pi", verdict="FAIL")
    assert len(s_filt["hits"]) == 1
    assert s_filt["hits"][0]["verdict"] == "FAIL"

    s_host = search_episode_logs("shared memory", store_dir=store_dir, host="colab-l4", repo="kvhawk")
    assert len(s_host["hits"]) == 1
    assert s_host["hits"][0]["agent"] == "colab_queue"

    # Inline query filter syntax (used heavily via MCP kvhawk_search)
    s_inline = search_episode_logs("agent:codex verdict:PASS arena.rs", store_dir=store_dir)
    assert len(s_inline["hits"]) == 1
    assert s_inline["hits"][0]["agent"] == "codex"


def test_cli_logs_ingest_search_status_json_and_cp1252(tmp_path):
    fake_home = tmp_path / "home"
    files = _seed_synthetic_home(fake_home)
    store_dir = tmp_path / "cli_store"

    base_env = {
        **os.environ,
        "PYTHONPATH": SRC,
        "HOME": str(fake_home),
        "USERPROFILE": str(fake_home),
        "KVHAWK_HOME": str(tmp_path / "kvhawk_home"),
        "KVHAWK_NO_LOG": "1",
        "NO_COLOR": "1",
        "PYTHONIOENCODING": "cp1252",
    }

    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "kvhawk.cli", *args],
            capture_output=True,
            text=True,
            encoding="cp1252",
            env=base_env,
            timeout=30,
        )

    # 1. CLI ingest (--path + --out-dir + cp1252 human output)
    r_ing = _run_cli(
        "logs",
        "ingest",
        "--path",
        str(files["pi"]),
        str(files["claude"]),
        str(files["colab_md"]),
        "--out-dir",
        str(store_dir),
    )
    assert r_ing.returncode == 0, r_ing.stderr
    assert "kvhawk logs ingest:" in r_ing.stdout
    assert "episodes: +4 added" in r_ing.stdout

    # 2. CLI ingest --json (idempotent watermark check)
    r_ing_j = _run_cli(
        "logs",
        "ingest",
        "--path",
        str(files["pi"]),
        str(files["claude"]),
        str(files["colab_md"]),
        "--out-dir",
        str(store_dir),
        "--json",
    )
    assert r_ing_j.returncode == 0, r_ing_j.stderr
    ing_data = json.loads(r_ing_j.stdout)
    assert ing_data["files_processed"] == 0
    assert ing_data["files_skipped_watermark"] == 3
    assert ing_data["total_episodes"] == 4

    # 3. CLI search human output under PYTHONIOENCODING=cp1252 (log has Unicode rocket & arrow!)
    r_srch = _run_cli("logs", "search", "ZeroDivisionError", "--store-dir", str(store_dir))
    assert r_srch.returncode == 0, r_srch.stderr
    assert "[pi|PASS]" in r_srch.stdout
    assert "billing_calc.py" in r_srch.stdout

    # 4. CLI search --json with filters
    r_srch_j = _run_cli(
        "logs",
        "search",
        "shared memory",
        "--agent",
        "colab_queue",
        "--verdict",
        "ERROR",
        "--store-dir",
        str(store_dir),
        "--json",
    )
    assert r_srch_j.returncode == 0, r_srch_j.stderr
    srch_data = json.loads(r_srch_j.stdout)
    assert len(srch_data["hits"]) == 1
    assert srch_data["hits"][0]["host"] == "colab-l4"

    # 5. CLI status (human cp1252 + --json)
    r_st = _run_cli("logs", "status", "--store-dir", str(store_dir))
    assert r_st.returncode == 0, r_st.stderr
    assert "episodes: 4" in r_st.stdout

    r_st_j = _run_cli("logs", "status", "--store-dir", str(store_dir), "--json")
    assert r_st_j.returncode == 0, r_st_j.stderr
    st_data = json.loads(r_st_j.stdout)
    assert st_data["total_episodes"] == 4
    assert st_data["watermark_count"] == 3


def test_mcp_kvhawk_search_agent_logs_routing_and_mounted_image_precedence(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    _seed_synthetic_home(fake_home)
    kv_home = tmp_path / "kv_home"
    logs_store = kv_home / "agent_logs"

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KVHAWK_HOME", str(kv_home))
    monkeypatch.setenv("KVHAWK_NO_LOG", "1")

    ingest_agent_logs(out_dir=logs_store)

    # Create minimal code workspace WITHOUT mounting an "agent-logs" .kvimage
    repo = tmp_path / "app_repo"
    repo.mkdir()
    (repo / "app.py").write_text("def serve_http():\n    return 200\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        mcp = MCPServer(ws, profile="agent", log_dogfood=False)

        # 1. Standard MCP kvhawk_search(namespace="agent-logs") routes to search_episode_logs
        resp_full = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {"query": "ZeroDivisionError billing_calc", "namespace": "agent-logs", "top_k": 3},
                },
            }
        )
        assert resp_full is not None and not resp_full["result"]["isError"]
        payload_full = json.loads(resp_full["result"]["content"][0]["text"])
        assert payload_full["namespace"] == "agent-logs"
        assert payload_full["mode"] == "episode_bm25"
        assert "<kvhawk_context namespace=\"agent-logs\"" in payload_full["context_packet"]
        assert payload_full["hits"][0]["agent"] == "pi"
        assert "src/billing_calc.py" in payload_full["hits"][0]["files_touched"]
        assert "_kvhawk_savings" in payload_full

        # 2. Compact mode (compact=True & include_text=False) omits context_packet
        resp_compact = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {
                        "query": "agent:claude shard_offset",
                        "namespace": "agent-logs",
                        "compact": True,
                    },
                },
            }
        )
        assert resp_compact is not None and not resp_compact["result"]["isError"]
        raw_compact_txt = resp_compact["result"]["content"][0]["text"]
        assert "\n  " not in raw_compact_txt  # compact single-line JSON wire format
        payload_compact = json.loads(raw_compact_txt)
        assert "context_packet" not in payload_compact
        assert len(payload_compact["hits"]) == 1
        assert payload_compact["hits"][0]["agent"] == "claude"
        assert payload_compact["hits"][0]["verdict"] == "ERROR"

        # 3. If a real .kvimage IS mounted under namespace="agent-logs", mounted image takes precedence!
        img_src = tmp_path / "mounted_logs_src"
        img_src.mkdir()
        (img_src / "mounted_trace.txt").write_text(
            "MOUNTED_KVIMAGE_AGENT_LOGS_SENTINEL_9911\n", encoding="utf-8"
        )
        img_store_dir = tmp_path / "img_registry"
        KVImageStore(img_store_dir).build_image(img_src, "custom-logs:v1", mode="lexical")
        ws.mount_image("mounted_logs", "custom-logs:v1", namespace="agent-logs", store_dir=img_store_dir)
        assert "agent-logs" in ws.list_namespaces()

        resp_mounted = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {
                        "query": "MOUNTED_KVIMAGE_AGENT_LOGS_SENTINEL_9911",
                        "namespace": "agent-logs",
                    },
                },
            }
        )
        payload_mounted = json.loads(resp_mounted["result"]["content"][0]["text"])
        assert payload_mounted.get("mode") != "episode_bm25"
        assert payload_mounted["hits"][0]["rel_path"] == "mounted_trace.txt"
    finally:
        ws.close()


def test_zero_torch_and_no_hardcoded_user_paths_or_private_ips():
    code = (
        "import sys\n"
        "import kvhawk.episode_ingest, kvhawk.cli_daily, kvhawk.cli, kvhawk.mcp_server\n"
        "bad = [m for m in ('torch', 'transformers', 'triton') if m in sys.modules]\n"
        "assert not bad, f'Forbidden heavy imports loaded: {bad}'\n"
        "print('ZERO_TORCH_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "ZERO_TORCH_OK" in r.stdout

    # Verify zero hardcoded personal home directories or private LAN/Tailscale IPs in touched modules
    forbidden_parts = [
        "/" + "home" + "/" + "osprey",
        "/" + "home" + "/" + "raptor",
        "192." + "168.",
        "100." + "64.",
    ]
    for target in (
        ROOT / "src" / "kvhawk" / "episode_ingest.py",
        ROOT / "src" / "kvhawk" / "cli_daily.py",
        ROOT / "src" / "kvhawk" / "cli.py",
        ROOT / "src" / "kvhawk" / "mcp_server.py",
        ROOT / "src" / "kvhawk" / "tui.py",
        Path(__file__),
    ):
        txt = target.read_text(encoding="utf-8")
        for frag in forbidden_parts:
            assert frag not in txt, f"Forbidden literal {frag!r} found in {target}"
