"""CPU unit tests for KVHawk v1.2.0 `kvhawk up` local hybrid gateway (`ZERO_TORCH_OK`)."""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "auth.py").write_text(
        "def verify_token(token: str) -> bool:\n"
        "    return token.startswith('tok_v1_')\n",
        encoding="utf-8",
    )
    (repo / "router.py").write_text(
        "from auth import verify_token\n"
        "def route_request(path: str, token: str) -> str:\n"
        "    if not verify_token(token):\n"
        "        return '401'\n"
        "    return f'200:{path}'\n",
        encoding="utf-8",
    )
    (repo / "billing.py").write_text(
        "def compute_invoice(tokens: int, rate_per_1m: float = 3.0) -> float:\n"
        "    return (tokens / 1_000_000.0) * rate_per_1m\n",
        encoding="utf-8",
    )
    return repo


def _http_get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_zero_torch_import_invariant() -> None:
    """Importing `up_gateway` and `cli` MUST NEVER import torch, triton, or transformers."""
    import os
    import subprocess

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kvhawk.cli, kvhawk.up_gateway; "
                "leaked = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
                "assert not leaked, f'leaked GPU deps: {leaked}'; "
                "print('ZERO_TORCH_UP_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_UP_OK" in proc.stdout


def test_hardware_auto_detect_tiers() -> None:
    torch_before = "torch" in sys.modules
    from kvhawk.up_gateway import detect_hardware_and_select_tier

    cpu_prof = detect_hardware_and_select_tier(gpus_override=[], cpu_count_override=8, os_override="darwin")
    assert cpu_prof.cuda_available is False
    assert cpu_prof.selected_model_name == "Gemma-4-E2B"
    assert cpu_prof.selected_tier_key == "gemma-4-e2b"

    l4_prof = detect_hardware_and_select_tier(
        gpus_override=[{"name": "NVIDIA L4", "memory": "23034 MiB"}],
        cpu_count_override=12,
        os_override="linux",
    )
    assert l4_prof.cuda_available is True
    assert l4_prof.selected_model_name == "Qwen2.5-Coder-7B"
    assert l4_prof.selected_tier_key == "qwen2.5-coder-7b"

    a100_prof = detect_hardware_and_select_tier(
        gpus_override=[{"name": "NVIDIA A100-SXM4-40GB", "memory": "40960 MiB"}],
        cpu_count_override=12,
        os_override="linux",
    )
    assert a100_prof.cuda_available is True
    assert a100_prof.selected_model_name == "Gemma-4-26B-A4B W4A16"
    assert a100_prof.selected_tier_key == "gemma-4-26b-a4b-w4a16"
    if not torch_before:
        assert "torch" not in sys.modules


def test_print_client_configs_all_five_clients(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch_before = "torch" in sys.modules
    from kvhawk.cli import main as cli_main

    repo = _make_sample_repo(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["up", str(repo), "--print-client-configs", "--json"])
    assert excinfo.value.code == 0
    out = json.loads(capsys.readouterr().out)

    assert "hardware_profile" in out
    assert "claude_code" in out
    assert "cursor" in out
    assert "cline" in out
    assert "continue" in out
    assert "aider" in out
    assert out["endpoints"]["healthz"].endswith("/healthz")
    assert out["endpoints"]["metrics"].endswith("/metrics")
    assert out["endpoints"]["chat_completions"].endswith("/v1/chat/completions")
    if not torch_before:
        assert "torch" not in sys.modules


def test_up_gateway_http_endpoints_mcp_and_incremental_kvlayer(tmp_path: Path) -> None:
    torch_before = "torch" in sys.modules
    from kvhawk.up_gateway import KVHawkUpGateway

    repo = _make_sample_repo(tmp_path)
    store = tmp_path / "kvstore"
    gw = KVHawkUpGateway(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=str(store),
        mode="lexical",
        watch=False,
    )
    try:
        info = gw.start()
        assert info["n_files"] == 3
        port = gw.bound_port
        assert port > 0

        # 1. /healthz, /metrics, /v1/models
        st_hz, body_hz = _http_get(f"http://127.0.0.1:{port}/healthz")
        assert st_hz == 200
        assert json.loads(body_hz)["ok"] is True

        st_m, body_m = _http_get(f"http://127.0.0.1:{port}/metrics")
        assert st_m == 200
        assert "kvhawk_" in body_m

        st_mod, body_mod = _http_get(f"http://127.0.0.1:{port}/v1/models")
        assert st_mod == 200
        models_obj = json.loads(body_mod)
        assert models_obj["object"] == "list"
        assert len(models_obj["data"]) >= 1

        # 2. /v1/chat/completions
        st_chat, chat_obj = _http_post_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": "kvhawk-managed-hybrid",
                "messages": [{"role": "user", "content": "Where is verify_token defined?"}],
            },
        )
        assert st_chat == 200
        assert "choices" in chat_obj and len(chat_obj["choices"]) >= 1

        # 3. Incremental .kvlayer delta: modify ONLY auth.py; router.py & billing.py skipped!
        (repo / "auth.py").write_text(
            "def verify_token(token: str) -> bool:\n"
            "    return token.startswith('tok_v2_rotated_')\n",
            encoding="utf-8",
        )
        delta = gw.sync_delta()
        assert delta.modified_files == ["auth.py"]
        assert delta.deleted_files == []
        assert delta.reencoded_files == 1
        assert delta.unchanged_files_skipped == 2
        assert delta.layer_committed is True

        # 4. MCP server 4 tools (`kvhawk_query`, `kvhawk_patch`, `kvhawk_status`, `kvhawk_economics`)
        tools_resp = gw.mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert tool_names == ["kvhawk_query", "kvhawk_patch", "kvhawk_status", "kvhawk_economics"]

        q_res = gw.mcp.call_tool("kvhawk_query", {"query": "tok_v2_rotated_", "top_k": 3})
        assert len(q_res["hits"]) >= 1
        assert any("auth.py" in str(h) for h in q_res["hits"])

        p_res = gw.mcp.call_tool(
            "kvhawk_patch",
            {
                "rel_path": "billing.py",
                "content": "def compute_invoice(tokens: int, rate_per_1m: float = 2.5) -> float:\n    return (tokens / 1_000_000.0) * rate_per_1m\n",
                "write_disk": False,
            },
        )
        assert p_res["ok"] is True
        assert p_res["reencoded_files"] == 1

        st_res = gw.mcp.call_tool("kvhawk_status", {})
        assert st_res["ok"] is True
        assert "hardware_profile" in st_res

        ec_res = gw.mcp.call_tool("kvhawk_economics", {})
        assert "ledger" in ec_res and "burst_controller" in ec_res
    finally:
        gw.stop()

    if not torch_before:
        assert "torch" not in sys.modules


def test_docker_and_quickstart_files_exist() -> None:
    df = (REPO_ROOT / "docker" / "Dockerfile.cuda").read_text(encoding="utf-8")
    dc = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    qs = (REPO_ROOT / "docs" / "KVHAWK_UP_QUICKSTART.md").read_text(encoding="utf-8")

    assert "nvidia/cuda:" in df
    assert "/healthz" in df
    assert "kvhawk-gateway" in dc
    assert "docker/Dockerfile.cuda" in dc
    assert "kvhawk up" in qs
    assert "--print-client-configs" in qs
