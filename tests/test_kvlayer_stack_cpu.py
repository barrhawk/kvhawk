#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1`) for Docker-style stacked `.kvlayer` neural memory."""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import pytest

from kvhawk.layers import KVLAYER_SCHEMA
from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace


def _seed_linux_and_deltas(root: Path) -> tuple[Path, Path, Path]:
    linux_base = root / "linux_base"
    omarchy_delta = root / "omarchy_delta"
    osprey_delta = root / "osprey_delta"

    (linux_base / "kernel").mkdir(parents=True, exist_ok=True)
    (linux_base / "init").mkdir(parents=True, exist_ok=True)
    (linux_base / "drivers").mkdir(parents=True, exist_ok=True)

    (linux_base / "kernel" / "sched.c").write_text(
        "/* Upstream Linux CFS quantum */\n"
        "#define LINUX_SCHED_QUANTUM_BASE_0x1111 4000\n"
        "int pick_next_task_base(int rq_len) { return rq_len > 0 ? 1 : 0; }\n",
        encoding="utf-8",
    )
    (linux_base / "init" / "mkinitcpio.conf").write_text(
        "HOOKS=(base udev autodetect block filesystems)\n"
        "# LEGACY_MKINITCPIO_HOOKS_BASE\n",
        encoding="utf-8",
    )
    (linux_base / "drivers" / "nvme.c").write_text(
        "/* Core NVMe submission path */\n"
        "#define NVME_BASE_UNMODIFIED_SENTINEL_99 0xbeef\n",
        encoding="utf-8",
    )

    (omarchy_delta / "kernel").mkdir(parents=True, exist_ok=True)
    (omarchy_delta / "omarchy").mkdir(parents=True, exist_ok=True)
    (omarchy_delta / "kernel" / "sched.c").write_text(
        "/* Omarchy tuned scheduler slice */\n"
        "#define OMARCHY_CACHY_SCHED_0x2222 1000\n"
        "int pick_next_task_omarchy(int rq_len) { return rq_len; }\n",
        encoding="utf-8",
    )
    (omarchy_delta / "omarchy" / "hyprland.conf").write_text(
        "general { border_size = 2 }\n"
        "# OMARCHY_HYPR_WINDOW_RULE_ZX1\n",
        encoding="utf-8",
    )

    (osprey_delta / "omarchy").mkdir(parents=True, exist_ok=True)
    (osprey_delta / "osprey").mkdir(parents=True, exist_ok=True)
    (osprey_delta / "omarchy" / "hyprland.conf").write_text(
        "monitor = eDP-1, 1920x1080@60, 0x0, 1\n"
        "# OSPREY_LOCAL_MOD_SCALE_2X_999\n",
        encoding="utf-8",
    )
    (osprey_delta / "osprey" / "dotfiles.conf").write_text(
        "dock_output = DP-1\n"
        "# OSPREY_THINKPAD_DOCK_DP1\n",
        encoding="utf-8",
    )
    return linux_base, omarchy_delta, osprey_delta


def _hit_texts(res: dict) -> str:
    return "\n".join(h["text"] for h in res.get("hits", []))


def test_docker_layer_stack_lexical_save_load_rollback(tmp_path: Path):
    linux_base, omarchy_delta, osprey_delta = _seed_linux_and_deltas(tmp_path)
    omarchy_kv = tmp_path / "bundles" / "omarchy.kvlayer"
    osprey_kv = tmp_path / "bundles" / "osprey-local.kvlayer"
    whiteout_kv = tmp_path / "bundles" / "strip-nvme.kvlayer"

    ws1 = KVHawkWorkspace(repo_path=linux_base, mode="lexical")
    ws2 = KVHawkWorkspace(repo_path=linux_base, mode="lexical")
    try:
        assert ws1.stats()["n_files"] == 3

        l1 = ws1.commit_layer(
            "omarchy",
            source_dir=omarchy_delta,
            whiteout_paths=["init/mkinitcpio.conf"],
            layer_dir=omarchy_kv,
        )
        assert l1["schema"] == KVLAYER_SCHEMA
        assert l1["parent"] is None
        assert l1["mode"] == "lexical"
        assert len(l1["content_sha256"]) == 64
        assert l1["n_shadowed_blocks"] >= 2
        assert (omarchy_kv / "layer_manifest.json").is_file()

        assert "OMARCHY_CACHY_SCHED_0x2222" in _hit_texts(ws1.locate("OMARCHY_CACHY_SCHED_0x2222", top_k=4))
        assert "LINUX_SCHED_QUANTUM_BASE_0x1111" not in _hit_texts(ws1.locate("LINUX_SCHED_QUANTUM_BASE_0x1111", top_k=8))
        assert "LEGACY_MKINITCPIO_HOOKS_BASE" not in _hit_texts(ws1.locate("LEGACY_MKINITCPIO_HOOKS_BASE", top_k=8))
        assert "OMARCHY_HYPR_WINDOW_RULE_ZX1" in _hit_texts(ws1.locate("OMARCHY_HYPR_WINDOW_RULE_ZX1", top_k=4))
        assert "NVME_BASE_UNMODIFIED_SENTINEL_99" in _hit_texts(ws1.locate("NVME_BASE_UNMODIFIED_SENTINEL_99", top_k=4))

        # Tampering with either manifest payload or adding an untracked file must fail SHA-256 verification.
        tampered_json = tmp_path / "tampered_json.kvlayer"
        shutil.copytree(omarchy_kv, tampered_json)
        man = json.loads((tampered_json / "layer_manifest.json").read_text(encoding="utf-8"))
        man["block_metas"][0]["text"] += "\n// TAMPERED"
        (tampered_json / "layer_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            ws2.load_layer(tampered_json)
            raise AssertionError("Expected ValueError for tampered layer_manifest.json")
        except ValueError:
            pass

        tampered_extra = tmp_path / "tampered_extra.kvlayer"
        shutil.copytree(omarchy_kv, tampered_extra)
        (tampered_extra / "rogue.bin").write_bytes(b"corrupt")
        try:
            ws2.load_layer(tampered_extra)
            raise AssertionError("Expected ValueError for unexpected file in .kvlayer bundle")
        except ValueError:
            pass

        # Cold load verified omarchy bundle + stack osprey-local + stack pure whiteout layer.
        loaded1 = ws2.load_layer(omarchy_kv)
        assert loaded1["verified"] and loaded1["content_sha256"] == l1["content_sha256"]
        assert "OMARCHY_HYPR_WINDOW_RULE_ZX1" in _hit_texts(ws2.locate("OMARCHY_HYPR_WINDOW_RULE_ZX1", top_k=4))
        assert "LEGACY_MKINITCPIO_HOOKS_BASE" not in _hit_texts(ws2.locate("LEGACY_MKINITCPIO_HOOKS_BASE", top_k=8))

        l2 = ws2.commit_layer("osprey-local", source_dir=osprey_delta, layer_dir=osprey_kv)
        assert l2["parent"] == "omarchy"
        assert "OSPREY_LOCAL_MOD_SCALE_2X_999" in _hit_texts(ws2.locate("OSPREY_LOCAL_MOD_SCALE_2X_999", top_k=4))
        assert "OMARCHY_HYPR_WINDOW_RULE_ZX1" not in _hit_texts(ws2.locate("OMARCHY_HYPR_WINDOW_RULE_ZX1", top_k=8))
        assert "OSPREY_THINKPAD_DOCK_DP1" in _hit_texts(ws2.locate("OSPREY_THINKPAD_DOCK_DP1", top_k=4))

        l3 = ws2.commit_layer("strip-nvme", source_dir=None, whiteout_paths=["drivers/nvme.c"], layer_dir=whiteout_kv)
        assert l3["mode"] == "whiteout" and l3["parent"] == "osprey-local"
        assert "NVME_BASE_UNMODIFIED_SENTINEL_99" not in _hit_texts(ws2.locate("NVME_BASE_UNMODIFIED_SENTINEL_99", top_k=8))

        assert [layer["name"] for layer in ws2.list_layers()] == ["omarchy", "osprey-local", "strip-nvme"]

        # Enforce LIFO pop order
        try:
            ws2.pop_layer("omarchy")
            raise AssertionError("Expected ValueError for non-LIFO pop_layer")
        except ValueError:
            pass

        ws2.pop_layer("strip-nvme")
        assert "NVME_BASE_UNMODIFIED_SENTINEL_99" in _hit_texts(ws2.locate("NVME_BASE_UNMODIFIED_SENTINEL_99", top_k=4))

        ws2.pop_layer("osprey-local")
        assert "OSPREY_LOCAL_MOD_SCALE_2X_999" not in _hit_texts(ws2.locate("OSPREY_LOCAL_MOD_SCALE_2X_999", top_k=8))
        assert "OSPREY_THINKPAD_DOCK_DP1" not in _hit_texts(ws2.locate("OSPREY_THINKPAD_DOCK_DP1", top_k=8))
        assert "OMARCHY_HYPR_WINDOW_RULE_ZX1" in _hit_texts(ws2.locate("OMARCHY_HYPR_WINDOW_RULE_ZX1", top_k=4))
        assert "LEGACY_MKINITCPIO_HOOKS_BASE" not in _hit_texts(ws2.locate("LEGACY_MKINITCPIO_HOOKS_BASE", top_k=8))

        ws2.pop_layer("omarchy")
        assert ws2.list_layers() == []
        assert ws2.stats()["tombstoned_blocks"] == 0
        assert "LINUX_SCHED_QUANTUM_BASE_0x1111" in _hit_texts(ws2.locate("LINUX_SCHED_QUANTUM_BASE_0x1111", top_k=4))
        assert "LEGACY_MKINITCPIO_HOOKS_BASE" in _hit_texts(ws2.locate("LEGACY_MKINITCPIO_HOOKS_BASE", top_k=4))
        assert "OMARCHY_CACHY_SCHED_0x2222" not in _hit_texts(ws2.locate("OMARCHY_CACHY_SCHED_0x2222", top_k=8))
    finally:
        ws1.close()
        ws2.close()


def test_docker_layer_stack_mock_triton_3bit_kv_and_remote_mcp(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    linux_base, omarchy_delta, osprey_delta = _seed_linux_and_deltas(tmp_path)
    omarchy_kv = tmp_path / "kv_bundles" / "omarchy.kvlayer"
    osprey_kv = tmp_path / "kv_bundles" / "osprey-local.kvlayer"

    ws_build = KVHawkWorkspace(repo_path=linux_base, mode="mock_triton")
    ws_srv = KVHawkWorkspace(repo_path=linux_base, mode="mock_triton")
    ws_cpu = KVHawkWorkspace(repo_path=linux_base, mode="lexical")
    token = "kvlayer-remote-token-77"
    srv = create_server(ws_srv, host="127.0.0.1", port=0, api_token=token)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        c_res = ws_build.commit_layer(
            "omarchy",
            source_dir=omarchy_delta,
            whiteout_paths=["init/mkinitcpio.conf"],
            layer_dir=omarchy_kv,
        )
        assert c_res["mode"] == "3bit_kv"
        assert (omarchy_kv / "cartridge_meta.json").is_file()
        assert (omarchy_kv / "shard_0000.bin").is_file()
        assert (omarchy_kv / "layer_manifest.json").is_file()

        # Flip 1 byte in binary 3-bit KV shard and confirm verification rejects it
        tampered_kv = tmp_path / "kv_bundles" / "tampered_3bit.kvlayer"
        shutil.copytree(omarchy_kv, tampered_kv)
        shard_p = tampered_kv / "shard_0000.bin"
        raw_bytes = bytearray(shard_p.read_bytes())
        raw_bytes[0] ^= 0xFF
        shard_p.write_bytes(bytes(raw_bytes))
        try:
            ws_srv.load_layer(tampered_kv)
            raise AssertionError("Expected ValueError on 1-byte shard corruption")
        except ValueError:
            pass

        # Drive the remote 3-bit KV server through MCPServer + Bearer-authenticated _RemoteKVHawkClient
        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token=token)
        mcp = MCPServer(remote)

        tool_names = {t["name"] for t in mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert {"kvhawk_layers", "kvhawk_layer_commit", "kvhawk_layer_load", "kvhawk_layer_pop"} <= tool_names

        r_load = mcp.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "kvhawk_layer_load", "arguments": {"layer_dir": str(omarchy_kv)}},
        })
        assert not r_load["result"]["isError"]
        loaded_info = json.loads(r_load["result"]["content"][0]["text"])
        assert loaded_info["mode"] == "3bit_kv" and loaded_info["verified"]

        r_commit2 = mcp.handle_message({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "kvhawk_layer_commit",
                "arguments": {"name": "osprey-local", "source_dir": str(osprey_delta), "layer_dir": str(osprey_kv)},
            },
        })
        assert not r_commit2["result"]["isError"]

        r_layers = mcp.handle_message({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "kvhawk_layers", "arguments": {}},
        })
        layers_list = json.loads(r_layers["result"]["content"][0]["text"])["layers"]
        assert [x["name"] for x in layers_list] == ["omarchy", "osprey-local"]
        assert layers_list[1]["parent"] == "omarchy"

        r_brief = mcp.handle_message({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "kvhawk_brief", "arguments": {"query": "OSPREY_THINKPAD_DOCK_DP1", "page_blocks": 4, "max_new_tokens": 4}},
        })
        br = json.loads(r_brief["result"]["content"][0]["text"])
        assert br["synthesis_mode"] == "3bit_pre_rope_triton_kv"
        assert br["paged_tokens"] > 0 and "<kvhawk_context" in br["context_packet"]

        r_pop = mcp.handle_message({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "kvhawk_layer_pop", "arguments": {"name": "osprey-local"}},
        })
        pop_info = json.loads(r_pop["result"]["content"][0]["text"])
        assert pop_info["popped_layer"] == "osprey-local" and pop_info["remaining_layers"] == ["omarchy"]

        # Verify 3bit_kv bundle is also cross-loadable on a CPU-only lexical workspace
        cpu_loaded = ws_cpu.load_layer(omarchy_kv)
        assert cpu_loaded["verified"]
        assert "OMARCHY_HYPR_WINDOW_RULE_ZX1" in _hit_texts(ws_cpu.locate("OMARCHY_HYPR_WINDOW_RULE_ZX1", top_k=4))
        assert "LEGACY_MKINITCPIO_HOOKS_BASE" not in _hit_texts(ws_cpu.locate("LEGACY_MKINITCPIO_HOOKS_BASE", top_k=8))
    finally:
        srv.shutdown()
        srv.server_close()
        ws_build.close()
        ws_srv.close()
        ws_cpu.close()
