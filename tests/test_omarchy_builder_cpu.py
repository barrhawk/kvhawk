#!/usr/bin/env python3
"""Zero-PyTorch CPU unit tests for `benchmarks/v050/build_omarchy_kvimage.py` and multi-layer MCP mount."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kvhawk.cartridge_sidecar import MAX_SIDECAR_BYTES, SIDECAR_DIRNAME, CartridgeSidecarBundle
from kvhawk.images import KVImageStore
from kvhawk.kv_context_api import TenantIsolationError
from kvhawk.mcp_server import MCPServer
from kvhawk.mmap_store import open_mmap_snapshot
from kvhawk.workspace import BlockMeta, KVHawkWorkspace

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILDER_PATH = _REPO_ROOT / "benchmarks" / "v050" / "build_omarchy_kvimage.py"


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("build_omarchy_kvimage", _BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_five_layer_fixture(root: Path) -> dict[str, Path]:
    """Create a tiny deterministic 5-layer fixture including SHA-256 duplicates and extensionless `#!` scripts."""
    layers = {
        "linux-patches": root / "linux-patches",
        "omarchy": root / "omarchy",
        "omarchy-pkgs": root / "omarchy-pkgs",
        "issues": root / "issues",
        "linux-upstream": root / "linux-upstream",
    }
    for d in layers.values():
        d.mkdir(parents=True, exist_ok=True)

    shared_patch = (
        "diff --git a/drivers/usb/host/xhci-ring.c b/drivers/usb/host/xhci-ring.c\n"
        "--- a/drivers/usb/host/xhci-ring.c\n"
        "+++ b/drivers/usb/host/xhci-ring.c\n"
        "@@ -955,6 +956,10 @@ static void xhci_handle_halted_endpoint(void)\n"
        "+static void xhci_cancel_ring_tds(void *ring) {}\n"
    )
    (layers["linux-patches"] / "0611-usb-xhci-test.patch").write_text(shared_patch, encoding="utf-8")
    (layers["linux-patches"] / "0680-wifi-brcmfmac-d3-ack.patch").write_text(
        "diff --git a/drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.c "
        "b/drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.c\n"
        "--- a/drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.c\n"
        "+++ b/drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.c\n"
        "@@ -2652,5 +2652,8 @@ static int brcmf_pcie_pm_enter_D3(struct device *dev)\n"
        "+\t/* ignore missing D3 ACK without wowl_enabled */\n",
        encoding="utf-8",
    )
    (layers["linux-patches"] / "0110-bore-test.patch").write_text(
        "diff --git a/kernel/sched/fair.c b/kernel/sched/fair.c\n"
        "+++ b/kernel/sched/fair.c\n"
        "+#define CONFIG_SCHED_BORE_SENTINEL 1\n",
        encoding="utf-8",
    )

    # Intentional duplicate SHA-256 copy inside omarchy-pkgs (e.g., eevdf variant carrying same patch)
    (layers["omarchy-pkgs"] / "pkgbuilds" / "linux-omarchy-eevdf").mkdir(parents=True, exist_ok=True)
    (layers["omarchy-pkgs"] / "pkgbuilds" / "linux-omarchy-eevdf" / "0611-usb-xhci-test.patch").write_text(
        shared_patch,
        encoding="utf-8",
    )
    (layers["omarchy-pkgs"] / "pkgbuilds" / "linux-omarchy").mkdir(parents=True, exist_ok=True)
    (layers["omarchy-pkgs"] / "pkgbuilds" / "linux-omarchy" / "PKGBUILD").write_text(
        "pkgbase=linux-omarchy\npkgver=7.3.6\n# BORE + ADIOS kernel\n",
        encoding="utf-8",
    )
    (layers["omarchy-pkgs"] / "pkgbuilds" / "dell-xps13-sidecar-amps").mkdir(parents=True, exist_ok=True)
    (layers["omarchy-pkgs"] / "pkgbuilds" / "dell-xps13-sidecar-amps" / "PKGBUILD").write_text(
        "pkgname=dell-xps13-sidecar-amps\n# 1028:0e53 SOC_SDW_SIDECAR_AMPS\n",
        encoding="utf-8",
    )

    # Omarchy layer: BOTH .sh hardware rules AND extensionless #!/bin/bash bin/omarchy-hw-* script
    (layers["omarchy"] / "install" / "hardware").mkdir(parents=True, exist_ok=True)
    (layers["omarchy"] / "install" / "hardware" / "audio-quirks.sh").write_text(
        "#!/usr/bin/env bash\n# Dell XPS 13 DX13260 1028:0e53 SOC_SDW_SIDECAR_AMPS\n",
        encoding="utf-8",
    )
    (layers["omarchy"] / "bin").mkdir(parents=True, exist_ok=True)
    (layers["omarchy"] / "bin" / "omarchy-hw-apple-wifi").write_text(
        "#!/bin/bash\n# Reload brcmfmac helper for Apple hardware\n",
        encoding="utf-8",
    )
    # Extensionless non-shebang file MUST be ignored
    (layers["omarchy"] / "bin" / "raw_data_no_shebang").write_text(
        "not a script and no extension\n",
        encoding="utf-8",
    )

    (layers["issues"] / "markdown").mkdir(parents=True, exist_ok=True)
    (layers["issues"] / "markdown" / "omacom_omarchy_issue_17124.md").write_text(
        "# [omacom/omarchy#17124] MacBook BCM43602 brcmfmac wedges after deep suspend\n"
        "Every firmware command times out with -5 after suspend on BCM43602.\n",
        encoding="utf-8",
    )

    (layers["linux-upstream"] / "drivers" / "usb" / "host").mkdir(parents=True, exist_ok=True)
    (layers["linux-upstream"] / "drivers" / "usb" / "host" / "xhci-ring.c").write_text(
        "static void xhci_cancel_ring_tds(void *ring) { /* upstream stub */ }\n",
        encoding="utf-8",
    )
    (layers["linux-upstream"] / "drivers" / "net" / "wireless" / "broadcom" / "brcm80211" / "brcmfmac").mkdir(
        parents=True, exist_ok=True
    )
    (layers["linux-upstream"] / "drivers" / "net" / "wireless" / "broadcom" / "brcm80211" / "brcmfmac" / "pcie.c").write_text(
        "static int brcmf_pcie_pm_enter_D3(void *dev) { return 0; }\n"
        "static int brcmf_pcie_pm_leave_D3(void *dev) { return 0; }\n",
        encoding="utf-8",
    )
    (layers["linux-upstream"] / "kernel" / "sched").mkdir(parents=True, exist_ok=True)
    (layers["linux-upstream"] / "kernel" / "sched" / "fair.c").write_text(
        "void sched_fair_bore_hook(void) { /* upstream fair stub */ }\n",
        encoding="utf-8",
    )
    return layers


def test_omarchy_builder_five_layers_dedup_sidecar_and_zero_pytorch(tmp_path: Path):
    mod = _load_builder_module()
    layers = _seed_five_layer_fixture(tmp_path / "fixture")
    out_img = tmp_path / "omarchy-kernel.kvimage"

    receipt = mod.build_omarchy_kvimage(
        layer_dirs=layers,
        output_dir=out_img,
        ref="omarchy-kernel:test",
        mode="lexical",
        max_blocks=2000,
        adapter_rank=8,
    )

    # 1. Zero-PyTorch import hygiene (verified in-process here + isolated clean subprocess below)
    assert receipt["zero_pytorch_ok"] is True

    # 2. SHA-256 deduplication eliminated the duplicate 0611 patch copy
    assert receipt["dedup"]["deduplicated_files"] == 1
    assert receipt["dedup"]["dedup_bytes_saved"] > 0
    assert receipt["dedup"]["unique_files_staged"] == receipt["dedup"]["total_files_scanned"] - 1

    # 3. Extensionless #!/bin/bash script in omarchy/bin/ IS indexed; non-shebang file is skipped
    file_stats = json.loads((out_img / "file_stats.json").read_text(encoding="utf-8"))
    assert "omarchy/bin/omarchy-hw-apple-wifi" in file_stats
    assert "omarchy/bin/raw_data_no_shebang" not in file_stats

    # 4. Cartridge hygiene: no stray .kvhawk.lock and scrubbed portable repo_path in cache_manifest.json
    assert not (out_img / ".kvhawk.lock").exists()
    cache_man = json.loads((out_img / "cache_manifest.json").read_text(encoding="utf-8"))
    assert cache_man["repo_path"] == "omarchy-unified-5layer"
    assert ("/" + "home/") not in json.dumps(cache_man)

    # 5. All 5 layers present as explicit per-block namespaces in chunk_records.bin & manifests
    expected_ns = {"linux-patches", "omarchy", "omarchy-pkgs", "issues", "linux-upstream"}
    assert set(receipt["namespaces"]) == expected_ns
    for ns in expected_ns:
        assert receipt["namespace_block_counts"][ns] >= 1

    snap = open_mmap_snapshot(out_img, cache_man, BlockMeta)
    try:
        seen_ns = {snap.get_block(bid).namespace for bid in range(snap.n_records)}
        assert seen_ns == expected_ns
    finally:
        snap.close()

    # 6. Canonical `.kvimage` verification passes
    store = KVImageStore(tmp_path)
    ver = store.verify_image(out_img)
    assert ver["verified"] is True

    # 7. `< 1 MiB` corpus-mined sidecar attached cleanly inside sidecar_v1/ and round-trips
    sidecar_dir = out_img / SIDECAR_DIRNAME
    assert sidecar_dir.is_dir()
    assert 0 < receipt["sidecar_v1"]["total_bytes"] <= MAX_SIDECAR_BYTES
    assert receipt["sidecar_v1"]["under_1mib"] is True
    loaded_sc = CartridgeSidecarBundle.load(sidecar_dir)
    assert loaded_sc.cartridge_id == "omarchy-kernel:test"
    # Corpus-mined alias links BCM43602 (from issue#17124) -> 0680 patch & brcmfmac/pcie.c
    assert "bcm43602" in loaded_sc.alias_graph.expansions
    assert any("0680-wifi-brcmfmac-d3-ack.patch" in t for t in loaded_sc.alias_graph.expansions["bcm43602"])

    # 8. `kvhawk-mcp` auto-preserves 5-layer namespaces + auto-loads sidecar_v1 for live query expansion
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", persist=False)
    try:
        mcp = MCPServer(ws)
        m_resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_mount_image",
                    "arguments": {
                        "name": "omarchy_kernel",
                        "image": str(out_img),
                        "namespace": "omarchy-kernel",
                        "verify": True,
                    },
                },
            }
        )
        assert not m_resp["result"]["isError"]
        m_payload = json.loads(m_resp["result"]["content"][0]["text"])
        assert m_payload["mounted_blocks"] == receipt["n_blocks"]
        assert m_payload["preserve_namespaces"] is True
        assert m_payload["sidecar_loaded"] is True
        assert expected_ns.issubset(set(m_payload["namespaces"]))

        # Live sidecar expansion bridges raw hardware query "BCM43602" -> issues + linux-patches + linux-upstream
        r_cross = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {"query": "BCM43602", "top_k": 8},
                },
            }
        )
        assert not r_cross["result"]["isError"]
        p_cross = json.loads(r_cross["result"]["content"][0]["text"])
        assert p_cross["sidecar_expanded"] is True
        assert p_cross["sidecar_expansions"]
        hit_ns = {h["namespace"] for h in p_cross["hits"]}
        assert "issues" in hit_ns
        assert "linux-patches" in hit_ns
        assert "linux-upstream" in hit_ns

        # Single-layer namespace filtering works natively (without path_glob!)
        r_layer = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {"query": "brcmfmac", "namespace": "omarchy", "top_k": 5},
                },
            }
        )
        assert not r_layer["result"]["isError"]
        p_layer = json.loads(r_layer["result"]["content"][0]["text"])
        assert p_layer["hits"]
        assert all(h["namespace"] == "omarchy" for h in p_layer["hits"])
        assert any("omarchy/bin/omarchy-hw-apple-wifi" in h["rel_path"] for h in p_layer["hits"])

        # Outer mount namespace filter ("omarchy-kernel") still matches the whole cartridge
        r_outer = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_search",
                    "arguments": {"query": "CONFIG_SCHED_BORE_SENTINEL", "namespace": "omarchy-kernel", "top_k": 3},
                },
            }
        )
        assert not r_outer["result"]["isError"]
        p_outer = json.loads(r_outer["result"]["content"][0]["text"])
        assert p_outer["hits"]
        assert p_outer["hits"][0]["namespace"] == "linux-patches"
    finally:
        ws.close()


def test_omarchy_builder_zero_pytorch_subprocess(tmp_path: Path):
    """Verify full 5-layer build + MCP mount + search imports ZERO torch/triton in a clean process."""
    layers = _seed_five_layer_fixture(tmp_path / "sub_fixture")
    out_img = tmp_path / "sub_omarchy.kvimage"
    layers_json = json.dumps({k: str(v) for k, v in layers.items()})
    code = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('build_omarchy_kvimage', {str(_BUILDER_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"layers = {{k: Path(v) for k, v in json.loads({layers_json!r}).items()}}\n"
        f"receipt = mod.build_omarchy_kvimage(layer_dirs=layers, output_dir=Path({str(out_img)!r}), ref='omarchy-kernel:sub', mode='lexical', max_blocks=2000, adapter_rank=8)\n"
        "assert receipt['zero_pytorch_ok'] is True\n"
        "from kvhawk.mcp_server import MCPServer\n"
        "from kvhawk.workspace import KVHawkWorkspace\n"
        "ws = KVHawkWorkspace(repo_path=None, mode='lexical', persist=False)\n"
        "try:\n"
        "    mcp = MCPServer(ws)\n"
        f"    r = mcp.handle_message({{'jsonrpc':'2.0','id':1,'method':'tools/call','params':{{'name':'kvhawk_mount_image','arguments':{{'name':'omarchy_kernel','image':{str(out_img)!r},'namespace':'omarchy-kernel','preserve_namespaces':True,'verify':True}}}}}})\n"
        "    assert not r['result']['isError']\n"
        "finally:\n"
        "    ws.close()\n"
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not banned, f'Forbidden modules imported: {banned}'\n"
        "print('SUBPROCESS_ZERO_PYTORCH_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SUBPROCESS_ZERO_PYTORCH_OK" in proc.stdout


def test_omarchy_builder_no_hardcoded_home_paths():
    for path in (_BUILDER_PATH, Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        assert ("/" + "home/") not in src
        assert ("/" + "Users/") not in src
        assert ("100" + ".68.") not in src


def test_omarchy_builder_edge_cases_empty_binary_and_tenant_isolation(tmp_path: Path):
    mod = _load_builder_module()

    # 1. Empty layers raise ValueError with zero orphan output dir
    empty_dir = tmp_path / "empty_layer"
    empty_dir.mkdir()
    out_empty = tmp_path / "should_not_exist.kvimage"
    with pytest.raises(ValueError, match="No indexable text files"):
        mod.build_omarchy_kvimage(
            layer_dirs={k: empty_dir for k in mod.LAYER_ORDER},
            output_dir=out_empty,
            ref="omarchy-kernel:empty",
            mode="lexical",
        )
    assert not out_empty.exists()

    # 2. Binary & .sig files are skipped; tenant_salt enforces HijackKV isolation at BOTH load and mount_image()
    layers = _seed_five_layer_fixture(tmp_path / "fixture_edge")
    (layers["linux-patches"] / "0611-usb-xhci-test.patch.sig").write_text("PGP SIGNATURE", encoding="utf-8")
    (layers["omarchy"] / "blob.bin").write_bytes(b"\x00\x01\x02\x03binarypayload")

    out_img = tmp_path / "tenant.kvimage"
    receipt = mod.build_omarchy_kvimage(
        layer_dirs=layers,
        output_dir=out_img,
        ref="omarchy-kernel:tenant",
        mode="lexical",
        max_blocks=2000,
        adapter_rank=8,
        tenant_salt="tenant-alpha-secret",
    )
    assert receipt["zero_pytorch_ok"] is True

    # Direct sidecar load enforces tenant isolation
    loaded_ok = CartridgeSidecarBundle.load(out_img / SIDECAR_DIRNAME, tenant_salt="tenant-alpha-secret")
    assert loaded_ok.cartridge_id == "omarchy-kernel:tenant"
    with pytest.raises(TenantIsolationError):
        CartridgeSidecarBundle.load(out_img / SIDECAR_DIRNAME, tenant_salt="wrong-tenant")
    with pytest.raises(TenantIsolationError):
        CartridgeSidecarBundle.load(out_img / SIDECAR_DIRNAME, tenant_salt=None)

    # Workspace mount_image() ALSO enforces tenant isolation atomically before attaching blocks
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", persist=False)
    try:
        with pytest.raises(TenantIsolationError):
            ws.mount_image("t_bad", out_img, tenant_salt="wrong-tenant")
        assert len(ws.blocks) == 0

        with pytest.raises(TenantIsolationError):
            ws.mount_image("t_none", out_img, tenant_salt=None)
        assert len(ws.blocks) == 0

        m_ok = ws.mount_image("t_ok", out_img, tenant_salt="tenant-alpha-secret")
        assert m_ok["sidecar_loaded"] is True
        assert m_ok["mounted_blocks"] == receipt["n_blocks"]
    finally:
        ws.close()
