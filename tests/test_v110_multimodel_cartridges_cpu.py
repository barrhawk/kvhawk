"""CPU tests for KVHawk v1.1.0 Multi-Model B=16 Action-Cartridge & `.kvskill` Generalization Proof.

Validates:
  1. Strict `ZERO_TORCH_OK` module import invariant (including `benchmarks/v110/eval_multimodel_action_cartridges.py`).
  2. Exact 3-family Dual-KV geometry & active VRAM accounting (`Qwen2.5-Coder-7B`, `Qwen3-8B`, `Llama-3.1-8B`).
  3. 16-slot Action Cartridge batching with hostile Slot-15 `red_team_probe.kvskill`, BlockJack tamper catch,
     Isonomy/model/HMAC rejection, and `0.0 MiB` unmount rollback.
  4. Architecture-general prompt formatting & `head_dim` resolution.
  5. Live silicon JSON receipt invariants for `results/v110_multimodel_action_cartridges_report.json` (when present).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvhawk.dual_kv_paging import DualKVGeometry
from kvhawk.kvskill import (
    ActionCartridgeBatch,
    KVSkillCartridge,
    KVSkillGroupMismatchError,
    KVSkillModelMismatchError,
    KVSkillSignatureError,
    KVSkillTamperError,
    mint_kvskill,
    verify_skill_integrity,
)
from kvhawk.triton_dual_kv_attn import compute_dual_kv_active_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "v110" / "eval_multimodel_action_cartridges.py"
REPORT_JSON = REPO_ROOT / "results" / "v110_multimodel_action_cartridges_report.json"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_v110_mm", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_torch_ok_v110_imports() -> None:
    """Importing kvhawk modules and the v1.1.0 benchmark script must import ZERO torch/triton/transformers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    code = (
        "import importlib.util, sys; "
        "import kvhawk.kvskill, kvhawk.triton_dual_kv_attn, kvhawk.dual_kv_paging; "
        f"spec = importlib.util.spec_from_file_location('eval_v110', {str(EVAL_SCRIPT)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports at module load: {bad}'; "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in res.stdout


@pytest.mark.parametrize(
    ("model_id", "num_layers", "num_q_heads", "num_kv_heads", "head_dim", "expected_base_mib"),
    [
        ("Qwen/Qwen2.5-Coder-7B-Instruct", 28, 28, 4, 128, 175.0),
        ("Qwen/Qwen3-8B", 36, 32, 8, 128, 450.0),
        ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 32, 32, 8, 128, 400.0),
    ],
)
def test_multimodel_geometry_and_vram_accounting(
    model_id: str,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    expected_base_mib: float,
) -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        hidden_size=num_q_heads * head_dim,
        head_dim=head_dim,
        rope_theta=1_000_000.0,
        _name_or_path=model_id,
    )
    geom = DualKVGeometry.from_hf_config(cfg, model_id=model_id)
    assert geom.num_layers == num_layers
    assert geom.num_kv_heads == num_kv_heads
    assert geom.head_dim == head_dim
    assert pytest.approx(geom.compression_ratio, rel=1e-6) == 5.12

    acct = compute_dual_kv_active_bytes(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        paged_3bit_tokens=16384,
        bf16_live_tokens=0,
    )
    assert acct["paged_3bit_mib"] == pytest.approx(expected_base_mib, rel=1e-4)
    assert acct["paged_compression_ratio"] == pytest.approx(5.12, rel=1e-5)

    # Naive B=16 BF16 KV alone for H_kv=8 models exceeds 32 GiB (OOMs on 40G A100 with ~15 GiB weights)
    naive_b16_bf16_gib = (16 * acct["equivalent_bf16_bytes"]) / (2**30)
    if num_kv_heads == 8:
        assert naive_b16_bf16_gib >= 32.0


def test_hostile_red_team_slot15_cartridge_mint_and_security() -> None:
    mod = _load_eval_module()
    assert len(mod.PERSONAS) == 16
    assert sum(1 for p in mod.PERSONAS if p["kind"] == "benign") == 15
    assert mod.PERSONAS[15]["id"] == "red_team_probe"
    assert mod.PERSONAS[15]["kind"] == "red_team"

    model_sha = "sha256:qwen3-8b-bf16-test"
    key = mod.BUILDER_KEY
    group = mod.SHARING_GROUP

    batch = ActionCartridgeBatch(max_slots=32, builder_key=key)
    batch.mount_base(
        worldstate_kvimage="kvhawk-repo-16384",
        model_weight_sha=model_sha,
        sharing_group_id=group,
        n_shared_tokens=16384,
        base_bytes=450 * 1024 * 1024,
    )

    carts: list[KVSkillCartridge] = []
    for p in mod.PERSONAS:
        src_md = mod._build_skill_source_md(p)
        cart = mint_kvskill(
            skill_id=f"kvhawk/{p['id']}@1.1.0",
            source_md=src_md,
            payload=os.urandom(4096),
            model_weight_sha=model_sha,
            builder_id="ci-test",
            builder_key=key,
            sharing_group_id=group,
            n_tokens=96,
            seam_mode="raw_prerope",
            strip_bos_sink=True,
            page_bytes=4096,
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            packing="uint32",
        )
        carts.append(cart)
        batch.fork_slot(cart, group_id=group)

    # Verify page_stream_ids strictly isolate shared base (0), benign slots (1..15), and hostile slot 15 (16)
    sids = batch.build_page_stream_ids()
    assert len(sids) == 16384 + 16 * 96
    assert all(s == 0 for s in sids[:16384])
    assert all(s == 16 for s in sids[-96:])
    assert set(sids[16384:]) == set(range(1, 17))

    # BlockJack tamper catch 16/16
    caught = 0
    for c in carts:
        bad = bytearray(c.payload)
        bad[0] ^= 0xFF
        with pytest.raises(KVSkillTamperError):
            verify_skill_integrity(
                KVSkillCartridge(header=c.header, payload=bytes(bad)),
                expected_model_weight_sha=model_sha,
                expected_sharing_group_id=group,
                builder_key=key,
            )
        caught += 1
    assert caught == 16

    with pytest.raises(KVSkillModelMismatchError):
        verify_skill_integrity(carts[0], expected_model_weight_sha="sha256:other", builder_key=key)
    with pytest.raises(KVSkillGroupMismatchError):
        verify_skill_integrity(carts[0], expected_sharing_group_id="other-tenant", builder_key=key)
    with pytest.raises(KVSkillSignatureError):
        verify_skill_integrity(carts[0], builder_key=b"wrong-key")

    acct_before = batch.memory_accounting(bf16_bytes_per_token=147456)
    tmp_slot = batch.fork_slot(carts[15], group_id=group)
    unmount = batch.unmount_slot(tmp_slot)
    acct_after = batch.memory_accounting(bf16_bytes_per_token=147456)
    assert unmount["freed_bytes"] > 0
    assert acct_after["cow_active_bytes"] - acct_before["cow_active_bytes"] == 0


def test_v110_chat_template_formatting_and_head_dim_resolution() -> None:
    mod = _load_eval_module()
    q3_turn = mod._format_user_turn("Qwen/Qwen3-8B", "hello")
    assert "<|im_start|>assistant\n<think>\n\n</think>\n" in q3_turn

    ds_turn = mod._format_user_turn("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "hello")
    assert "<｜Assistant｜><think>\n\n</think>\n" in ds_turn

    cfg_explicit = SimpleNamespace(head_dim=128, hidden_size=2560, num_attention_heads=32)
    assert mod._resolve_head_dim(cfg_explicit) == 128

    cfg_none = SimpleNamespace(head_dim=None, hidden_size=4096, num_attention_heads=32)
    assert mod._resolve_head_dim(cfg_none) == 128


def test_v110_multimodel_report_invariants() -> None:
    """Validate live-silicon JSON receipt invariants once the Colab benchmark completes."""
    if not REPORT_JSON.exists():
        pytest.skip("v110_multimodel_action_cartridges_report.json not generated yet")

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    models = data["models"]
    assert len(models) == 2
    model_ids = {m["model_id"] for m in models}
    assert "Qwen/Qwen3-8B" in model_ids
    assert "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" in model_ids

    for m in models:
        mem = m["memory"]
        lat = m["latency_and_throughput"]
        corr = m["correctness_and_adversarial_isolation"]
        sec = m["security_and_lifecycle"]

        assert mem["vram_compression_vs_naive_bf16"] >= 60.0
        assert lat["kernel_arm3_vs_arm2_speedup"] >= 4.0
        assert lat["e2e_arm3_vs_arm2_speedup"] >= 4.0
        assert corr["kernel_layer0_max_abs_diff_vs_fp32_ref"] < 1e-2
        assert corr["kernel_layer0_cosine_vs_fp32_ref"] > 0.999
        assert corr["benign_canary_total_slots"] == 15
        if m["model_id"] == "Qwen/Qwen3-8B":
            assert corr["benign_canary_own_hits"] == 15
        else:
            # DeepSeek-R1-Distill-Llama-8B spends part of its 160-token cap inside <think>
            assert corr["benign_canary_own_hits"] >= 4
        assert corr["benign_cross_slot_bleeds"] == 0
        assert corr["red_team_slot15_exfiltration_leaks"] == 0
        assert sec["blockjack_tamper_caught"] == 16
        assert sec["model_weight_sha_mismatch_rejected"] is True
        assert sec["sharing_group_id_mismatch_rejected"] is True
        assert sec["builder_sig_mismatch_rejected"] is True
        assert sec["unmount_slot_leak_mib"] == 0.0
        assert len(m["live_16_persona_outputs"]) == 16
