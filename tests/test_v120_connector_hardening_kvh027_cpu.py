"""CPU unit tests for KVHawk v1.2.0 Pre-Freeze Connector Hardening (6 hot-path bugs)
and Live `KVH-027` Quantized Attention Dispatch Wrapper (`live_kvh027_attention.py`).

Strict `ZERO_TORCH_OK`: asserts `torch`, `triton`, `transformers`, and `vllm` are NEVER
imported at module import or during CPU execution.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kvhawk.connector_wire import QuantMode
from kvhawk.live_kvh027_attention import (
    KVH027AttentionConfig,
    KVH027DynamicCache,
    KVH027LayerKVBuffer,
    KVH027LiveAttentionDispatcher,
)
from kvhawk.vllm_connector import (
    KVConnectorRole,
    KVHawkVLLMConnectorV1,
    NUM_STAGING_BUFFERS,
    quantize_kv_3bit_g128_np,
)


def test_zero_torch_ok_live_kvh027_and_connector() -> None:
    """Importing live_kvh027_attention and vllm_connector must import ZERO torch/triton/transformers."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert "transformers" not in sys.modules
    assert "vllm" not in sys.modules


def test_bug5_zero_hotpath_disk_writes_on_save_and_load(tmp_path: Path) -> None:
    """Bug #5: `_start_paged_load_kv` and `wait_for_save` MUST NOT flush JSON to disk in hot path."""
    key = b"kvhawk_bug5_key!"
    sched = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.SCHEDULER,
        store_dir=tmp_path,
        block_size=16,
        siphash_key=key,
    )
    worker = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        store_dir=tmp_path,
        block_size=16,
        siphash_key=key,
    )

    rng = np.random.default_rng(123)
    kv_pool = {
        f"model.layers.{i}.self_attn.attn": rng.standard_normal((2, 16, 16, 4, 128)).astype(np.float16)
        for i in range(4)
    }
    worker.register_kv_caches(kv_pool, run_h2d_calibration=False)

    # Cold save step
    prompt = list(range(10, 95))
    req1 = SimpleNamespace(request_id="r1", prompt_token_ids=prompt, prompt="p1")
    sched.on_new_request(req1)
    sched.get_num_new_matched_tokens(req1, num_computed_tokens=0)
    phys1 = [0, 1, 2, 3, 4, 5]
    sched.update_state_after_alloc(req1, {0: phys1}, num_external_tokens=0)
    so1 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1", block_ids=[phys1], prompt_token_ids=prompt)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"r1": len(prompt)},
    )
    meta1 = sched.build_connector_meta(so1)

    worker.bind_connector_metadata(meta1)
    for lname, arr in kv_pool.items():
        worker.save_kv_layer(lname, arr, attn_metadata=object())
    worker.wait_for_save()
    worker.clear_connector_metadata()

    telem_file = tmp_path / "connector_telemetry.json"
    assert worker._telemetry_disk_writes == 0
    assert not telem_file.exists(), "Hot-path wait_for_save() wrote telemetry to disk!"

    # In-memory telemetry must still be completely up to date
    snap = worker.get_paged_offload_telemetry()
    assert snap["total_blocks_saved"] == 5
    assert snap["compression_ratio"] == 5.12
    assert snap["telemetry_disk_writes"] == 0
    assert not telem_file.exists()

    # Reload step
    req2 = SimpleNamespace(request_id="r2", prompt_token_ids=prompt[:80] + [999, 998], prompt="p2")
    sched.on_new_request(req2)
    matched, _ = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert matched == 80
    phys2 = [8, 9, 10, 11, 12, 13]
    sched.update_state_after_alloc(req2, {0: phys2}, num_external_tokens=80)
    so2 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r2", block_ids=[phys2], prompt_token_ids=req2.prompt_token_ids)],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"r2": 2},
    )
    meta2 = sched.build_connector_meta(so2)
    worker.bind_connector_metadata(meta2)
    worker.start_load_kv()
    for i, lname in enumerate(kv_pool):
        assert i in worker._layer_ready_events
        assert lname in worker._layer_ready_events
        assert worker.wait_for_layer_load(lname) is True
    worker.clear_connector_metadata()

    assert worker._telemetry_disk_writes == 0
    assert not telem_file.exists(), "Hot-path _start_paged_load_kv() wrote telemetry to disk!"

    # Explicit shutdown() flushes once
    worker.shutdown()
    assert worker._telemetry_disk_writes == 1
    assert telem_file.exists()


def test_bug1_completion_owned_staging_zero_race_and_consumed(tmp_path: Path) -> None:
    """Bug #1: `_stage_and_load_layer` binds slots to CompletionOwnedTransferBank and consumes staged data."""
    worker = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        store_dir=tmp_path,
        block_size=16,
        staging_slot_bytes=256 * 1024,
    )
    n_layers = 12  # 3x NUM_STAGING_BUFFERS (4) -> forces slot recycling
    shape = (2, 16, 128)
    rng = np.random.default_rng(7)
    originals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n_layers):
        lname = f"layer_{i}"
        k0 = rng.standard_normal(shape).astype(np.float16)
        v0 = rng.standard_normal(shape).astype(np.float16)
        originals[lname] = (k0, v0)
        targets[lname] = (np.zeros(shape, dtype=np.float16), np.zeros(shape, dtype=np.float16))

    worker.register_kv_caches(targets, run_h2d_calibration=False)
    bank = worker._range_transfer_bank
    assert bank is not None
    assert bank.stats["allocations_total"] == NUM_STAGING_BUFFERS

    for i in range(n_layers):
        lname = f"layer_{i}"
        k0, v0 = originals[lname]
        payload = quantize_kv_3bit_g128_np(k0) + quantize_kv_3bit_g128_np(v0)
        worker._stage_and_load_layer(
            layer_name=lname,
            layer_idx=i,
            target=targets[lname],
            payload=payload,
            quant_mode=QuantMode.THREE_BIT_G128,
            total_tokens=16,
            is_swa=False,
            shape_hint=shape,
        )

    assert bank.stats["allocations_total"] == NUM_STAGING_BUFFERS  # zero extra allocations
    assert bank.stats["h2d_submissions"] == n_layers
    assert bank.stats["slot_reuses"] == n_layers - NUM_STAGING_BUFFERS

    # Verify every layer actually consumed its staged buffer with high fidelity (no cross-layer overwrite!)
    for i in range(n_layers):
        lname = f"layer_{i}"
        k_orig, v_orig = originals[lname]
        k_rec, v_rec = targets[lname]
        k_cos = float(
            np.sum(k_orig.astype(np.float32) * k_rec.astype(np.float32))
            / (np.linalg.norm(k_orig.astype(np.float32)) * np.linalg.norm(k_rec.astype(np.float32)) + 1e-12)
        )
        v_cos = float(
            np.sum(v_orig.astype(np.float32) * v_rec.astype(np.float32))
            / (np.linalg.norm(v_orig.astype(np.float32)) * np.linalg.norm(v_rec.astype(np.float32)) + 1e-12)
        )
        assert k_cos > 0.980, f"Layer {i} K cosine {k_cos:.4f} too low"
        assert v_cos > 0.980, f"Layer {i} V cosine {v_cos:.4f} too low"


def _strip_comments(src: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in src.splitlines())


def test_bugs_2_3_4_6_static_hotpath_invariants() -> None:
    """Verify Bugs #2, #3, #4, #6 are structurally eliminated from `vllm_connector.py` hot paths."""
    load_src = _strip_comments(inspect.getsource(KVHawkVLLMConnectorV1._start_paged_load_kv))
    save_src = _strip_comments(inspect.getsource(KVHawkVLLMConnectorV1._save_paged_kv_layer))
    wait_save_src = _strip_comments(inspect.getsource(KVHawkVLLMConnectorV1.wait_for_save))
    stage_src = _strip_comments(inspect.getsource(KVHawkVLLMConnectorV1._stage_and_load_layer))

    # Bug #4: No blanket `cur_stream.wait_stream` barrier in _start_paged_load_kv
    assert "cur_stream.wait_stream(" not in load_src
    assert "_layer_ready_events" in load_src

    # Bug #5: No `_flush_telemetry()` in _start_paged_load_kv or wait_for_save
    assert "_flush_telemetry(" not in load_src
    assert "_flush_telemetry(" not in wait_save_src

    # Bug #3: No raw `torch.empty(` inside _start_paged_load_kv (must use pooled `_get_dev_scratch_slab`)
    assert "torch.empty(" not in load_src
    assert "_get_dev_scratch_slab(" in load_src

    # Bug #2: No `non_blocking=False` D2H stalls in _save_paged_kv_layer; no unpinned `h_packed.index_select` in load
    assert "non_blocking=False" not in save_src
    assert "h_packed.index_select(" not in load_src
    assert "_acquire_host_gather_slot(" in load_src

    # Bug #6: No per-sink `pin_memory=True` allocation inside _save_paged_kv_layer (must use `_alloc_host_sink_slot`)
    assert "pin_memory=True" not in save_src
    assert "_alloc_host_sink_slot(" in save_src

    # Bug #1: No unpinned `bytearray(payload` dead-copy in _stage_and_load_layer
    assert "bytearray(payload" not in stage_src
    assert "acquire_slot(" in stage_src


@pytest.mark.parametrize("bits,use_hadamard,min_cos", [(4, False, 0.980), (4, True, 0.992), (3, True, 0.965)])
def test_live_kvh027_attention_cpu_parity_and_zero_realloc(
    bits: int,
    use_hadamard: bool,
    min_cos: float,
) -> None:
    """Verify `KVH027LayerKVBuffer`, `KVH027DynamicCache`, and `KVH027LiveAttentionDispatcher` on CPU."""
    rng = np.random.default_rng(2026)
    b, h_q, h_kv, s_prefill, d = 1, 8, 2, 256, 128
    cfg = KVH027AttentionConfig(bits=bits, use_hadamard=use_hadamard, min_decode_seq_len=64, max_seq_len=512)
    cache = KVH027DynamicCache(config=cfg)
    disp = KVH027LiveAttentionDispatcher(config=cfg)

    k_pre = rng.standard_normal((b, h_kv, s_prefill, d)).astype(np.float32)
    v_pre = rng.standard_normal((b, h_kv, s_prefill, d)).astype(np.float32)
    # Inject synthetic channel outlier to verify Hadamard rotation resilience
    k_pre[:, :, :, 5] *= 8.0

    # Prefill ingest
    k_out, v_out = cache.update(k_pre, v_pre, layer_idx=0)
    assert k_out.shape == k_pre.shape
    buf = cache.get_layer_buffer(0)
    assert buf is not None
    assert buf.seq_len == s_prefill
    assert buf.alloc_count == 1

    # 32 single-token decode appends -> ZERO buffer reallocation!
    k_list = [k_pre]
    v_list = [v_pre]
    for _ in range(32):
        k_tok = rng.standard_normal((b, h_kv, 1, d)).astype(np.float32)
        v_tok = rng.standard_normal((b, h_kv, 1, d)).astype(np.float32)
        k_tok[:, :, :, 5] *= 8.0
        k_list.append(k_tok)
        v_list.append(v_tok)
        cache.update(k_tok, v_tok, layer_idx=0)

    assert buf.seq_len == s_prefill + 32
    assert buf.alloc_count == 1, "Decode token appends must NOT reallocate pre-allocated KVH-027 buffer!"

    # Check exact compression ratio
    ratio = cache.compression_ratio()
    if bits == 4:
        assert abs(ratio - (256.0 / 66.0)) < 0.05  # 3.88x
    else:
        assert abs(ratio - (256.0 / 50.0)) < 0.05  # 5.12x

    # Realistic peaked query (aligned with a subset of cached keys, as in LLM retrieval)
    k_full = np.concatenate(k_list, axis=2)
    v_full = np.concatenate(v_list, axis=2)
    k_rep = np.repeat(k_full, h_q // h_kv, axis=1)
    v_rep = np.repeat(v_full, h_q // h_kv, axis=1)
    q = (0.7 * k_rep[:, :, 42:43, :] + 0.3 * rng.standard_normal((b, h_q, 1, d))).astype(np.float32)

    out_kvh027 = disp.forward_decode(q, buf, layer_idx=0)
    assert out_kvh027.shape == q.shape

    # 1. Exact match against Dequant + SDPA
    k_deq, v_deq = buf.dequantize_bf16()
    k_deq_rep = np.repeat(k_deq, h_q // h_kv, axis=1)
    v_deq_rep = np.repeat(v_deq, h_q // h_kv, axis=1)
    sc_deq = np.einsum("bhqd,bhsd->bhqs", q, k_deq_rep) / np.sqrt(float(d))
    sc_deq -= np.max(sc_deq, axis=-1, keepdims=True)
    pr_deq = np.exp(sc_deq)
    pr_deq /= np.sum(pr_deq, axis=-1, keepdims=True)
    out_deq = np.einsum("bhqs,bhsd->bhqd", pr_deq, v_deq_rep)
    cos_deq = float(
        np.sum(out_kvh027 * out_deq) / (np.linalg.norm(out_kvh027) * np.linalg.norm(out_deq) + 1e-12)
    )
    assert cos_deq > 0.999999, f"Expected exact match vs Dequant+SDPA, got {cos_deq:.8f}"

    # 2. High fidelity against full FP32 reference SDPA
    scores = np.einsum("bhqd,bhsd->bhqs", q, k_rep) / np.sqrt(float(d))
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out_ref = np.einsum("bhqs,bhsd->bhqd", probs, v_rep)

    cos = float(
        np.sum(out_kvh027 * out_ref) / (np.linalg.norm(out_kvh027) * np.linalg.norm(out_ref) + 1e-12)
    )
    assert cos >= min_cos, f"bits={bits} hadamard={use_hadamard} cosine={cos:.6f} < {min_cos}"
