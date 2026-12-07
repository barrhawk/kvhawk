"""CPU unit tests for KVHawk v2.3.1 Inverted-Trickshot (0.00 CU).

Verifies:
  1. Exact FP16 byte budgets (`E2B < 9.0 MB`, `E4B < 14.5 MB`, ~65% K / ~35% V,
     bottleneck concentration on `E2B L14` and `E4B L23`, 0 active parametrizations).
  2. Shapes, gradient flow (BF16 + 3-bit STE QAT), and FP16 export/load parity.
  3. `CrossBandMLPSpokeConfig.from_dict` -> `CrossBandResidualMLPSpoke` dispatch
     for immutable `eval_kvlight_strict.py` compatibility.
  4. `evaluate_stage0_gate` PASS and FAIL auto-gate behavior.
  5. `benchmarks/v231/train_v231_inverted_trickshot.py --synthetic-dry-run`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _cand in (_SRC_DIR, _REPO_ROOT):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke
from kvhawk.light.trickshot import (
    E2B_TRICKSHOT_MAX_BYTES,
    E4B_TRICKSHOT_MAX_BYTES,
    InvertedTrickshotKVKeySpoke,
    InvertedTrickshotKVReadHead,
    InvertedTrickshotSpokeConfig,
    bake_cayley_for_export,
    cave_value_loss,
    count_active_parametrizations,
)


def _layer_param_bytes(mod: torch.nn.Module) -> int:
    return sum(int(p.numel()) * 2 for p in mod.parameters())


def test_inverted_trickshot_exact_fp16_budgets_and_asymmetry() -> None:
    cfg2 = InvertedTrickshotSpokeConfig.e2b_default()
    cfg4 = InvertedTrickshotSpokeConfig.e4b_hub3_default()
    spoke2 = InvertedTrickshotKVKeySpoke(cfg2)
    spoke4 = InvertedTrickshotKVKeySpoke(cfg4)

    bake_cayley_for_export(spoke2)
    bake_cayley_for_export(spoke4)
    assert count_active_parametrizations(spoke2) == 0
    assert count_active_parametrizations(spoke4) == 0

    audit2 = spoke2.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    audit4 = spoke4.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert audit2["within_budget"] and audit2["fp16_bytes"] < E2B_TRICKSHOT_MAX_BYTES
    assert audit4["within_budget"] and audit4["fp16_bytes"] < E4B_TRICKSHOT_MAX_BYTES
    assert 0.62 <= audit2["k_fraction"] <= 0.68, f"E2B k_fraction={audit2['k_fraction']}"
    assert 0.32 <= audit2["v_fraction"] <= 0.38, f"E2B v_fraction={audit2['v_fraction']}"
    assert 0.62 <= audit4["k_fraction"] <= 0.68, f"E4B k_fraction={audit4['k_fraction']}"
    assert 0.32 <= audit4["v_fraction"] <= 0.38, f"E4B v_fraction={audit4['v_fraction']}"

    # Bottleneck concentration: E2B L14 > L4/L9 and E4B L23 > L5/L11/L17
    assert _layer_param_bytes(spoke2.read_heads["14"]) > 2.5 * _layer_param_bytes(spoke2.read_heads["4"])
    assert _layer_param_bytes(spoke4.read_heads["23"]) > 2.5 * _layer_param_bytes(spoke4.read_heads["5"])
    assert spoke2.read_heads["4"].v_net is None
    assert spoke2.read_heads["14"].v_net is not None
    assert spoke4.read_heads["5"].v_net is None
    assert spoke4.read_heads["23"].v_net is not None


def test_inverted_trickshot_shapes_gradients_and_dispatch() -> None:
    torch.manual_seed(231)
    head = InvertedTrickshotKVReadHead(
        d_hub=32, n_bands=3, n_kv=2, d_k=16, d_v=16, k_hidden=32, k_skip_rank=8, v_hidden=24, v_skip_rank=8
    )
    zk = [torch.randn(6, 32), torch.randn(6, 32), torch.randn(6, 32)]
    zv = [torch.randn(6, 32), torch.randn(6, 32), torch.randn(6, 32)]
    kh, vh = head(zk, zv)
    assert kh.shape == (6, 2, 16) and vh.shape == (6, 2, 16)

    zk_b = torch.randn(2, 6, 3, 32)
    kh_b, vh_b = head(zk_b)
    assert kh_b.shape == (2, 6, 2, 16) and vh_b.shape == (2, 6, 2, 16)

    cfg = InvertedTrickshotSpokeConfig(
        model_id="synthetic-v231",
        global_layer_indices=(0, 1, 2),
        bottleneck_layers=(2,),
        band_to_write_layer={0: 0, 1: 1, 2: 2},
        layer_to_read_band={0: 0, 1: 1, 2: 2},
        num_kv_heads=2,
        head_dim_k=16,
        head_dim_v=16,
        canonical_num_heads=4,
        canonical_head_dim=8,
        write_k_hidden=24,
        write_k_skip_rank=8,
        write_v_hidden=16,
        write_v_skip_rank=8,
        read_k_hidden_bottleneck=32,
        read_k_skip_rank_bottleneck=8,
        read_k_hidden_early=16,
        read_k_skip_rank_early=8,
        read_v_hidden_bottleneck=24,
        read_v_skip_rank_bottleneck=8,
        read_v_hidden_early=0,
        read_v_skip_rank_early=8,
    )
    spoke = InvertedTrickshotKVKeySpoke(cfg)
    native = {l: (torch.randn(8, 2, 16), torch.randn(8, 2, 16)) for l in (0, 1, 2)}
    can = spoke.write_to_canonical(native, quantize_3bit_ste=True)
    rec = spoke.read_from_canonical(can)
    gram = torch.eye(16).unsqueeze(0).repeat(2, 1, 1)
    loss = (1.0 - torch.nn.functional.cosine_similarity(rec[2][0], native[2][0], dim=-1)).mean() + cave_value_loss(
        rec[2][1], native[2][1], gram
    )
    loss.backward()
    assert all(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in spoke.write_parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in spoke.read_parameters())

    # Dispatch compatibility with eval_kvlight_strict.py
    payload = spoke.export_fp16_state_dict()
    assert payload["schema"] == "kvhawk.kvkey_inverted_trickshot/v1.0"
    dispatched_cfg = CrossBandMLPSpokeConfig.from_dict(payload["config"])
    assert isinstance(dispatched_cfg, InvertedTrickshotSpokeConfig)
    dispatched_spoke = CrossBandResidualMLPSpoke(dispatched_cfg)
    dispatched_spoke.load_fp16_state_dict(payload)
    assert count_active_parametrizations(dispatched_spoke) == 0


def test_stage0_auto_gate_pass_and_fail() -> None:
    from benchmarks.v231.train_v231_inverted_trickshot import InvertedTrickshotTrainConfig, evaluate_stage0_gate

    cfg = InvertedTrickshotTrainConfig()
    e2b_cfg = InvertedTrickshotSpokeConfig(
        model_id="e2b-s",
        global_layer_indices=(4, 9, 14),
        bottleneck_layers=(14,),
        band_to_write_layer={0: 4, 1: 9, 2: 14},
        layer_to_read_band={4: 0, 9: 1, 14: 2},
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
        canonical_num_heads=4,
        canonical_head_dim=4,
        write_k_hidden=16,
        write_k_skip_rank=8,
        write_v_hidden=12,
        write_v_skip_rank=4,
        read_k_hidden_bottleneck=16,
        read_k_skip_rank_bottleneck=8,
        read_k_hidden_early=8,
        read_k_skip_rank_early=4,
        read_v_hidden_bottleneck=12,
        read_v_skip_rank_bottleneck=4,
        read_v_hidden_early=0,
        read_v_skip_rank_early=4,
    )
    e4b_cfg = InvertedTrickshotSpokeConfig(
        model_id="e4b-s",
        global_layer_indices=(5, 11, 17, 23),
        bottleneck_layers=(23,),
        band_to_write_layer={0: 5, 1: 17, 2: 23},
        layer_to_read_band={5: 0, 11: 1, 17: 1, 23: 2},
        num_kv_heads=2,
        head_dim_k=16,
        head_dim_v=16,
        canonical_num_heads=4,
        canonical_head_dim=4,
        write_k_hidden=16,
        write_k_skip_rank=8,
        write_v_hidden=12,
        write_v_skip_rank=4,
        read_k_hidden_bottleneck=16,
        read_k_skip_rank_bottleneck=8,
        read_k_hidden_early=8,
        read_k_skip_rank_early=4,
        read_v_hidden_bottleneck=12,
        read_v_skip_rank_bottleneck=4,
        read_v_hidden_early=0,
        read_v_skip_rank_early=4,
    )
    s2 = InvertedTrickshotKVKeySpoke(e2b_cfg)
    s4 = InvertedTrickshotKVKeySpoke(e4b_cfg)
    rng = np.random.default_rng(7)
    e2b_val = [{l: (rng.standard_normal((8, 1, 16)).astype(np.float32), rng.standard_normal((8, 1, 16)).astype(np.float32)) for l in (4, 9, 14)}]
    e4b_val = [{l: (rng.standard_normal((8, 2, 16)).astype(np.float32), rng.standard_normal((8, 2, 16)).astype(np.float32)) for l in (5, 11, 17, 23)}]
    g2 = {l: torch.eye(16).unsqueeze(0) for l in (4, 9, 14)}
    g4 = {l: torch.eye(16).unsqueeze(0).repeat(2, 1, 1) for l in (5, 11, 17, 23)}

    # Untrained random spokes must trigger Stage-0 auto-gate STOP
    fail_res = evaluate_stage0_gate(
        e2b_spoke=s2,
        e4b_spoke=s4,
        e2b_val_samples=e2b_val,
        e4b_val_samples=e4b_val,
        e2b_gram_gpu=g2,
        e4b_gram_gpu=g4,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert fail_res["auto_gate_passed"] is False
    assert fail_res["stop_reason"] is not None

    # Exact oracle stub returning target native KV must PASS Stage-0 auto-gate
    class _OracleSpoke:
        def __init__(self, spoke, target_map):
            self.config = spoke.config
            self._t = target_map

        def eval(self):
            return self

        def train(self):
            return self

        def write_to_canonical(self, d, quantize_3bit_ste=False):
            return {0: (None, None)}

        def read_from_canonical(self, c):
            return {l: (torch.from_numpy(self._t[l][0]), torch.from_numpy(self._t[l][1])) for l in self.config.global_layer_indices}

    pass_res = evaluate_stage0_gate(
        e2b_spoke=_OracleSpoke(s2, e2b_val[0]),
        e4b_spoke=_OracleSpoke(s4, e4b_val[0]),
        e2b_val_samples=e2b_val,
        e4b_val_samples=e4b_val,
        e2b_gram_gpu=g2,
        e4b_gram_gpu=g4,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert pass_res["auto_gate_passed"] is True
    assert pass_res["stop_reason"] is None


def test_train_v231_synthetic_dry_run(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{_SRC_DIR}:{_REPO_ROOT}"
    out_json = tmp_path / "v231_dryrun.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v231" / "train_v231_inverted_trickshot.py"),
            "--synthetic-dry-run",
            "--output-json",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["spokes"]["e2b_audit"]["within_budget"] is True
    assert rep["spokes"]["e4b_audit"]["within_budget"] is True
    assert rep["spokes"]["e2b_saved_bytes"] < E2B_TRICKSHOT_MAX_BYTES
    assert rep["spokes"]["e4b_saved_bytes"] < E4B_TRICKSHOT_MAX_BYTES
    assert rep["bos_intact_pct_delta_gt_1"] == 50.0
    assert "E2B->Hub->E2B" in rep["step0_floors"]["frozen_hub_gcca_roundtrip_floor"]
    assert "E4B->Hub->E4B" in rep["step0_floors"]["frozen_hub_gcca_roundtrip_floor"]
    assert rep["step0_floors"]["hub_mode"] == "svd_unwhitened"


def test_unwhitened_svd_hub_preserves_variance_and_full_rank_write_k() -> None:
    from benchmarks.v231.train_v231_inverted_trickshot import (
        compute_step0_hub_roundtrip_floors,
        fit_unwhitened_svd_hub_bands,
        initialize_spokes_from_svd_hub,
    )

    rng = np.random.default_rng(232)
    # Anisotropic E4B activations with strong decaying singular spectrum
    n_tok = 600
    z_latent = rng.standard_normal((n_tok, 64)).astype(np.float64)
    scale_vec = np.exp(-np.linspace(0.0, 3.0, 64))
    z_latent = z_latent * scale_vec[None, :]
    q_proj, _ = np.linalg.qr(rng.standard_normal((1024, 64)))
    e4b_k_arr = (z_latent @ q_proj.T + 0.01 * rng.standard_normal((n_tok, 1024))).astype(np.float32)

    q_proj2, _ = np.linalg.qr(rng.standard_normal((512, 64)))
    e2b_k_arr = (z_latent @ q_proj2.T + 0.01 * rng.standard_normal((n_tok, 512))).astype(np.float32)

    e4b_cal_k = {5: e4b_k_arr.reshape(n_tok, 2, 512), 11: e4b_k_arr.reshape(n_tok, 2, 512), 17: e4b_k_arr.reshape(n_tok, 2, 512), 23: e4b_k_arr.reshape(n_tok, 2, 512)}
    e4b_cal_v = {l: e4b_cal_k[l].copy() for l in e4b_cal_k}
    e2b_cal_k = {4: e2b_k_arr.reshape(n_tok, 1, 512), 9: e2b_k_arr.reshape(n_tok, 1, 512), 14: e2b_k_arr.reshape(n_tok, 1, 512)}
    e2b_cal_v = {l: e2b_cal_k[l].copy() for l in e2b_cal_k}

    bands = fit_unwhitened_svd_hub_bands(
        e4b_cal_k=e4b_cal_k,
        e4b_band_map={0: 5, 1: 17, 2: 23},
        max_svd_tokens=n_tok,
        max_save_tokens=n_tok,
    )
    for b_idx in (0, 1, 2):
        info = bands[b_idx]
        assert info["effective_rank"] == 512
        h = np.asarray(info["canonical_latents"], dtype=np.float64).reshape(n_tok, 512)
        s = np.asarray(info["singular_values"], dtype=np.float64)
        emp_var = np.mean(h ** 2, axis=0)
        exp_var = (s ** 2) / float(n_tok)
        assert np.allclose(emp_var, exp_var, rtol=1e-4, atol=1e-6)
        assert np.isclose(emp_var[0] / emp_var[10], (s[0] / s[10]) ** 2, rtol=1e-4)

    e2b_spoke = InvertedTrickshotKVKeySpoke(InvertedTrickshotSpokeConfig.e2b_default())
    e4b_spoke = InvertedTrickshotKVKeySpoke(InvertedTrickshotSpokeConfig.e4b_hub3_default())
    assert e2b_spoke.write_k["0"].skip_full is not None and e2b_spoke.write_k["0"].skip_down is None
    assert e4b_spoke.write_k["0"].skip_full is not None and e4b_spoke.write_k["0"].skip_down is None
    assert e2b_spoke.read_heads["14"].k_band_skip is not None
    assert e4b_spoke.read_heads["23"].k_band_skip is not None

    e2b_spoke.init_stats_from_numpy(e2b_cal_k, e2b_cal_v)
    e4b_spoke.init_stats_from_numpy(e4b_cal_k, e4b_cal_v)
    initialize_spokes_from_svd_hub(
        e4b_spoke=e4b_spoke,
        e2b_spoke=e2b_spoke,
        e4b_cal_k_tr=e4b_cal_k,
        e2b_cal_k_tr=e2b_cal_k,
        frozen_hub_bands=bands,
    )

    e2b_val = [{l: (e2b_cal_k[l][:32], e2b_cal_v[l][:32]) for l in (4, 9, 14)}]
    e4b_val = [{l: (e4b_cal_k[l][:32], e4b_cal_v[l][:32]) for l in (5, 11, 17, 23)}]
    floors = compute_step0_hub_roundtrip_floors(
        e2b_cal_k_tr=e2b_cal_k,
        e2b_cal_k_val={l: e2b_cal_k[l][:32] for l in (4, 9, 14)},
        e4b_cal_k_tr=e4b_cal_k,
        e4b_cal_k_val={l: e4b_cal_k[l][:32] for l in (5, 11, 17, 23)},
        frozen_hub_bands=bands,
        e2b_band_map={0: 4, 1: 9, 2: 14},
        e4b_band_map={0: 5, 1: 17, 2: 23},
        e2b_spoke=e2b_spoke,
        e4b_spoke=e4b_spoke,
        e2b_val_samples=e2b_val,
        e4b_val_samples=e4b_val,
        device=torch.device("cpu"),
        hub_mode="svd_unwhitened",
    )
    for l_str, stats in floors["frozen_hub_gcca_roundtrip_floor"]["E4B->Hub->E4B"].items():
        assert stats["theta_eff_deg"] <= 5.0, f"Layer {l_str} SVD floor too high: {stats}"
    for l_str, stats in floors["step0_spoke_roundtrip"]["E4B->Spoke->E4B"].items():
        assert stats["theta_eff_deg"] <= 5.0, f"Layer {l_str} spoke Step-0 roundtrip too high: {stats}"


def test_v233_causal_conv_zero_init_causality_grads_and_budget(tmp_path: Path) -> None:
    torch.manual_seed(233)
    # 1. Zero-init identity at Step 0 (max_abs_diff == 0.0 vs k_causal_conv_kernel=0)
    head_pw = InvertedTrickshotKVReadHead(
        d_hub=32,
        n_bands=3,
        n_kv=2,
        d_k=16,
        d_v=16,
        k_hidden=32,
        k_skip_rank=8,
        v_hidden=24,
        v_skip_rank=8,
        k_causal_conv_kernel=0,
    )
    head_conv = InvertedTrickshotKVReadHead(
        d_hub=32,
        n_bands=3,
        n_kv=2,
        d_k=16,
        d_v=16,
        k_hidden=32,
        k_skip_rank=8,
        v_hidden=24,
        v_skip_rank=8,
        k_causal_conv_kernel=5,
    )
    assert head_conv.dw_conv is not None
    assert head_conv.dw_conv.bias is None
    assert float(head_conv.dw_conv.weight.abs().max().item()) == 0.0
    head_conv.load_state_dict(head_pw.state_dict(), strict=False)

    zk_b = torch.randn(2, 12, 3, 32)
    zv_b = torch.randn(2, 12, 3, 32)
    k0, v0 = head_pw(zk_b, zv_b)
    k1, v1 = head_conv(zk_b, zv_b)
    assert float((k1 - k0).abs().max().item()) == 0.0
    assert float((v1 - v0).abs().max().item()) == 0.0

    # 2. Strict causality proof with non-zero conv weights:
    #    Mutating input token t+1 must produce max_abs_diff == 0.0 on output token t (and <= t).
    with torch.no_grad():
        head_conv.dw_conv.weight.normal_(std=0.25)
    zk_orig = torch.randn(1, 16, 3, 32)
    k_orig, _ = head_conv(zk_orig)
    for t_cut in (0, 3, 7, 14):
        zk_mut = zk_orig.clone()
        zk_mut[:, t_cut + 1 :, :, :] = zk_mut[:, t_cut + 1 :, :, :] + 10.0 * torch.randn_like(
            zk_mut[:, t_cut + 1 :, :, :]
        )
        k_mut, _ = head_conv(zk_mut)
        prefix_diff = float((k_mut[:, : t_cut + 1] - k_orig[:, : t_cut + 1]).abs().max().item())
        assert prefix_diff == 0.0, f"Causality violated at t={t_cut}: max_abs_diff={prefix_diff}"
    # Mutating token t-1 must affect token t (proving conv kernel is active)
    zk_past = zk_orig.clone()
    zk_past[:, 3, :, :] += 5.0
    k_past, _ = head_conv(zk_past)
    assert float((k_past[:, 4] - k_orig[:, 4]).abs().max().item()) > 1e-3

    # 3. Non-zero gradient flow into dw_conv.weight
    head_grad = InvertedTrickshotKVReadHead(
        d_hub=32,
        n_bands=3,
        n_kv=2,
        d_k=16,
        d_v=16,
        k_hidden=32,
        k_skip_rank=8,
        v_hidden=24,
        v_skip_rank=8,
        k_causal_conv_kernel=5,
    )
    k_pred, _ = head_grad(zk_orig)
    loss = (k_pred - torch.randn_like(k_pred)).pow(2).mean()
    loss.backward()
    assert head_grad.dw_conv.weight.grad is not None
    assert float(head_grad.dw_conv.weight.grad.abs().sum().item()) > 0.0

    # 4. Full E2B & E4B FP16 budgets + CrossBandResidualMLPSpoke dispatch parity
    cfg2 = InvertedTrickshotSpokeConfig.e2b_default(k_causal_conv_kernel=5)
    cfg4 = InvertedTrickshotSpokeConfig.e4b_hub3_default(k_causal_conv_kernel=5)
    spoke2 = InvertedTrickshotKVKeySpoke(cfg2)
    spoke4 = InvertedTrickshotKVKeySpoke(cfg4)
    bake_cayley_for_export(spoke2)
    bake_cayley_for_export(spoke4)
    assert count_active_parametrizations(spoke2) == 0
    assert count_active_parametrizations(spoke4) == 0

    audit2 = spoke2.audit_budget(E2B_TRICKSHOT_MAX_BYTES)
    audit4 = spoke4.audit_budget(E4B_TRICKSHOT_MAX_BYTES)
    assert audit2["within_budget"] and audit2["fp16_bytes"] < E2B_TRICKSHOT_MAX_BYTES
    assert audit4["within_budget"] and audit4["fp16_bytes"] < E4B_TRICKSHOT_MAX_BYTES
    assert 0.62 <= audit2["k_fraction"] <= 0.68
    assert 0.62 <= audit4["k_fraction"] <= 0.68

    p2 = tmp_path / "v233_e2b.pt"
    p4 = tmp_path / "v233_e4b.pt"
    pay2 = spoke2.export_fp16_state_dict()
    pay4 = spoke4.export_fp16_state_dict()
    torch.save(pay2, p2)
    torch.save(pay4, p4)
    assert p2.stat().st_size < E2B_TRICKSHOT_MAX_BYTES
    assert p4.stat().st_size < E4B_TRICKSHOT_MAX_BYTES

    re_cfg2 = CrossBandMLPSpokeConfig.from_dict(pay2["config"])
    assert isinstance(re_cfg2, InvertedTrickshotSpokeConfig) and re_cfg2.k_causal_conv_kernel == 5
    re_spoke2 = CrossBandResidualMLPSpoke(re_cfg2)
    re_spoke2.load_fp16_state_dict(pay2)
    assert re_spoke2.read_heads["14"].dw_conv is not None

    # 5. CrossBandMLPSpokeConfig direct causal conv wiring
    cb_cfg = CrossBandMLPSpokeConfig(
        model_id="cb-conv-test",
        global_layer_indices=(0, 1),
        band_to_write_layer={0: 0, 1: 1},
        layer_to_read_band={0: 0, 1: 1},
        num_kv_heads=1,
        head_dim=16,
        hidden_dim=24,
        skip_rank=8,
        canonical_num_heads=4,
        canonical_head_dim=4,
        mix_rank=8,
        cross_kv_mix_rank=4,
        k_causal_conv_kernel=5,
    )
    cb_spoke = CrossBandResidualMLPSpoke(cb_cfg)
    assert cb_spoke.dw_conv is not None
    assert float(cb_spoke.dw_conv["0"].weight.abs().max().item()) == 0.0
    cb_in = {0: (torch.randn(10, 1, 16), torch.randn(10, 1, 16)), 1: (torch.randn(10, 1, 16), torch.randn(10, 1, 16))}
    cb_rec = cb_spoke.read_from_canonical(cb_spoke.write_to_canonical(cb_in))
    cb_loss = cb_rec[1][0].pow(2).mean()
    cb_loss.backward()
    assert cb_spoke.dw_conv["1"].weight.grad is not None
    assert float(cb_spoke.dw_conv["1"].weight.grad.abs().sum().item()) > 0.0


def test_train_v233_synthetic_dry_run_k_causal_conv_5(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{_SRC_DIR}:{_REPO_ROOT}"
    out_json = tmp_path / "v233_dryrun.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v231" / "train_v231_inverted_trickshot.py"),
            "--synthetic-dry-run",
            "--k-causal-conv",
            "5",
            "--output-json",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["k_causal_conv_kernel"] == 5
    assert rep["spokes"]["e2b_saved_bytes"] < E2B_TRICKSHOT_MAX_BYTES
    assert rep["spokes"]["e4b_saved_bytes"] < E4B_TRICKSHOT_MAX_BYTES


def test_train_v234_resume_stage1_only_synthetic_dry_run(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{_SRC_DIR}:{_REPO_ROOT}"
    out_json = tmp_path / "v234_dryrun.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "benchmarks" / "v231" / "train_v231_inverted_trickshot.py"),
            "--resume-stage1-only",
            "--synthetic-dry-run",
            "--output-json",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["resume_stage1_only"] is True
    assert rep["stage0"] is None
    assert rep["k_causal_conv_kernel"] == 0
    assert "e2b" in rep["guard_a_bf16_checkpoints"] and "e4b" in rep["guard_a_bf16_checkpoints"]
    assert rep["guard_a_bf16_checkpoints"]["e2b"]["saved_bytes"] < E2B_TRICKSHOT_MAX_BYTES
    assert rep["guard_a_bf16_checkpoints"]["e4b"]["saved_bytes"] < E4B_TRICKSHOT_MAX_BYTES
    traj = rep["guard_b_trajectory"]
    assert [p["step"] for p in traj] == [0, 3, 6, 10]
    assert [p["quantize_3bit_ste"] for p in traj] == [False, False, False, True]
    for p in traj:
        assert "key_routing_kl" in p["heldout_probe"]["mean"]
        assert "E4B->E2B" in p["heldout_theta_eff"] and "E2B->E4B" in p["heldout_theta_eff"]

