"""KVHawk v2.2.8 — CPU Verification Suite for Immutable Strict Evaluator & Task-Blind Trainer (`0.00 CU`)."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.v228 import eval_kvlight_strict as strict_eval
from benchmarks.v228 import train_v226_clean_taskblind as trainer
from kvhawk.light import CANONICAL_HEAD_DIM, CANONICAL_NUM_HEADS, Utf8SpanLattice


# ---------------------------------------------------------------------------
# 1. Lock 2: Hard Zero-Prefix-Leakage & Ephemeral Local State Assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm_name",
    ["mounted", "seam_only", "wrong_cartridge", "random_or_shuffled_spoke", "counterfactual_nonce_swap"],
)
def test_zero_prefix_leakage_guard_passes_clean_and_catches_leak(arm_name: str) -> None:
    class _DummyModel:
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return input_ids

    model = _DummyModel()
    seam_tokens = 48
    query_tokens = 16

    # Clean forward (<= seam_tokens + query_tokens) passes on all mounted arms
    with strict_eval.ZeroPrefixLeakageGuard(
        model, seam_tokens=seam_tokens, query_tokens=query_tokens, arm_name=arm_name
    ) as guard:
        _ = model.forward(input_ids=torch.zeros((1, seam_tokens), dtype=torch.long))
        _ = model.forward(input_ids=torch.zeros((1, query_tokens), dtype=torch.long))
        assert guard.call_count == 2

    # Prefix leakage (> seam_tokens + query_tokens) MUST raise AssertionError
    with strict_eval.ZeroPrefixLeakageGuard(
        model, seam_tokens=seam_tokens, query_tokens=query_tokens, arm_name=arm_name
    ):
        with pytest.raises(AssertionError, match="LOCK 2 VIOLATION"):
            model.forward(input_ids=torch.zeros((1, seam_tokens + query_tokens + 1), dtype=torch.long))


def test_ephemeral_local_states_clean_swa_and_deltanet() -> None:
    # Clean zero-init Gemma-4 SWA + Qwen4 DeltaNet passes
    strict_eval.assert_ephemeral_local_states_clean(
        seam_tokens=48,
        swa_layer_states={0: (np.zeros((1, 2, 0, 64)), np.zeros((1, 2, 0, 64)))},
        deltanet_states={1: np.zeros((1, 4, 8, 8))},
        deltanet_provenance={"state_source": "zero_init"},
        require_zero_initial=True,
    )

    # Clean post-seam SWA (<= 48) and reconstructed DeltaNet from .kvlight bytes + seam passes
    strict_eval.assert_ephemeral_local_states_clean(
        seam_tokens=48,
        swa_layer_states={0: (np.ones((1, 2, 48, 64)), np.ones((1, 2, 48, 64)))},
        deltanet_states={1: np.ones((1, 4, 8, 8))},
        deltanet_provenance={
            "state_source": "reconstructed_from_kvlight_and_seam",
            "kvlight_bytes_only": True,
            "prefix_tokens_touched": 0,
            "tokens_processed": 48,
        },
        require_zero_initial=False,
    )

    # Dirty SWA holding prefix (> seam_tokens) fails
    with pytest.raises(AssertionError, match="LOCK 2 VIOLATION"):
        strict_eval.assert_ephemeral_local_states_clean(
            seam_tokens=48,
            swa_layer_states={0: (np.ones((1, 2, 128, 64)), np.ones((1, 2, 128, 64)))},
        )

    # Non-zero DeltaNet claiming zero_init fails
    with pytest.raises(AssertionError, match="LOCK 2 VIOLATION"):
        strict_eval.assert_ephemeral_local_states_clean(
            seam_tokens=48,
            deltanet_states={1: np.ones((1, 4, 8, 8))},
            deltanet_provenance={"state_source": "zero_init"},
        )


# ---------------------------------------------------------------------------
# 2. Automatic Soft-Prompt Overfit Disqualifier
# ---------------------------------------------------------------------------


def test_soft_prompt_overfit_disqualifier() -> None:
    # Synthetic v2.2.6-style overfit: lower answer NLL than oracle, but worse full-seq KL
    fail_res = strict_eval.check_soft_prompt_overfit(
        mean_answer_nll=0.18,
        native_oracle_nll=0.35,
        full_seq_kl_vs_oracle=1.95,
        baseline_full_seq_kl=1.20,
    )
    assert fail_res["status"] == "FAIL"
    assert fail_res["disqualified"] is True
    assert fail_res["reason"] == "Soft-Prompt Overfit"

    # Healthy alignment: answer NLL >= oracle NLL and full-seq KL improves over baseline
    pass_res = strict_eval.check_soft_prompt_overfit(
        mean_answer_nll=0.42,
        native_oracle_nll=0.35,
        full_seq_kl_vs_oracle=0.25,
        baseline_full_seq_kl=1.20,
    )
    assert pass_res["status"] == "PASS"
    assert pass_res["disqualified"] is False
    assert pass_res["reason"] == "OK"


# ---------------------------------------------------------------------------
# 3. Counterfactual Nonce Swap (Deterministic Nonces + ValueError <-> RuntimeError)
# ---------------------------------------------------------------------------


def test_counterfactual_nonce_swap_deterministic_and_valid_ast() -> None:
    src = """\
TIMEOUT_MS = 4500

def validate_epoch(epoch_id: int) -> int:
    if epoch_id < 0:
        raise ValueError("bad epoch")
    if epoch_id > TIMEOUT_MS:
        raise RuntimeError("timeout")
    return epoch_id + 1
"""
    q1 = "What exception does validate_epoch raise when epoch_id < 0?"
    a1 = "ValueError"
    mut_s1, mut_q1, mut_a1, map1 = strict_eval.apply_counterfactual_nonce_swap(src, q1, a1, seed=228)
    mut_s2, mut_q2, mut_a2, map2 = strict_eval.apply_counterfactual_nonce_swap(src, q1, a1, seed=228)

    assert mut_s1 == mut_s2
    assert mut_q1 == mut_q2
    assert mut_a1 == "RuntimeError"
    assert mut_a2 == "RuntimeError"
    assert map1 == map2
    assert "validate_epoch" not in mut_s1
    assert "TIMEOUT_MS" not in mut_s1
    assert map1["validate_epoch"].startswith("kvh_")
    assert map1["TIMEOUT_MS"].startswith("kvh_")
    # Verify swapped exceptions both ways without double-swapping
    assert 'raise RuntimeError("bad epoch")' in mut_s1
    assert 'raise ValueError("timeout")' in mut_s1
    ast.parse(mut_s1)


# ---------------------------------------------------------------------------
# 4. Lock 3: Cross-Repo Disjointness Guard
# ---------------------------------------------------------------------------


def test_cross_repo_disjointness_guard_rejects_kvhawk_and_builds_corpus() -> None:
    with pytest.raises(AssertionError, match="LOCK 3 VIOLATION"):
        trainer.assert_disjoint_path(Path(__file__).resolve().parents[1] / "src" / "kvhawk" / "light" / "spec.py")

    with pytest.raises(AssertionError, match="LOCK 3 VIOLATION"):
        trainer.collect_taskblind_corpus_sources(extra_paths=[Path("/tmp/kvhawk_leak.py")])

    sources = trainer.collect_taskblind_corpus_sources()
    assert len(sources) > 50
    for p in sources:
        assert "kvhawk" not in str(p).lower()


# ---------------------------------------------------------------------------
# 5. Norm-Aware (O, K, V) Loss Penalizes Scale Drift Even When Cosine == 1.0
# ---------------------------------------------------------------------------


def test_norm_aware_okv_loss_penalizes_scale_drift_at_unit_cosine() -> None:
    torch.manual_seed(228)
    target_o = torch.randn(16, 64)
    target_k = torch.randn(32, 4, 128)
    target_v = torch.randn(32, 4, 128)

    # Exact match -> near-zero loss
    exact_loss = trainer.compute_norm_aware_okv_loss(
        pred_o=target_o.clone(),
        target_o=target_o,
        pred_k=target_k.clone(),
        target_k=target_k,
        pred_v=target_v.clone(),
        target_v=target_v,
    )
    assert float(exact_loss["total_loss"].item()) < 1e-5

    # Collinear 5x scale drift: cosine == 1.0 everywhere, yet relative-L2 & log-norm MUST spike!
    scale = 5.0
    drift_loss = trainer.compute_norm_aware_okv_loss(
        pred_o=target_o * scale,
        target_o=target_o,
        pred_k=target_k * scale,
        target_k=target_k,
        pred_v=target_v * scale,
        target_v=target_v,
    )
    assert float(drift_loss["o_cos_loss"].item()) < 1e-5
    assert float(drift_loss["k_cos_loss"].item()) < 1e-5
    assert float(drift_loss["v_cos_loss"].item()) < 1e-5
    assert float(drift_loss["o_rel_l2"].item()) > 3.5
    assert float(drift_loss["k_rel_l2"].item()) > 3.5
    assert float(drift_loss["v_rel_l2"].item()) > 3.5
    assert float(drift_loss["o_log_norm"].item()) > 2.0
    assert float(drift_loss["total_loss"].item()) > 5.0


# ---------------------------------------------------------------------------
# 6. Lock 4: Wire-Format Guard, Cross-Family Tokenizer Guard & Span Jitter
# ---------------------------------------------------------------------------


def test_wire_format_guard_tokenizer_guard_and_utf8_span_jitter() -> None:
    text = "Verify bridge_epoch 0x9F2A -> status=OK"
    lattice = Utf8SpanLattice(max_chunk_bytes=6)
    spans = lattice.build_spans(text)
    byte_pairs = [(sp.start_byte, sp.end_byte) for sp in spans]
    hub_k = np.random.default_rng(1).standard_normal((3, len(spans), CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32)
    hub_v = np.random.default_rng(2).standard_normal((3, len(spans), CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32)

    pkt = strict_eval.build_strict_wire_packet(byte_pairs, hub_k, hub_v)
    strict_eval.validate_wire_packet(pkt)

    # Injecting source token IDs MUST fail Lock 4 guard
    bad_pkt = dict(pkt)
    bad_pkt["source_token_ids"] = [101, 202, 303]
    with pytest.raises(AssertionError, match="LOCK 4 VIOLATION"):
        strict_eval.validate_wire_packet(bad_pkt)

    # Gemma-4 tokenizer in Qwen4 <-> Inkling mode MUST fail Lock 4 guard
    class _FakeGemma4Tokenizer:
        name_or_path = "google/gemma-4-E2B-it"

    with pytest.raises(AssertionError, match="LOCK 4 VIOLATION"):
        strict_eval.assert_no_gemma4_tokenizer_in_cross_family(
            "qwen4<->inkling",
            loaded_tokenizers=[_FakeGemma4Tokenizer()],
            check_sys_modules=False,
        )

    with strict_eval.cross_family_no_gemma4_tokenizer_guard("qwen4<->inkling"):
        with pytest.raises(AssertionError, match="LOCK 4 VIOLATION"):
            __import__("transformers.models.gemma4.tokenization_gemma4_fast")

    # UTF-8 span-boundary jitter preserves shape and perturbs slots deterministically
    kv_t = torch.arange(len(spans) * 4, dtype=torch.float32).reshape(len(spans), 4)
    jit_t, n_jit = trainer.apply_utf8_span_boundary_jitter(
        kv_t, spans, rng=np.random.default_rng(77), jitter_prob=0.5, max_shift=1
    )
    assert jit_t.shape == kv_t.shape
    assert n_jit > 0
    assert not torch.equal(jit_t, kv_t)


# ---------------------------------------------------------------------------
# 7. End-to-End CPU Synthetic Dry-Runs (0.00 CU)
# ---------------------------------------------------------------------------


def test_eval_and_train_synthetic_dry_runs_pass_end_to_end(tmp_path: Path) -> None:
    import json

    eval_json = tmp_path / "post_train_eval.json"
    eval_md = tmp_path / "post_train_eval.md"
    train_json = tmp_path / "train_dryrun.json"

    train_res = trainer.run_synthetic_dry_run(
        output_json=train_json,
        eval_json=eval_json,
        eval_md=eval_md,
    )
    assert train_res["status"] == "PASS"
    assert train_res["corpus"]["total_tokens"] >= 1_500_000
    assert train_res["loss_config"]["answer_kl_weight"] == 1.0
    assert train_res["loss_end"] < train_res["loss_start"]
    assert train_res["spokes"]["e2b_audit"]["within_budget"] is True
    assert train_res["spokes"]["e4b_audit"]["within_budget"] is True

    eval_res = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_res["status"] == "PASS"
    assert eval_res["schema"] == "kvhawk.eval_kvlight_strict/v2.2.8-rev5"
    assert eval_res["compute_units"] == 0.0
    assert eval_res["task_families"]["track_a_semantic_cf_count"] == 25
    assert eval_res["task_families"]["multiturn_carryover_count"] == 20
    assert "track_separation" in eval_res
    for arm in strict_eval.ALL_CONTROL_ARMS:
        assert arm in eval_res["directions"]["E4B->E2B"]["3bit"]["arms"]
        assert arm in eval_res["directions"]["E2B->E4B"]["3bit"]["arms"]
    assert len(eval_res["context_scaling_latency"]["rows"]) == 3

    # Verify CLI invocation of eval_kvlight_strict.py exit code == 0
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "benchmarks/v228/eval_kvlight_strict.py"), "--synthetic-dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 8. Regression Test #13: Shrinking & Expanding Counterfactual Nonce Swaps (All 6 Arms)
# ---------------------------------------------------------------------------


def test_counterfactual_nonce_swap_shrinking_and_expanding_all_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import re
    from types import SimpleNamespace
    import torch.nn as nn

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v221 import train_eval_kvlight_mlp_spoke as b221
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    # Tiny deterministic tokenizer where `_`-separated identifiers have variable token count:
    # - `super_long_identifier_name_alpha` -> 5 tokens -> `kvh_XXXX` (2 tokens) => SHRINKING
    # - `q` -> 1 token -> `kvh_XXXX` (2 tokens) => EXPANDING
    class _VarLenTok:
        def _split(self, text: str) -> list[str]:
            return re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]", text)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            parts = self._split(text)
            return [max(1, (sum(ord(c) for c in p) % 29) + 1) for p in parts] or [1]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return f"tok_{ids[0]}" if ids else ""

    class _DummyAttn(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

    class _DummyLayer(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.self_attn = _DummyAttn(hidden)

    class _DummyModel(nn.Module):
        def __init__(self, global_layers: tuple[int, ...], hidden: int = 16, vocab: int = 32) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_DummyLayer(hidden) for _ in range(max(global_layers) + 1)])
            self.head = nn.Linear(hidden, vocab, bias=False)
            self.global_layers = global_layers

        def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
            h = self.emb(input_ids % 32)
            for li in self.global_layers:
                h = h + self.layers[li].self_attn.o_proj(h) * 0.1
            return SimpleNamespace(logits=self.head(h), past_key_values=SimpleNamespace(layers=[]))

    tok = _VarLenTok()
    e2b_cfg = CrossBandMLPSpokeConfig(
        model_id="mock-e2b",
        global_layer_indices=(0, 1, 2),
        band_to_write_layer={0: 0, 1: 1, 2: 2},
        layer_to_read_band={0: 0, 1: 1, 2: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    e4b_cfg = CrossBandMLPSpokeConfig(
        model_id="mock-e4b",
        global_layer_indices=(0, 1, 2, 3),
        band_to_write_layer={0: 0, 1: 2, 2: 3},
        layer_to_read_band={0: 0, 1: 1, 2: 1, 3: 2},
        num_kv_heads=2,
        head_dim=512,
    )
    e2b_ckpt = tmp_path / "e2b.pt"
    e4b_ckpt = tmp_path / "e4b.pt"
    torch.save(CrossBandResidualMLPSpoke(e2b_cfg).export_fp16_state_dict(), e2b_ckpt)
    torch.save(CrossBandResidualMLPSpoke(e4b_cfg).export_fp16_state_dict(), e4b_ckpt)

    e2b_m = _DummyModel((0, 1, 2))
    e4b_m = _DummyModel((0, 1, 2, 3))

    def _fake_load(model_id: str, device: torch.device):
        if "E2B" in model_id:
            adapter = SimpleNamespace(plan=SimpleNamespace(physical_layer_indices=(0, 1, 2)))
            return e2b_m, tok, adapter, {"physical_global_layers": [0, 1, 2]}
        adapter = SimpleNamespace(plan=SimpleNamespace(physical_layer_indices=(0, 1, 2, 3)))
        return e4b_m, tok, adapter, {"physical_global_layers": [0, 1, 2, 3]}

    donor_seen_prefixes: list[str] = []

    def _fake_fmt(t: _VarLenTok, prefix_text: str, query_text: str) -> tuple[list[int], list[int]]:
        donor_seen_prefixes.append(prefix_text)
        return t.encode(prefix_text), t.encode(query_text)

    def _fake_extract(model, adapter, global_layers, input_ids):
        s_len = int(input_ids.shape[1])
        h_kv = 1 if len(global_layers) == 3 else 2
        return {li: (np.ones((s_len, h_kv, 512), dtype=np.float16), np.ones((s_len, h_kv, 512), dtype=np.float16)) for li in global_layers}, 0.0

    def _fake_transfer(d_pre, donor_spoke, target_spoke, *, quantize_3bit: bool, device):
        s_len = next(iter(d_pre.values()))[0].shape[0]
        hm = target_spoke.config.num_kv_heads
        return {li: (np.ones((s_len, hm, 512), dtype=np.float32), np.ones((s_len, hm, 512), dtype=np.float32)) for li in target_spoke.config.global_layer_indices}, 0.1, 1024

    def _fake_build_cache(model, adapter, global_layers, prefix_ids, transferred, *, seam_tokens=48, device=None):
        return None, len(prefix_ids)

    shrink_task = {
        "task_id": "shrink_case",
        "file_id": "shrink.py",
        "category": "symbol_lookup",
        "prefix_text": "def super_long_identifier_name_alpha(arg_one: int) -> int:\n    raise ValueError('bad')\n",
        "query_text": "What does super_long_identifier_name_alpha raise?",
        "expected_answer": "ValueError",
        "continuation_text": "super_long_identifier_name_alpha raises ValueError.",
    }
    expand_task = {
        "task_id": "expand_case",
        "file_id": "expand.py",
        "category": "symbol_lookup",
        "prefix_text": "def q(z: int) -> int:\n    raise RuntimeError('bad')\n",
        "query_text": "What does q raise?",
        "expected_answer": "RuntimeError",
        "continuation_text": "q raises RuntimeError.",
    }
    mt_task = strict_eval.build_multiturn_carryover_tasks(n_tasks=1)[0]

    # Verify token lengths actually shrink on shrink_task and expand on expand_task
    _, sq_m, _, _ = strict_eval.apply_counterfactual_nonce_swap(
        shrink_task["prefix_text"], shrink_task["query_text"], shrink_task["expected_answer"], seed=228
    )
    _, eq_m, _, _ = strict_eval.apply_counterfactual_nonce_swap(
        expand_task["prefix_text"], expand_task["query_text"], expand_task["expected_answer"], seed=229
    )
    assert len(tok.encode(sq_m)) < len(tok.encode(shrink_task["query_text"]))
    assert len(tok.encode(eq_m)) > len(tok.encode(expand_task["query_text"]))

    monkeypatch.setattr(b220, "_load_gemma4_bf16", _fake_load)
    monkeypatch.setattr(b220, "_get_text_model", lambda m: m)
    monkeypatch.setattr(b220, "_format_gemma4_prefix_and_query", _fake_fmt)
    monkeypatch.setattr(b220, "_extract_global_prerope_kv", _fake_extract)
    monkeypatch.setattr(b220, "_build_hybrid_global_seam_cache", _fake_build_cache)
    monkeypatch.setattr(b220, "_make_hybrid_attention_mask", lambda *a, **k: None)
    monkeypatch.setattr(b221, "_transfer_prerope_mlp_eval", _fake_transfer)
    monkeypatch.setattr(strict_eval, "build_semantic_counterfactual_tasks", lambda **kw: [])
    monkeypatch.setattr(strict_eval, "build_unseen_repo_code_qa_tasks", lambda **kw: [shrink_task, expand_task])
    monkeypatch.setattr(strict_eval, "build_multiturn_carryover_tasks", lambda **kw: [mt_task])
    monkeypatch.setattr(
        strict_eval,
        "benchmark_context_scaling_latency",
        lambda **kw: {"rows": [], "speedup_4k": 1.0, "speedup_32k": 1.0, "production_ready": False},
    )

    out_json = tmp_path / "strict.json"
    out_md = tmp_path / "strict.md"
    out_jsonl = tmp_path / "strict_examples.jsonl"
    rep = strict_eval.run_live_gpu_eval(
        e2b_checkpoint=e2b_ckpt,
        e4b_checkpoint=e4b_ckpt,
        output_json=out_json,
        output_md=out_md,
        output_jsonl=out_jsonl,
        device_override="cpu",
    )

    assert rep["status"] == "PASS"
    for dir_name in ("E4B->E2B", "E2B->E4B"):
        for prec in ("bf16", "3bit"):
            for arm in strict_eval.EVAL_ARMS:
                assert arm in rep["directions"][dir_name][prec]["arms"]

    # Verify JSONL schema for grade_v228_phase2.py
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2 * 2 * len(strict_eval.EVAL_ARMS) * 3
    for row in rows:
        for req in (
            "example_id",
            "arm",
            "direction",
            "ctx_len",
            "gpu_sku",
            "latency_ms",
            "query_text",
            "expected_answer",
            "pred_text",
            "metrics",
        ):
            assert req in row
        assert {
            "strict_em",
            "normalized_em",
            "attn_out_cos",
            "oracle_cont_kl",
            "oracle_cont_nll",
            "neg_full_seq_kl",
            "neg_nll",
        }.issubset(set(row["metrics"].keys()))
    # Confirm counterfactual_nonce_swap mutated prefixes were actually passed to donor/target
    assert any("super_long_identifier_name_alpha" not in p and "kvh_" in p for p in donor_seen_prefixes)


def test_rev3_multitoken_greedy_cont_only_nll_kl_and_jsonl_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rev3: (1) multi-token greedy decode on all arms incl. native_oracle,
    (2) cont_ids-only NLL/PPL/KL/attn_out_cos invariant to tq_ids header logits,
    (3) query_text/expected_answer/pred_text logged in JSONL."""
    import json
    import math
    from types import SimpleNamespace
    import torch.nn as nn
    import torch.nn.functional as F

    from benchmarks.v220 import bench_kvlight_stage1a_e2b_e4b as b220
    from benchmarks.v221 import train_eval_kvlight_mlp_spoke as b221
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    # Multi-token vocabulary where each token is a piece of text:
    # 0:<unk>, 1:<eos>, 2:<turn|>, 3:"\n", 4:"Value", 5:"Error", 6:"Runtime",
    # 7:"NO", 8:"PE", 9:"prefix", 10:"query", 11:"cont", 12:"t2", 13:"94", 14:"10", 15:"OTHER"
    vocab_tokens = [
        "<unk>", "<eos>", "<turn|>", "\n", "Value", "Error", "Runtime",
        "NO", "PE", "prefix", "query", "cont", "t2", "94", "10", "OTHER",
    ]
    tok2id = {t: i for i, t in enumerate(vocab_tokens)}

    class _MultiPieceTok:
        eos_token_id = 1
        unk_token_id = 0
        all_special_tokens = ["<eos>", "<turn|>", "<|turn>"]

        def convert_tokens_to_ids(self, tok: str) -> int:
            return tok2id.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if "ValueError" in text and "raises" in text:
                return [tok2id["cont"], tok2id["Value"], tok2id["Error"]]
            if "RuntimeError" in text and "raises" in text:
                return [tok2id["cont"], tok2id["Runtime"], tok2id["Error"]]
            if text == "ValueError":
                return [tok2id["Value"], tok2id["Error"]]
            if text == "RuntimeError":
                return [tok2id["Runtime"], tok2id["Error"]]
            if text == "9410":
                return [tok2id["94"], tok2id["10"]]
            if "<turn|>" in text:
                return [tok2id["t2"], tok2id["query"]]
            if "The primary_vault is " in text:
                return [tok2id["cont"], tok2id["94"], tok2id["10"]]
            # Prefix or query tokens: variable >= 4 tokens
            if "def " in text or "Shard" in text:
                return [tok2id["prefix"]] * 60
            return [tok2id["query"]] * 4

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            pieces = []
            for tid in ids:
                t = vocab_tokens[tid] if 0 <= tid < len(vocab_tokens) else ""
                if skip_special_tokens and t in ("<eos>", "<turn|>", "<unk>"):
                    continue
                pieces.append(t)
            return "".join(pieces)

    tok = _MultiPieceTok()
    vocab_size = len(vocab_tokens)

    class _MockCache:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.seen: list[int] = []

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = nn.Identity()

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _DummyAttn()

    class _ScriptedModel(nn.Module):
        def __init__(self, global_layers: tuple[int, ...]) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer() for _ in range(max(global_layers) + 1)])
            self.global_layers = global_layers
            self.decode_calls_per_forward: list[int] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            past_key_values: Any = None,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> SimpleNamespace:
            bsz, seqlen = input_ids.shape
            self.decode_calls_per_forward.append(seqlen)
            logits = torch.full((bsz, seqlen, vocab_size), -10.0)
            hidden = torch.ones((bsz, seqlen, 8), dtype=torch.float32)

            ids_list = input_ids[0].tolist()
            has_prefix = tok2id["prefix"] in ids_list
            # Deliberately put WILDLY different logits on tq_ids header positions [0 .. seqlen-2]
            # (before the last query token) to verify cont_ids-only slicing ignores them!
            for pos in range(seqlen):
                if ids_list[pos] == tok2id["query"] and pos < seqlen - 1 and ids_list[pos + 1] == tok2id["query"]:
                    # Header position: huge noise difference depending on has_prefix / cache
                    logits[0, pos, tok2id["OTHER"]] = 50.0 if has_prefix else -50.0
                    hidden[0, pos, :] = 10.0 if has_prefix else -10.0

            # Decide state from prefix or cache tag
            state_tag = getattr(past_key_values, "tag", "none")
            step_idx = len(getattr(past_key_values, "seen", []))
            if has_prefix:
                state_tag = "oracle"

            if past_key_values is None and use_cache:
                new_cache = _MockCache(state_tag)
            elif isinstance(past_key_values, _MockCache):
                new_cache = past_key_values
            else:
                new_cache = _MockCache(state_tag)

            # Determine next generated token when decoding (last token or 1-token step)
            last_tok = ids_list[-1]
            # For NLL/KL teacher-forced evaluation pass (use_cache=False, oracle_cont_ids appended):
            # make continuation positions identical between oracle and mounted, and different for no_context!
            cont_markers = (tok2id["Value"], tok2id["Runtime"], tok2id["94"])
            if (not use_cache) and any(cm in ids_list for cm in cont_markers):
                c_pos = min(ids_list.index(cm) for cm in cont_markers if cm in ids_list)
                for p in range(max(0, c_pos - 1), seqlen):
                    nxt_target = ids_list[p + 1] if p + 1 < seqlen else tok2id["Error"]
                    if state_tag in ("oracle", "mounted"):
                        logits[0, p, nxt_target] = 8.0
                        hidden[0, p, :] = 2.0
                    else:
                        logits[0, p, tok2id["OTHER"]] = 8.0
                        hidden[0, p, :] = -2.0
            else:
                # Generation prefill or 1-token step
                if state_tag in ("oracle", "mounted", "mt_t2"):
                    # Emit multi-token "Value" -> "Error" -> "\n" (or "94" -> "10" -> <turn|> for turn 2)
                    if tok2id["t2"] in ids_list:
                        new_cache.tag = "mt_t2"
                        new_cache.seen.clear()
                    if new_cache.tag == "mt_t2":
                        seq_out = [tok2id["94"], tok2id["10"], tok2id["<turn|>"]]
                    else:
                        seq_out = [tok2id["Value"], tok2id["Error"], tok2id["\n"]]
                    emitted_pos = len(new_cache.seen)
                    nxt = seq_out[min(emitted_pos, len(seq_out) - 1)]
                    logits[0, -1, nxt] = 12.0
                    new_cache.seen.append(nxt)
                elif state_tag == "cf_oracle":
                    seq_out = [tok2id["Runtime"], tok2id["Error"], tok2id["<eos>"]]
                    nxt = seq_out[min(len(new_cache.seen), len(seq_out) - 1)]
                    logits[0, -1, nxt] = 12.0
                    new_cache.seen.append(nxt)
                else:
                    if tok2id["t2"] in ids_list:
                        new_cache.seen.clear()
                    seq_out = [tok2id["NO"], tok2id["PE"], tok2id["\n"]]
                    nxt = seq_out[min(len(new_cache.seen), len(seq_out) - 1)]
                    logits[0, -1, nxt] = 12.0
                    new_cache.seen.append(nxt)

            for li in self.global_layers:
                _ = self.layers[li].self_attn.o_proj(hidden)
            return SimpleNamespace(logits=logits, past_key_values=new_cache)

    e2b_cfg = CrossBandMLPSpokeConfig(
        model_id="mock-e2b",
        global_layer_indices=(0, 1, 2),
        band_to_write_layer={0: 0, 1: 1, 2: 2},
        layer_to_read_band={0: 0, 1: 1, 2: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    e4b_cfg = CrossBandMLPSpokeConfig(
        model_id="mock-e4b",
        global_layer_indices=(0, 1, 2, 3),
        band_to_write_layer={0: 0, 1: 2, 2: 3},
        layer_to_read_band={0: 0, 1: 1, 2: 1, 3: 2},
        num_kv_heads=2,
        head_dim=512,
    )
    e2b_ckpt = tmp_path / "e2b.pt"
    e4b_ckpt = tmp_path / "e4b.pt"
    torch.save(CrossBandResidualMLPSpoke(e2b_cfg).export_fp16_state_dict(), e2b_ckpt)
    torch.save(CrossBandResidualMLPSpoke(e4b_cfg).export_fp16_state_dict(), e4b_ckpt)

    e2b_m = _ScriptedModel((0, 1, 2))
    e4b_m = _ScriptedModel((0, 1, 2, 3))

    def _fake_load(model_id: str, device: torch.device):
        m = e2b_m if "E2B" in model_id else e4b_m
        adapter = SimpleNamespace(plan=SimpleNamespace(physical_layer_indices=m.global_layers))
        return m, tok, adapter, {"physical_global_layers": list(m.global_layers)}

    code_task = {
        "task_id": "rev3_code_0",
        "file_id": "rev3.py",
        "category": "symbol_lookup",
        "prefix_text": "def check_epoch(epoch: int) -> int:\n    raise ValueError('bad')\n",
        "query_text": "What exception does check_epoch raise?",
        "expected_answer": "ValueError",
        "continuation_text": "check_epoch raises ValueError.",
    }
    mt_task = strict_eval.build_multiturn_carryover_tasks(n_tasks=1)[0]

    monkeypatch.setattr(b220, "_load_gemma4_bf16", _fake_load)
    monkeypatch.setattr(b220, "_get_text_model", lambda m: m)
    monkeypatch.setattr(b220, "_format_gemma4_prefix_and_query", lambda t, p, q: (t.encode(p), t.encode(q)))
    monkeypatch.setattr(
        b220,
        "_extract_global_prerope_kv",
        lambda m, ad, gl, inp: ({li: (np.ones((inp.shape[1], 1, 512), np.float16), np.ones((inp.shape[1], 1, 512), np.float16)) for li in gl}, 0.0),
    )
    monkeypatch.setattr(
        b221,
        "_transfer_prerope_mlp_eval",
        lambda d_pre, ds, ts, quantize_3bit, device: ({li: (np.ones((60, ts.config.num_kv_heads, 512), np.float32), np.ones((60, ts.config.num_kv_heads, 512), np.float32)) for li in ts.config.global_layer_indices}, 0.1, 1024),
    )

    def _fake_build_cache(model, adapter, global_layers, prefix_ids, transferred, *, seam_tokens=48, device=None):
        tag = "mounted" if transferred is not None else "seam_only"
        return _MockCache(tag), len(prefix_ids) if transferred is not None else min(seam_tokens, len(prefix_ids))

    monkeypatch.setattr(b220, "_build_hybrid_global_seam_cache", _fake_build_cache)
    monkeypatch.setattr(b220, "_make_hybrid_attention_mask", lambda *a, **k: None)
    monkeypatch.setattr(strict_eval, "build_semantic_counterfactual_tasks", lambda **kw: [])
    monkeypatch.setattr(strict_eval, "build_unseen_repo_code_qa_tasks", lambda **kw: [code_task])
    monkeypatch.setattr(strict_eval, "build_multiturn_carryover_tasks", lambda **kw: [mt_task])
    monkeypatch.setattr(
        strict_eval,
        "benchmark_context_scaling_latency",
        lambda **kw: {"rows": [], "speedup_4k": 1.0, "speedup_32k": 1.0, "production_ready": False},
    )

    out_jsonl = tmp_path / "rev3.jsonl"
    rep = strict_eval.run_live_gpu_eval(
        e2b_checkpoint=e2b_ckpt,
        e4b_checkpoint=e4b_ckpt,
        output_jsonl=out_jsonl,
        device_override="cpu",
    )

    # 1. Verify multi-token greedy decode ran on native_oracle AND mounted AND no_context (not hardcoded)
    arms_e2b = rep["directions"]["E4B->E2B"]["bf16"]["arms"]
    assert arms_e2b["native_oracle"]["code_qa_strict_em"] == 1.0
    assert arms_e2b["native_oracle"]["multiturn_strict_em"] == 1.0
    assert arms_e2b["mounted"]["code_qa_strict_em"] == 1.0
    assert arms_e2b["mounted"]["multiturn_strict_em"] == 1.0
    assert arms_e2b["no_context"]["code_qa_strict_em"] == 0.0
    assert arms_e2b["seam_only"]["code_qa_strict_em"] == 0.0

    # 2. Verify cont_ids-only NLL/KL/attn_out_cos ignores huge noise injected into tq_ids header positions!
    assert arms_e2b["mounted"]["full_seq_kl_vs_oracle"] < 1e-5
    assert arms_e2b["mounted"]["attn_out_cos"] > 0.9999
    assert math.isclose(arms_e2b["mounted"]["mean_answer_nll"], arms_e2b["native_oracle"]["mean_answer_nll"], rel_tol=1e-4)

    # 3. Verify 1-token decode steps actually occurred inside model.forward
    assert 1 in e2b_m.decode_calls_per_forward

    # 4. Verify JSONL rows log query_text, expected_answer, pred_text, including mutated CF target
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    cf_code_rows = [r for r in rows if r["arm"] == "counterfactual_nonce_swap" and r["example_id"].startswith("code_qa:")]
    assert len(cf_code_rows) == 4
    for r in cf_code_rows:
        assert "kvh_" in r["query_text"]
        assert r["expected_answer"] == "RuntimeError"
        assert r["pred_text"] == "ValueError"  # scripted mock returned ValueError, proving CF checks against swapped RuntimeError
        assert r["metrics"]["strict_em"] == 0.0
    oracle_code_rows = [r for r in rows if r["arm"] == "native_oracle" and r["example_id"].startswith("code_qa:")]
    assert all(r["pred_text"] == "ValueError" and r["expected_answer"] == "ValueError" for r in oracle_code_rows)
    nocontext_rows = [r for r in rows if r["arm"] == "no_context"]
    assert all(r["pred_text"] == "NOPE" for r in nocontext_rows)


# ---------------------------------------------------------------------------
# 9. v2.2.8-eval-rev5 Hardening Invariants (Fixes 1–4)
# ---------------------------------------------------------------------------


def test_rev5_multiturn_20_unique_long_context_and_counterfactual_swap() -> None:
    """Fix 1: N=20 unique MultiTurn scenarios, >=500 prefix tokens, buried >=400 tok / >=1,000 chars, CF swapped."""
    import re

    mt_tasks = strict_eval.build_multiturn_carryover_tasks(n_tasks=20)
    assert len(mt_tasks) == 20
    assert len({t["task_id"] for t in mt_tasks}) == 20
    assert len({t["prefix_text"] for t in mt_tasks}) == 20

    for idx, t in enumerate(mt_tasks):
        p = t["prefix_text"]
        assert t["target_burial_chars"] >= 1000
        # Target answers must never leak into the trailing 1,000 chars or 48-char seam
        tail = p[-1000:]
        t1_ans = t["turns"][0]["expected_answer"]
        t2_ans = t["turns"][1]["expected_answer"]
        assert re.search(rf"(?<![A-Za-z0-9_]){re.escape(t1_ans)}(?![A-Za-z0-9_])", tail) is None
        assert re.search(rf"(?<![A-Za-z0-9_]){re.escape(t2_ans)}(?![A-Za-z0-9_])", tail) is None
        assert "Answer: <exact_token>" in t["turns"][0]["query_text"]
        assert "Answer: <exact_token>" in t["turns"][1]["query_text"]
        assert len(p) >= 2400

        # Verify counterfactual swap mutates BOTH prefix AND expected answers (never unswapped)
        mut_p, mut_turns, mut_exp, mut_cont, cf_map = strict_eval.apply_multiturn_counterfactual_swap(
            t, seed=228 + idx
        )
        assert mut_p != p
        assert mut_turns[0]["expected_answer"] != t1_ans
        assert mut_turns[1]["expected_answer"] != t2_ans
        assert mut_exp == mut_turns[1]["expected_answer"]
        assert mut_turns[0]["expected_answer"] in mut_p
        assert mut_turns[1]["expected_answer"] in mut_p
        assert re.search(rf"(?<![A-Za-z0-9_]){re.escape(t1_ans)}(?![A-Za-z0-9_])", mut_p) is None
        assert re.search(rf"(?<![A-Za-z0-9_]){re.escape(t2_ans)}(?![A-Za-z0-9_])", mut_p) is None
        assert mut_exp in mut_cont
        assert len(cf_map) >= 2

    # Run real cached SentencePiece (Gemma-4) & BPE (Qwen3) token-length check in a clean subprocess
    # so Gemma tokenizer modules never pollute sys.modules for Lock 4 tests in this process.
    tok_script = (
        "import re, sys\n"
        f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
        "from transformers import AutoTokenizer\n"
        "from benchmarks.v228 import eval_kvlight_strict as s\n"
        "mt = s.build_multiturn_carryover_tasks(20)\n"
        "scf = s.build_semantic_counterfactual_tasks(25)\n"
        "for mid in ('google/gemma-4-E2B-it', 'Qwen/Qwen3-8B'):\n"
        "  try: tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)\n"
        "  except Exception: continue\n"
        "  for idx, t in enumerate(mt):\n"
        "    p = t['prefix_text']\n"
        "    ids = tok.encode(p, add_special_tokens=False)\n"
        "    assert len(ids) >= 500, f'{mid} mt[{idx}]={len(ids)}'\n"
        "    seam = tok.decode(ids[-48:])\n"
        "    for a in (t['turns'][0]['expected_answer'], t['turns'][1]['expected_answer']):\n"
        "      assert re.search(rf'(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])', seam) is None\n"
        "      end = p.find(a) + len(a)\n"
        "      assert len(tok.encode(p[end:], add_special_tokens=False)) - 48 >= 400\n"
        "  for idx, t in enumerate(scf):\n"
        "    ids = tok.encode(t['prefix_text'], add_special_tokens=False)\n"
        "    assert 1000 <= len(ids) <= 2000, f'{mid} scf[{idx}]={len(ids)}'\n"
        "    seam = tok.decode(ids[-48:])\n"
        "    a = t['expected_answer']\n"
        "    assert re.search(rf'(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])', seam) is None\n"
        "print('TOK_LEN_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", tok_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TOK_LEN_OK" in proc.stdout


def test_rev5_track_a_semantic_cf_25_unique_long_context() -> None:
    """Fix 2: Track A N=25 unique semantic_cf docs (1,000-2,000 tokens, >=1,000 chars deep) + Track B separation."""
    import re

    scf_tasks = strict_eval.build_semantic_counterfactual_tasks(n_tasks=25)
    assert len(scf_tasks) == 25
    assert len({t["task_id"] for t in scf_tasks}) == 25
    assert len({t["prefix_text"] for t in scf_tasks}) == 25

    for idx, t in enumerate(scf_tasks):
        p = t["prefix_text"]
        assert t["track"] == "track_a_semantic_cf"
        assert t["target_burial_chars"] >= 1000
        assert t["cf_original"] == t["expected_answer"]
        assert t["cf_swapped"] != t["cf_original"]
        assert t["cf_swapped"] not in p
        assert re.search(rf"(?<![A-Za-z0-9_]){re.escape(t['cf_original'])}(?![A-Za-z0-9_])", p[-1000:]) is None
        assert "Answer: <exact_token>" in t["query_text"]

        mut_p, mut_q, mut_a, mut_c, _ = strict_eval.apply_semantic_counterfactual_swap(t, seed=228 + idx)
        assert mut_p != p
        assert mut_a == t["cf_swapped"]
        assert t["cf_original"] not in mut_p
        assert t["cf_swapped"] in mut_p
        assert mut_a in mut_c
        assert "Answer: <exact_token>" in mut_q


def test_rev5_check_normalized_em_structured_and_role_swap_rejection() -> None:
    """Fix 3: Structured Answer: extraction + class-for-method role-swap & echo rejection."""
    q_class = "In mod.py, which class defines method foo? Respond concisely on one line as: Answer: <exact_token>"
    q_method = "In mod.py, which helper does ingest_stream call first? Respond concisely on one line as: Answer: <exact_token>"
    q_exc = "In mod.py, what exception does validate_epoch raise? Respond concisely on one line as: Answer: <exact_token>"

    # Clean structured & bare oracle answers MUST score True
    assert strict_eval.check_normalized_em("Answer: kvh_c4a1", "kvh_c4a1", query_text=q_class) is True
    assert strict_eval.check_normalized_em("Answer: `SegmentJournal`", "SegmentJournal", query_text=q_class) is True
    assert strict_eval.check_normalized_em("kvh_c4a1", "kvh_c4a1", query_text=q_class) is True
    assert strict_eval.check_normalized_em("The class defining foo is kvh_c4a1.", "kvh_c4a1", query_text=q_class) is True
    assert strict_eval.check_normalized_em("validate_epoch raises ValueError.", "ValueError", query_text=q_exc) is True
    assert strict_eval.check_normalized_em("Answer: eu-central-1", "eu-central-1") is True

    # Exact role-swap hallucination from audit MUST score False (0.0)
    assert (
        strict_eval.check_normalized_em(
            "the method kvh_c4a1 is defined within the kvh4825 class",
            "kvh_c4a1",
            query_text=q_class,
        )
        is False
    )
    assert strict_eval.check_normalized_em("kvh4825 defines method kvh_c4a1", "kvh_c4a1", query_text=q_class) is False
    assert strict_eval.check_normalized_em("Answer: kvh4825 (not kvh_c4a1)", "kvh_c4a1", query_text=q_class) is False
    assert strict_eval.check_normalized_em("the class kvh_a1b2 calls other_fn", "kvh_a1b2", query_text=q_method) is False

    # Echoed query clause without correct answer MUST score False (0.0)
    q_echo = "In mod.py, which class defines method kvh_c4a1?"
    assert (
        strict_eval.check_normalized_em(
            "In mod.py, which class defines method kvh_c4a1? kvh4825",
            "kvh_c4a1",
            query_text=q_echo,
        )
        is False
    )


def test_rev5_oracle_cont_kl_and_nll_sanity() -> None:
    """Fix 4: native_oracle has exact 0.0 oracle_cont_kl, optimal NLL, and wrong_cartridge never beats oracle."""
    rep = strict_eval.run_synthetic_dry_run()
    assert rep["schema"] == "kvhawk.eval_kvlight_strict/v2.2.8-rev5"
    assert rep["status"] == "PASS"
    assert rep["task_families"]["track_a_semantic_cf_count"] == 25
    assert rep["task_families"]["multiturn_carryover_count"] == 20

    for dir_name in ("E4B->E2B", "E2B->E4B"):
        for prec in ("bf16", "3bit"):
            arms = rep["directions"][dir_name][prec]["arms"]
            ora = arms["native_oracle"]
            wrong = arms["wrong_cartridge"]
            mnt = arms["mounted"]
            cf = arms["counterfactual_nonce_swap"]

            assert ora["oracle_cont_kl"] == 0.0
            assert ora["full_seq_kl_vs_oracle"] == 0.0
            assert ora["delta_oracle_cont_nll"] == 0.0
            assert ora["delta_ppl"] == 0.0

            # wrong_cartridge MUST NEVER show negative delta_ppl or lower NLL beating native_oracle
            assert wrong["oracle_cont_kl"] > 0.0
            assert wrong["oracle_cont_nll"] > ora["oracle_cont_nll"]
            assert wrong["delta_oracle_cont_nll"] > 0.0
            assert wrong["delta_ppl"] > 0.0

            # Track A semantic_cf & Track B code_qa & MultiTurn all active & separated
            assert ora["semantic_cf_normalized_em"] >= 0.90
            assert ora["code_qa_normalized_em"] >= 0.90
            assert ora["multiturn_normalized_em"] >= 0.90
            assert mnt["semantic_cf_normalized_em"] >= 0.90
            assert cf["semantic_cf_normalized_em"] >= 0.90
            assert cf["multiturn_normalized_em"] >= 0.90

            sep = rep["track_separation"][dir_name][prec]
            assert "track_a_semantic_transfer" in sep
            assert "track_b_lexical_hex_transfer" in sep
            assert "multiturn_carryover" in sep
