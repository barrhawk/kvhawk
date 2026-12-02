"""Zero-GPU unit tests for Track 1: Tier-1.5 BGE-M3 Reranker + 1-Hop Symbol-Graph Selection."""
from __future__ import annotations

import sys
from pathlib import Path

from kvhawk.onnx_embedder import OnnxCrossEncoderReranker, resolve_reranker_model_spec
from kvhawk.workspace import KVHawkWorkspace


def test_bge_m3_reranker_presets_and_zero_torch_import():
    assert resolve_reranker_model_spec("bge-m3") == ("BAAI/bge-reranker-v2-m3", 512)
    assert resolve_reranker_model_spec("bge-reranker-v2-m3") == ("BAAI/bge-reranker-v2-m3", 512)
    assert resolve_reranker_model_spec("bge-m3-onnx") == ("gpahal/bge-reranker-v2-m3-onnx-int8", 512)
    assert resolve_reranker_model_spec("ms-marco-minilm") == ("Xenova/ms-marco-MiniLM-L-6-v2", 256)

    rr_bge = OnnxCrossEncoderReranker("bge-m3")
    assert rr_bge.is_available
    assert rr_bge.is_strong_code_reranker is True
    assert rr_bge.max_tokens == 512

    rr_mini = OnnxCrossEncoderReranker("ms-marco-minilm")
    assert rr_mini.is_available
    assert rr_mini.is_strong_code_reranker is False

    # Pure CPU / preset initialization must NEVER import PyTorch.
    assert "torch" not in sys.modules


def test_tier15_strong_reranker_select_blocks_multihop_deps_and_abstention(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "crypto_core.py").write_text(
        "def verify_ed25519_sig(pub_key: bytes, payload: bytes, sig: bytes) -> bool:\n"
        "    # Core Ed25519 cryptographic signature validation routine\n"
        "    return len(pub_key) == 32 and len(sig) == 64 and bool(payload)\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "auth_gate.py").write_text(
        "from pkg.crypto_core import verify_ed25519_sig\n\n"
        "def authorize_request_token(pub_key: bytes, token_body: bytes, signature: bytes) -> bool:\n"
        "    # Validates incoming bearer request token via Ed25519 signature check\n"
        "    return verify_ed25519_sig(pub_key, token_body, signature)\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "metrics.py").write_text(
        "def emit_prometheus_counter(name: str, value: int) -> str:\n"
        "    return f'{name} {value}'\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(
        repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="bge_m3_hash_test",
        reranker_top_n=24,
    )

    # 1. Positive multi-hop query: Tier-1.5 reranker picks auth_gate + expands 1-hop AST dep -> crypto_core!
    res = ws.select_blocks(
        "authorize_request_token bearer token Ed25519 signature check",
        candidate_blocks=16,
        max_selected=4,
        expand_graph=True,
        tau_abst=0.25,
    )
    assert res["synthesis_mode"] == "verbatim_select_tier15_reranker_graph"
    assert res["abstained"] is False
    assert res["reranker_max_prob"] >= 0.25
    paths = [h["rel_path"] for h in res["hits"]]
    assert "pkg/auth_gate.py" in paths
    assert "pkg/crypto_core.py" in paths
    assert any("pkg/auth_gate.py -> pkg/crypto_core.py" == d for d in res["dependencies"])
    assert "torch" not in sys.modules

    # 1b. Strict tau_sel only picks direct lexical match (auth_gate), and 1-hop graph pulls in crypto_core!
    res_hop = ws.select_blocks(
        "authorize_request_token bearer token",
        candidate_blocks=16,
        max_selected=3,
        expand_graph=True,
        tau_abst=0.25,
        tau_sel=0.95,
    )
    hop_paths = [h["rel_path"] for h in res_hop["hits"]]
    assert "pkg/auth_gate.py" in hop_paths
    assert "pkg/crypto_core.py" in hop_paths
    assert "pkg/metrics.py" not in hop_paths
    assert "pkg/auth_gate.py -> pkg/crypto_core.py" in res_hop["dependencies"]

    # 2. Negative irrelevant query: calibrated abstention gate fires cleanly (0 false blocks returned!)
    res_neg = ws.select_blocks(
        "kubernetes etcd raft snapshot compaction quorum election timeout",
        candidate_blocks=16,
        max_selected=4,
        expand_graph=True,
        tau_abst=0.25,
    )
    assert res_neg["synthesis_mode"] == "verbatim_select_tier15_reranker_graph"
    assert res_neg["abstained"] is True
    assert res_neg["selected_blocks"] == 0
    assert res_neg["hits"] == []

    # 3. Stage-2 locate() also uses the strong-code-reranker 24-candidate path cleanly.
    loc = ws.locate(
        "how does bearer request token validation check ed25519 signatures",
        top_k=4,
        rerank=True,
    )
    assert loc["reranked"] is True
    assert any(h["rel_path"] in ("pkg/auth_gate.py", "pkg/crypto_core.py") for h in loc["hits"][:2])
