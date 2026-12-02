"""Zero-PyTorch CPU unit tests for `kvhawk.system1_contracts` (Wave 0 freeze)."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from kvhawk.system1_contracts import (
    DMABlockRef,
    DMABlockRequest,
    DMABlockResponse,
    EngineForwardSpec,
    ErratumPayload,
    EscalationDecision,
    JudgeBatchResponse,
    JudgeQuestion,
    JudgeRequest,
    JudgeResult,
)


def test_zero_pytorch_import_purity() -> None:
    code = (
        "import sys; import kvhawk.system1_contracts as sc; "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; "
        "assert sc.SYSTEM1_CONTRACTS_SCHEMA == 'kvhawk.system1_contracts/v1'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_engine_forward_spec_validation_and_immutability() -> None:
    spec = EngineForwardSpec(
        quant_mode="w4a16_all",
        lm_head_mode="w8a16_untied",
        use_cuda_graph=True,
        graph_pool=("opaque_pool", 1),
        answer_token_ids=(10, 20, 30),
        block_diag_lengths=(12, 18),
        extract_layer_offset=-8,
        k_codec_mode="pure3b_lloyd_max",
    )
    meta = spec.to_metadata_dict()
    assert meta["has_graph_pool"] is True
    assert meta["answer_token_ids"] == [10, 20, 30]
    assert meta["block_diag_lengths"] == [12, 18]
    assert json.loads(json.dumps(meta))["k_codec_mode"] == "pure3b_lloyd_max"

    with pytest.raises(FrozenInstanceError):
        spec.quant_mode = "bf16"  # type: ignore[misc]

    with pytest.raises(ValueError):
        EngineForwardSpec(quant_mode="int3")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EngineForwardSpec(answer_token_ids=())
    with pytest.raises(ValueError):
        EngineForwardSpec(block_diag_lengths=(10, 0))
    with pytest.raises(ValueError):
        EngineForwardSpec(extract_layer_offset=2)


def test_judge_request_result_and_batch_roundtrip() -> None:
    req = JudgeRequest.from_dict(
        {
            "workspace": "repo-a",
            "tenant_id": "t1",
            "temperature": 1.15,
            "erratum_mode": "salient",
            "questions": [
                {"question_id": "q1", "prompt": "Is auth enforced?", "mode": "bool"},
                {
                    "question_id": "q2",
                    "prompt": "Pick severity",
                    "mode": "choice",
                    "choices": ["low", "med", "high"],
                },
                {"question_id": "q3", "prompt": "Rate patch quality 0-4", "mode": "score"},
            ],
        }
    )
    assert len(req.questions) == 3
    assert req.questions[0].choices == ("yes", "no")
    assert req.questions[2].choices == ("0", "1", "2", "3", "4")
    rt = JudgeRequest.from_dict(req.to_dict())
    assert rt == req

    res = JudgeResult(
        question_id="q1",
        mode="bool",
        label="yes",
        probs={"yes": 0.92, "no": 0.08},
        expected_score=0.92,
        entropy=0.2788,
        p_sufficient=0.91,
        p_hop_flips=0.05,
        p_escalate=0.04,
        latency_ms=6.4,
        backend="triton_w4a16_cuda_graph",
        calibrated=True,
    )
    batch = JudgeBatchResponse(
        results=(res,),
        batch_latency_ms=6.4,
        per_question_ms=6.4,
        pool0_tokens=32768,
        pool1_tokens=20,
        lm_head_sliced=True,
        backend="triton_w4a16_cuda_graph",
        erratum_tokens=18,
        erratum_mode="salient",
    )
    blob = json.loads(json.dumps(batch.to_dict()))
    assert blob["results"][0]["label"] == "yes"
    assert blob["lm_head_sliced"] is True

    with pytest.raises(ValueError):
        JudgeRequest(questions=())
    with pytest.raises(ValueError):
        JudgeResult(
            question_id="bad",
            mode="bool",
            label="yes",
            probs={"yes": 1.0},
            expected_score=1.0,
            entropy=0.0,
            p_sufficient=1.5,
            p_hop_flips=0.0,
            p_escalate=0.0,
            latency_ms=1.0,
        )


def test_dma_erratum_and_escalation_contracts() -> None:
    dma_req = DMABlockRequest(block_ids=(7, 42), workspace="default", include_text=False)
    ref = DMABlockRef(
        block_id=7,
        source="src/auth.py",
        byte_offset=1024,
        byte_length=256,
        token_count=64,
        sha256_prefix="deadbeef1234",
    )
    dma_resp = DMABlockResponse(refs=(ref,), missing_block_ids=(42,), resolve_ms=0.04)
    assert dma_req.block_ids == (7, 42)
    assert dma_resp.to_dict()["refs"][0]["block_id"] == 7

    err = ErratumPayload(
        mode="salient",
        tombstoned_block_ids=(12,),
        text="[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK 12: ACTIVE VALUE IS TLS1.3]",
        token_count=19,
    )
    assert err.to_dict()["mode"] == "salient"

    dec = EscalationDecision(
        route="local",
        dma_block_ids=(7,),
        erratum_text=err.text,
        reason="p_sufficient=0.94 >= 0.80",
        p_sufficient=0.94,
        p_hop_flips=0.03,
        p_escalate=0.03,
        estimated_tokens_saved=14500,
    )
    assert dec.to_dict()["route"] == "local"
    assert dec.to_dict()["estimated_tokens_saved"] == 14500

    with pytest.raises(ValueError):
        EscalationDecision(route="cloud_invalid")  # type: ignore[arg-type]
