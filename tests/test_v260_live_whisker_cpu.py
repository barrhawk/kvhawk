#!/usr/bin/env python3
"""End-to-end real-silicon CPU verification for KVHawk v2.6.0 Whisker-Live."""
from __future__ import annotations

import base64
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_zero_torch_invariant() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kvhawk.light, kvhawk.live; "
                "assert not {'torch', 'transformers', 'triton'} & set(sys.modules), "
                "'Importing kvhawk.light / kvhawk.live eagerly imported GPU deps!'; "
                "print('V260_ZERO_TORCH_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "V260_ZERO_TORCH_OK" in proc.stdout


def test_real_whisker_live_engine() -> None:
    ckpt_env = os.environ.get("KVHAWK_WHISKER_CKPT")
    ckpt = (
        Path(ckpt_env)
        if ckpt_env
        else Path.home() / ".kvhawk" / "models" / "whisker_zero_v2_v224_best_fp16.pt"
    )
    if not ckpt.is_file():
        pytest.skip(f"Whisker-Zero v2 checkpoint not present at {ckpt} (set KVHAWK_WHISKER_CKPT to run)")

    from kvhawk.live.whisker_daemon import WhiskerLiveConfig, WhiskerLiveEngine

    eng = WhiskerLiveEngine(
        WhiskerLiveConfig(
            checkpoint_path=ckpt,
            enable_ollama=False,  # deterministic fast test for cortex text; real 121M brain + real Kokoro WAV!
            enable_tts=True,
        )
    )
    assert eng.model.parameter_count() == 121_067_782

    # 1. Partial -> REAL Whisker-Zero v2 arms GPU slot s2 -> wait for speculative Kokoro WAV -> Commit HIT!
    r_arm = eng.on_partial("Hey check our Qualia GPU training status...")
    assert r_arm["action"] == "armed"
    assert r_arm["brain"]["opcode"] == "<arm_whisker:2>", f"Got {r_arm['brain']}"
    # Let speculative background thread finish pre-rendering Kokoro WAV while user 'finishes speaking'
    fut = eng.slots[2]._future
    assert fut is not None
    fut.result(timeout=20.0)
    assert eng.slots[2].status == "READY"
    if eng.kokoro is not None:
        assert eng.slots[2].audio_wav_b64 is not None

    r_com = eng.on_final("Hey check our Qualia GPU training status right now.")
    assert r_com["action"] == "committed"
    assert r_com["brain"]["opcode"] == "<commit_whisker:2>", f"Got {r_com['brain']}"
    assert r_com["was_pre_ready"] is True
    assert r_com["ms_saved"] > 0.0
    wav_raw = b""
    if eng.kokoro is not None:
        assert r_com["audio_wav_b64"] is not None
        wav_raw = base64.b64decode(r_com["audio_wav_b64"])
        assert wav_raw[:4] == b"RIFF" and len(wav_raw) > 2000

    # 2. Mid-sentence pivot: arm GPU (s2) -> pivot to GIT (s1) -> REAL <drop_whisker> CoW rollback!
    r_arm2 = eng.on_partial("Hey check our GPU status...")
    assert r_arm2["brain"]["opcode"] == "<arm_whisker:2>"
    r_drop = eng.on_final("Actually check our git branch status instead.")
    assert r_drop["action"] == "dropped_and_pivoted"
    assert r_drop["brain"]["opcode"] == "<drop_whisker>", f"Got {r_drop['brain']}"
    assert r_drop["dropped_slot"] == 2
    assert eng.whisker_pool.active_count == 0

    # 3. 10Hz Reflex & O(1) Idle Heartbeat
    r_hp = eng.on_world_tick("hp_crit")
    assert r_hp["brain"]["opcode"] == "<act:rejuv>", f"Got {r_hp['brain']}"
    assert r_hp["brain"]["l4_interrupt_prob"] > 0.9

    pages_before = eng.runtime.live_page_count
    for _ in range(10):
        rt = eng.on_world_tick("clean_idle")
        assert rt["brain"]["opcode"] == "<noop>", f"Got {rt['brain']}"
        assert rt["brain"]["l4_interrupt_prob"] < 0.05
    pages_after = eng.runtime.live_page_count
    assert pages_after == pages_before, f"O(1) page leak: {pages_before} -> {pages_after}"

    print(
        f"ALL_V260_LIVE_WHISKER_TESTS_PASSED | commit_dispatch={r_com['dispatch_ms']}ms "
        f"saved={r_com['ms_saved']}ms wav={len(wav_raw)}B pages={pages_before}->{pages_after}"
    )


if __name__ == "__main__":
    test_zero_torch_invariant()
    test_real_whisker_live_engine()
