from __future__ import annotations

import json
from pathlib import Path

import pytest


def _make_mini_gemma4(n_layers: int = 10, kv_shared: int = 5, sliding_window: int = 16):
    import torch
    from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

    torch.manual_seed(7)
    layer_types = []
    for i in range(n_layers):
        layer_types.append("full_attention" if (i + 1) % 5 == 0 else "sliding_attention")
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=n_layers,
        num_kv_shared_layers=kv_shared,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=16,
        sliding_window=sliding_window,
        max_position_embeddings=512,
        layer_types=layer_types,
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


class _ByteTok:
    bos_token_id = 1
    pad_token_id = 0
    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(255, b + 16) for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        bs = bytearray(max(0, min(255, int(t) - 16)) for t in ids if int(t) >= 16)
        return bs.decode("utf-8", errors="replace")


def test_validate_and_merge_l15_34_selector_adapter_cpu(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    import kvhawk.triton_turboquant_attn as TTQ

    # 20-layer Gemma4 (kv_split=15 -> L0..L14 frozen, L15..L19 trainable)
    model = _make_mini_gemma4(n_layers=20, kv_shared=5, sliding_window=16)
    for p in model.parameters():
        p.requires_grad_(False)

    l0_14_before = {
        k: v.detach().clone()
        for k, v in model.named_parameters()
        if any(f".layers.{i}." in k for i in range(15))
    }
    w15_before = model.model.layers[15].self_attn.q_proj.weight.detach().clone()

    # 1) Reject an adapter touching frozen L14
    bad_dir = tmp_path / "bad_l14"
    bad_dir.mkdir()
    save_file(
        {
            "base_model.model.model.language_model.layers.14.self_attn.q_proj.lora_A.weight": torch.zeros((4, w15_before.shape[1])),
            "base_model.model.model.language_model.layers.14.self_attn.q_proj.lora_B.weight": torch.zeros((w15_before.shape[0], 4)),
        },
        str(bad_dir / "adapter_model.safetensors"),
    )
    (bad_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen L0..L14"):
        TTQ.validate_l15_34_selector_adapter(bad_dir, kv_split=15)

    # 2) Reject multimodal tower leakage
    mm_dir = tmp_path / "bad_mm"
    mm_dir.mkdir()
    save_file(
        {
            "base_model.model.vision_tower.layers.15.self_attn.q_proj.lora_A.weight": torch.zeros((4, 64)),
        },
        str(mm_dir / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="multimodal"):
        TTQ.validate_l15_34_selector_adapter(mm_dir, kv_split=15)

    # 2b) Reject non-layer keys like embed_tokens and dotless frozen layers.14. keys
    emb_dir = tmp_path / "bad_embed"
    emb_dir.mkdir()
    save_file(
        {
            "base_model.model.model.language_model.embed_tokens.lora_A.weight": torch.zeros((4, 64)),
        },
        str(emb_dir / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="non-layer"):
        TTQ.validate_l15_34_selector_adapter(emb_dir, kv_split=15)

    dotless_dir = tmp_path / "bad_dotless_l14"
    dotless_dir.mkdir()
    save_file(
        {
            "layers.14.self_attn.q_proj.lora_A.weight": torch.zeros((4, 64)),
        },
        str(dotless_dir / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="frozen L0..L14"):
        TTQ.validate_l15_34_selector_adapter(dotless_dir, kv_split=15)

    # 3) Valid L15..L19 adapter merges cleanly with exact 0.0 L0..L14 drift
    good_dir = tmp_path / "good_l15"
    good_dir.mkdir()
    torch.manual_seed(42)
    la = torch.randn((4, w15_before.shape[1]), dtype=torch.float32) * 0.05
    lb = torch.randn((w15_before.shape[0], 4), dtype=torch.float32) * 0.05
    save_file(
        {
            "base_model.model.model.language_model.layers.15.self_attn.q_proj.lora_A.weight": la,
            "base_model.model.model.language_model.layers.15.self_attn.q_proj.lora_B.weight": lb,
        },
        str(good_dir / "adapter_model.safetensors"),
    )
    (good_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")

    info = TTQ.load_and_merge_l15_34_selector_adapter(model, good_dir)
    assert info["n_l0_14_keys"] == 0
    assert info["merged_modules"] == 1
    assert info["lora_r"] == 4 and info["lora_alpha"] == 8.0

    for k, prev in l0_14_before.items():
        cur = dict(model.named_parameters())[k]
        assert float((cur - prev).abs().max().item()) == 0.0, f"Frozen parameter drifted: {k}"

    expected_w15 = w15_before + 2.0 * (lb @ la)
    w15_after = model.model.layers[15].self_attn.q_proj.weight.detach()
    assert float((w15_after - expected_w15).abs().max().item()) < 1e-5


def test_triton_speculative_grammar_decode_bit_exact_with_sliding_window_overflow_cpu():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")

    import kvhawk.triton_turboquant_attn as TTQ
    from kvhawk.selector_grammar_spec import SelectorJSONGrammar, VocabPrefixIndex

    tok = _ByteTok()
    # sliding_window=16 while prompt is >24 tokens so sliding window overflow is actively exercised!
    model = _make_mini_gemma4(n_layers=10, kv_shared=5, sliding_window=16)
    vidx = VocabPrefixIndex.from_tokenizer(tok)

    prompt_ids = tok.encode('Select relevant blocks from archive map {"bids":[', add_special_tokens=False)
    assert len(prompt_ids) > 24
    cand_bids = [101, 202, 303]
    cand_paths = ["a.py", "b.py", "c.py"]

    # Serial C=1 grammar decode
    cache_s = TTQ.PreallocTurboQuantKVCache(model, max_seq_len=192)
    gram_s = SelectorJSONGrammar(vidx, cand_bids=cand_bids, cand_paths=cand_paths, max_selected=2, max_deps=2)
    res_s = TTQ.triton_speculative_grammar_decode(
        model, cache_s, prompt_ids, grammar=gram_s, max_new_tokens=20, max_draft_k=0, use_bf16_dot=False,
    )

    # Speculative C=8 grammar decode
    cache_p = TTQ.PreallocTurboQuantKVCache(model, max_seq_len=192)
    gram_p = SelectorJSONGrammar(vidx, cand_bids=cand_bids, cand_paths=cand_paths, max_selected=2, max_deps=2)
    res_p = TTQ.triton_speculative_grammar_decode(
        model, cache_p, prompt_ids, grammar=gram_p, max_new_tokens=20, max_draft_k=8, use_bf16_dot=False,
    )

    assert res_p["generated_ids"] == res_s["generated_ids"], (
        f"Speculative C=8 diverged from serial C=1: {res_p['generated_ids']} != {res_s['generated_ids']}"
    )
    raw = '{"bids":[' + res_p["text"]
    parsed = json.loads(raw)
    assert isinstance(parsed.get("bids"), list)
    assert all(b in cand_bids for b in parsed["bids"])
    assert res_p["drafted_tokens"] > 0

    # Multi-wrap stress check (tiny sliding_window=8 crossed multiple times during 40+ token decode)
    model_sw8 = _make_mini_gemma4(n_layers=10, kv_shared=5, sliding_window=8)
    prompt_sw8 = tok.encode('Multi-wrap sliding window stress 0123456789abcdef {"bids":[', add_special_tokens=False)
    c_s2 = TTQ.PreallocTurboQuantKVCache(model_sw8, max_seq_len=256)
    g_s2 = SelectorJSONGrammar(vidx, cand_bids=cand_bids, cand_paths=cand_paths, max_selected=3, max_deps=2)
    r_s2 = TTQ.triton_speculative_grammar_decode(
        model_sw8, c_s2, prompt_sw8, grammar=g_s2, max_new_tokens=40, max_draft_k=0, use_bf16_dot=False,
    )
    c_p2 = TTQ.PreallocTurboQuantKVCache(model_sw8, max_seq_len=256)
    g_p2 = SelectorJSONGrammar(vidx, cand_bids=cand_bids, cand_paths=cand_paths, max_selected=3, max_deps=2)
    r_p2 = TTQ.triton_speculative_grammar_decode(
        model_sw8, c_p2, prompt_sw8, grammar=g_p2, max_new_tokens=40, max_draft_k=8, use_bf16_dot=False,
    )
    assert r_p2["generated_ids"] == r_s2["generated_ids"]
    assert r_p2["forward_passes"] < r_s2["forward_passes"]
