# KVHawk v0.6.0 — Local 26B-A4B System-1 Judge & Unified Gateway Guide

KVHawk v0.6.0 turns a single `24 GB` consumer/edge GPU (such as an `NVIDIA L4 22 GiB` or `RTX 4090`) into an **Open System-1 Judge** running `google/gemma-4-26B-A4B-it` (`text_only`) over pinned read-only `.kvimage` Pool 0 contexts — while keeping the default CPU `kvhawk` package, CLI, daemon, MCP server, and gateway **100% Zero-PyTorch** at import time.

---

## 1. Local Streaming `W4A16/W8A16` 26B-A4B Loading (`12.5–15.4 GiB`)

Never materialize the full `47 GiB` BF16 checkpoint. `load_gemma4_26b_w4a16_streaming(...)` streams safetensors shards one at a time onto GPU, quantizing MoE experts (and optionally attention/shared MLP + `lm_head`) on the fly while keeping all routers and layer norms strictly in BF16:

| Preset | Flags | Weights (GiB) | Peak @ `32K` KV | Peak @ `128K` KV | Recommended Use |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`cfg_A`** | `quant_attn_shared=False, lm_head_bits=16` | `15.44` | `15.61` | `15.96` | Max precision BF16 attention/head, Adaptive-`K` coding (`195 tok/s`) |
| **`cfg_B`** | `quant_attn_shared=True, lm_head_bits=16` | `13.16` | `13.43` | `13.79` | Lean VRAM with BF16 `lm_head` |
| **`cfg_C_untied`** | `quant_attn_shared=True, lm_head_bits=8, tied_lm_head=False` | **`13.85`** | **`14.17`** | **`14.52`** | **Default System-1 Judge & fastest `1x1` (`44.91 tok/s` L4)** |
| **`cfg_C_tied`** | `quant_attn_shared=True, lm_head_bits=8, tied_lm_head=True` | **`12.48`** | **`12.84`** | **`13.20`** | Minimum VRAM footprint (`~9.5 GiB` free on 24 GB GPU) |

```python
import torch
from transformers import AutoTokenizer
from kvhawk.block_speculation import SharedCudaGraphPoolManager, TwoPointerModelKVCache
from kvhawk.gemma4_26b_engine import Gemma4System1Runner, load_gemma4_26b_w4a16_streaming
from kvhawk.system1_judge import System1JudgeEngine

device = torch.device("cuda:0")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
model, stats = load_gemma4_26b_w4a16_streaming(
    "google/gemma-4-26B-A4B-it",
    group_size=128,
    quant_attn_shared=True,
    lm_head_bits=8,
    tied_lm_head=False,
    dtype=torch.bfloat16,
    device=device,
)

# One single shared CUDA graph pool across decode (C in {1,5,9,17,33}) and judge (1q, 16q)
pool_mgr = SharedCudaGraphPoolManager(
    pool_handle=torch.cuda.graph_pool_handle(),
    enable_cuda_graph=True,
)
cache = TwoPointerModelKVCache(model, pool0_slabs={}, codecs={}, pool1_mode="packed", k_eq_v=True)
runner = Gemma4System1Runner(model, cache, graph_pool_manager=pool_mgr)
judge = System1JudgeEngine(
    forward_backend=runner,
    tokenizer=tokenizer,
    quant_mode="w4a16_all",
    lm_head_mode="w8a16_untied",
    use_cuda_graph=True,
    graph_pool=pool_mgr.pool_handle,
    extract_layer_offset=-8,
)
```

### Opt-In `LowRAM` `pure3b_lloyd_max` KV Mode

For bandwidth-bound paging or `LowRAM` deployments, pass `k_codec_mode="pure3b_lloyd_max"` (pure 3-bit 8-centroid Lloyd-Max with zero QJL sign plane). On live L4 silicon it achieves exact parity with `2b_qjl` (`8/8` strict exact on E2B Hunt-3 including `HTTP_100_CONTINUE`, and `64K` needle QA on `26B-A4B`) while accelerating `128K` RoPE repack by `1.35x–1.55x` (`3.82 ms` E2B, `7.94–9.17 ms` 26B).

---

## 2. Open System-1 `/v1/judge` Endpoint (`Bool` / `Choice` / `Score` / `Batch`)

`/v1/judge` executes **zero-CoT single-pass** calibrated judgments over pinned read-only Pool 0 KV slabs using:
- **Vocabulary-sliced `lm_head.weight[answer_ids]`** (`~56 KB` reads vs `0.74–1.48 GB` full vocab)
- **Block-diagonal Pool 1 causal masking** (`1..32` questions in one pass, verified `0.0` adversarial cross-question bleed)
- **Read-only `L-8` hop-probe tap** emitting `(p_sufficient, p_hop_flips, p_escalate)` with `0.0` logit mutation
- **Post-hoc scalar temperature calibration** (`fit_temperature_calibration`, verified `ECE = 0.02906` at `95.5%` accuracy on the 300-case real agent-decision suite)

### HTTP Request (`POST /v1/judge`)

```json
{
  "erratum_mode": "salient",
  "max_erratum_tokens": 32,
  "include_l8_probe": true,
  "questions": [
    {
      "question_id": "auth_check_01",
      "mode": "bool",
      "prompt": "Does handle_write enforce constant-time admin RBAC without bypass flags?",
      "choices": ["yes", "no"]
    },
    {
      "question_id": "triage_02",
      "mode": "choice",
      "prompt": "Select the primary root cause for the mmap RSS leak.",
      "choices": ["memory_leak", "deadlock", "off_by_one", "null_deref"]
    },
    {
      "question_id": "sufficiency_03",
      "mode": "score",
      "prompt": "Rate patch and test evidence sufficiency (0=broken, 4=complete+verified).",
      "choices": ["0", "1", "2", "3", "4"],
      "scale_min": 0.0,
      "scale_max": 4.0
    }
  ]
}
```

### Best Practices for Zero-CoT Single-Token Judgments
1. **Use distinct single-token answer IDs:** For multi-word choices that share prefixes (e.g. `TLS1.2` vs `TLS1.3`), map options to single letters (`A`, `B`, `C`, `D`) and pass explicit `answer_token_ids` to avoid first-token collisions.
2. **Anchor `score` rubrics (`0..4`):** Include concise definitions for each scale point (`0` through `4`); on live `26B-A4B`, anchoring all 5 points lifted `score` accuracy from `59.7%` to `100.0%`.
3. **Calibrate once on a stratified validation split:** Call `judge.calibrate(val_logits, val_labels)` (pure NumPy, zero PyTorch) before enabling automated routing thresholds.

---

## 3. Gear-1 Zero-Copy DMA Block Resolution (`POST /v1/dma/blocks`)

Instead of serializing bulky raw code blocks across processes, System-1 emits compact block handles (`DMABlockRef`) resolved in `< 0.1 ms` directly over `MmapSnapshot` (`memoryview` zero-copy) with strict `.kvlayer` tombstone filtering and tenant isolation:

```json
POST /v1/dma/blocks
{
  "block_ids": [1042, 1088, 2015],
  "include_text": false,
  "allow_tombstoned": false
}
```

- Cross-tenant blocks are strictly hidden (reported in `missing_block_ids` with zero metadata/tombstone/hash leakage).
- Tombstoned `.kvlayer` blocks are excluded by default (`tombstoned_skipped`) unless `allow_tombstoned: true` is explicitly requested.

---

## 4. Salient `.kvlayer` Errata for Zero-CoT Overrides (`arXiv:2606.17107`)

When a `.kvlayer` delta tombstones or updates a block pinned in read-only Pool 0, **dry factual notes fail under zero-CoT single-pass attention** (`7.81%–25.00%` live accuracy on `26B-A4B`), because the base Pool 0 context prior dominates single-step logits.

Always use `erratum_mode="salient"` (the v0.6.0 default, strictly capped at `<= 32` tokens):

```python
from kvhawk.kv_context_api import KVContextSession

sess = KVContextSession(session_id="repo_hotfix")
sess.register_kvimage("base_cfg", [{"block_id": "1012", "text": "tls_min_version = TLS1.2"}])
sess.apply_delta(
    "hotfix_tls13",
    tombstones=[{"block_id": "1012", "replacement_value": "TLS1.3"}],
    replacement_blocks=[{"block_id": "5012", "text": "tls_min_version = TLS1.3"}],
)
err = sess.build_active_erratum(mode="salient", max_tokens=32)
assert err.token_count <= 32
# err.text -> "[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK 1012: TRUE/ACTIVE VALUE IS TLS1.3. IGNORE SUPERSEDED TEXT.]"
```

On live `NVIDIA L4`, `salient` lifted zero-CoT override accuracy from `0.00%` (`none`) / `7.81%` (`dry`) to **`100.00%` (`64/64`)** on `unseen64` with `0` stale leaks.

---

## 5. Three-Mode `UnifiedAIGateway` (`POST /v1/chat/completions`, `POST /v1/messages`)

`UnifiedAIGateway` (`kvhawk.gateway`) sits behind OpenAI-compatible and Anthropic-compatible routes with **Zero-PyTorch default imports** and three deployment modes:

| Mode | Behavior | Outbound Network |
| :--- | :--- | :---: |
| **`local_only`** *(air-gapped default)* | Resolves 100% locally via System-1 judge + Gear-1 DMA; blocks all upstream frontier calls | **None** |
| **`managed_hybrid`** | System-1 judges `(p_sufficient, p_escalate)` in single pass; handles routine turns locally and escalates only genuinely hard turns with compact DMA slices + salient erratum | **Escalated turns only** (`99.79%` token cut verified on 100-turn replay) |
| **`byok_cloud`** | Forwards compact DMA-sliced context + salient errata to user-supplied OpenAI/Anthropic API keys | **User-configured BYOK** |

```python
from kvhawk.gateway import GatewayConfig, UnifiedAIGateway

cfg = GatewayConfig(
    mode="managed_hybrid",
    p_escalate_threshold=0.50,
    p_sufficient_threshold=0.50,
    erratum_mode="salient",
    max_erratum_tokens=32,
)
with UnifiedAIGateway(config=cfg, judge_engine=judge, session=sess, managed_client=upstream_fn) as gw:
    resp = gw.handle_openai_chat({
        "model": "kvhawk-hybrid",
        "messages": [{"role": "user", "content": "Verify active TLS policy for module_12."}],
    })
```

> **Security & Compatibility Note:** All 8 existing MCP agent tools in `kvhawk.mcp_server` remain intact alongside the new `kvhawk_judge` and `kvhawk_dma_blocks` tools. Lazy HTTP server initialization defaults strictly to `local_only` so no external API is ever contacted unless explicitly configured.
