#!/usr/bin/env python3
"""Phase 1 — Active Multi-Hop 4K KV Paging Loop vs One-Shot 32K Stuffing (Same-GPU Head-to-Head).

Evaluates on the EXACT same GPU (live routing + cold NVMe read + fused Triton RoPE paging + decode,
zero cross-GPU conflation, zero new weights using frozen `adapter_kvhawk_e2b_stitch_v1`):
  1. Frozen 8-Query Gate B Suite (`gate_b_qa_1b_suite.json`):
     - Arm GB-1: One-Shot 32K Global-Only (`tail_sliding_window=False`, `32768` bucket — reproduces b223583 6/8)
     - Arm GB-2: One-Shot 32K + Sliding Tail (`tail_sliding_window=True`, `32768` bucket — HEAD 7b61863 baseline)
     - Arm GB-3: Active 2-to-3 Hop 4K Global-Only (`tail_sliding_window=False`, `4096` bucket — isolates 31K->4K dilution)
     - Arm GB-4: Active 2-to-3 Hop 4K + Sliding Tail (`tail_sliding_window=True`, `4096` bucket — Phase 1 primary)
  2. Newly Frozen, Zero-Leakage 32-Query Multi-Hop Code Stress Suite (`phase1_multihop_code_32_suite.json`):
     - Arm MH-1: One-Shot 32K + Sliding Tail (`top_k=64` live route -> `32768` bucket -> decode)
     - Arm MH-2: Active 2-to-3 Hop 4K + Sliding Tail (`4096` bucket swap per hop -> decode)
     - Exact paired two-sided McNemar test for statistical significance (`p < 0.05`).
  3. Kill Flag #4 — Raw BF16 4K Control:
     - Runs on EVERY missed query from GB-3/GB-4/MH-2 plus all 5 hex queries & Gate B to cleanly
       isolate `ROUTING_MISS` vs `KV_3BIT_QUANT_NOISE` vs `E2B_2B_DECODE_CAPACITY`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.dynamometer.harness import (  # noqa: E402
    DEFAULT_SUITES_DIR,
    format_latency_stats,
    get_process_rss_gib,
    load_verified_suite,
    normalize_answer,
    verify_frozen_manifests,
)
from kvhawk.multihop_4k import (  # noqa: E402
    ACTIVE_KV_BUCKET_TOKENS,
    DEFAULT_MAX_BLOCK_TOKENS,
    ActiveMultiHop4KController,
    DecodeStepResult,
    WorkspaceRetrieverAdapter,
    is_literal_grounded_in_blocks,
    mcnemar_exact_two_sided_p,
    normalize_literal_answer,
    select_fixed_bucket_4k,
)


def log(*args: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def verify_phase1_manifest(suites_dir: Path = DEFAULT_SUITES_DIR) -> tuple[str, dict[str, Any]]:
    """Verify `MANIFEST_PHASE1.sha256` and load `phase1_multihop_code_32_suite.json`."""
    man_p = Path(suites_dir) / "MANIFEST_PHASE1.sha256"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing Phase 1 manifest: {man_p}")
    lines = [ln.strip() for ln in man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"Unexpected MANIFEST_PHASE1.sha256 entries: {len(lines)}")
    exp_sha, fname = lines[0].split(None, 1)
    fpath = Path(suites_dir) / fname.strip().lstrip("*")
    actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest().lower()
    if actual_sha != exp_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {actual_sha}")
    data = json.loads(fpath.read_text(encoding="utf-8"))
    data["_verified_sha256"] = actual_sha
    return actual_sha, data


def drop_pagecache_file(path: Path) -> None:
    if hasattr(os, "posix_fadvise"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def discover_fivepack_specs(fivepack_dir: Path) -> list[tuple[str, Path]]:
    """Locate the 5 real code cartridges (`ai-infra`, `databases-core`, `kubernetes`, `linux-core`, `polyglot-stdlib`)."""
    root = Path(fivepack_dir)
    if (root / "images").is_dir():
        root = root / "images"
    specs: list[tuple[str, Path]] = []
    for cname in ("ai-infra", "databases-core", "kubernetes", "linux-core", "polyglot-stdlib"):
        cparent = root / cname
        if not cparent.is_dir():
            continue
        subs = sorted(p for p in cparent.iterdir() if p.is_dir() and (p / "cache_manifest.json").is_file())
        if subs:
            specs.append((cname, subs[-1]))
    if len(specs) < 4:
        raise FileNotFoundError(f"Expected 5-pack cartridges under {fivepack_dir}, found {specs}")
    return specs


def measure_isolated_zero_torch_cpu_rss(cartridge_specs: list[tuple[str, Path]], sample_queries: list[str]) -> dict[str, Any]:
    """Measure isolated Zero-PyTorch CPU RSS in a clean subprocess mounting all 5 cartridges."""
    probe_specs = [(cn, str(cd)) for cn, cd in cartridge_specs]
    code = (
        "import json, sys; sys.path.insert(0, %r); "
        "from kvhawk.workspace import KVHawkWorkspace; "
        "import kvhawk.multihop_4k as m4k; "
        "ws = KVHawkWorkspace(mode='hybrid_cpu', dense_model='Xenova/bge-small-en-v1.5', reranker='none', "
        "max_open_shards=8, level0_top_m=5, level0_shard_threshold=4); "
        "[ws.mount_image(n, p, namespace=n, verify=False) for n, p in %r]; "
        "[ws.locate(q, top_k=16, rerank=False) for q in %r]; "
        "[ws.find_symbol('GGML_CUDA_CC_BLACKWELL', top_k=4)]; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'triton' not in sys.modules, 'triton leaked!'; "
        "rss = [int(l.split()[1]) for l in open('/proc/self/status') if l.startswith('VmRSS:')][0] / (1024.0**2); "
        "print(json.dumps({'zero_torch_cpu_rss_gib': round(rss, 4), 'open_mounts': ws.blocks.open_mount_count()})); "
        "ws.close()"
        % (str(_SRC), probe_specs, sample_queries)
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=180)
    for ln in reversed(out.strip().splitlines()):
        if ln.startswith("{"):
            return json.loads(ln)
    raise RuntimeError(f"Failed to parse Zero-PyTorch RSS output: {out}")


class FusedTritonKVEngine:
    """Shared Gemma-4 E2B (`stitch-v1`) GPU engine supporting BOTH 32K one-shot, 4K active paging, and Raw BF16 4K control."""

    def __init__(self, adapter_dir: Path, nvme_cache_dir: Path) -> None:
        import torch
        from huggingface_hub import snapshot_download
        import peft.import_utils as _peft_iu
        import peft.tuners.lora.torchao as _peft_tao
        _peft_iu.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
        from peft import PeftModel
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM

        import gemma4_1m_yarn_delta_pt as YD
        import gemma4_turboquant_paging_pt as TQ
        import stage2_nope_kv_router as S2
        import triton_turboquant_attn as TTQ
        from fused_rope_paging import (
            KV_SEQ_BUCKETS,
            fused_rope_repack_keys_triton,
            page_packed_blocks_into_triton_cache_fused,
            warmup_fixed_bucket_triton_kernels,
        )

        self.torch = torch
        self.YD = YD
        self.TQ = TQ
        self.S2 = S2
        self.TTQ = TTQ
        self.KV_SEQ_BUCKETS = KV_SEQ_BUCKETS
        self.page_fused_fn = page_packed_blocks_into_triton_cache_fused

        self.nvme_dir = Path(nvme_cache_dir)
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda")
        self.gpu_name = torch.cuda.get_device_name(0)
        self.vram_total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 2)

        e2b_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
        log(f"Loading {e2b_id} + {adapter_dir.name} on {self.gpu_name} ({self.vram_total_gib} GiB)")
        e2b_dir = str(Path(e2b_id)) if Path(e2b_id).is_dir() else snapshot_download(e2b_id, local_files_only=False)
        self.tk = Tokenizer.from_file(f"{e2b_dir}/tokenizer.json")
        self.bos_id = int(self.tk.token_to_id("<bos>") or 2)
        self.turn_end_id = int(self.tk.token_to_id("<turn|>") or 106)
        self.c_pre = "<|turn>user\n"
        self.c_post = "<turn|>\n<|turn>model\n"
        self.hdr_ids = [self.bos_id] + self.tk.encode(
            f"{self.c_pre}Answer concisely using the code archive below.\n--- ARCHIVE ---\n",
            add_special_tokens=False,
        ).ids

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base_model = AutoModelForCausalLM.from_pretrained(e2b_dir, dtype=dtype, device_map={"": 0})
        if adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").is_file():
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
            self.adapter_used = adapter_dir.name
        else:
            self.model = base_model
            self.adapter_used = "base_e2b_no_adapter"
        self.model.eval()

        self.tm = YD.get_text_model(self.model)
        self.tc = self.tm.config
        self.kv_split = YD.get_kv_split_index(self.model)
        self.n_layers = int(self.tc.num_hidden_layers)
        self.softcap = getattr(self.tc, "final_logit_softcapping", None)
        self.global_lis = [li for li in range(self.kv_split) if self.tc.layer_types[li] == "full_attention"]
        self.hd = int(self.tm.layers[self.global_lis[0]].self_attn.head_dim)
        self.nope = torch.ones((self.hd,), dtype=torch.bool, device=self.device)
        self.codecs = {
            li: TQ.TurboQuantCodec(self.hd, k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=self.device)
            for li in self.global_lis
        }

        h_t = torch.tensor([self.hdr_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            ho = S2.extract_batched_l14_features(self.model, h_t, torch.ones_like(h_t), self.nope, return_kv=True)
        self.hdr_kv = {
            li: (ho["kv_global_pre"][li][0][0].cpu().contiguous(), ho["kv_global_pre"][li][1][0].cpu().contiguous())
            for li in self.global_lis
        }
        self.persistent_cache = TTQ.PreallocTurboQuantKVCache(
            self.model, k_mse_bits=2, v_mse_bits=3, max_seq_len=36864
        )

        # Warm ALL 4 fixed Triton buckets (4096/8192/16384/32768) once at boot!
        self.warmup_report = warmup_fixed_bucket_triton_kernels(
            self.model, self.hdr_kv, self.global_lis, self.codecs, self.persistent_cache,
            buckets=KV_SEQ_BUCKETS, use_bf16_dot=False,
        )
        log("TRITON_BUCKET_WARMUP:", json.dumps(self.warmup_report))

        # GPU bit-exactness check on 4096 bucket padding
        with torch.no_grad():
            li0 = self.global_lis[0]
            cd0 = self.codecs[li0]
            h_kv0 = int(self.persistent_cache.h_kv[li0])
            k_syn = torch.randn((1, h_kv0, 123, self.hd), dtype=torch.float32, device=self.device)
            kp_syn = cd0.quantize_keys(k_syn)
            p_syn = torch.arange(0, 123, dtype=torch.long, device=self.device).unsqueeze(0)
            c_syn, s_syn = self.tm.rotary_emb(
                torch.empty((1, 123, 1), dtype=torch.bfloat16, device=self.device), p_syn, "full_attention"
            )
            out_u = fused_rope_repack_keys_triton(
                kp_syn["idx_p"], kp_syn["qjl_p"], kp_syn["k_norm"], kp_syn["r_norm"], c_syn, s_syn, cd0, bucket_pad=False
            )
            out_p = fused_rope_repack_keys_triton(
                kp_syn["idx_p"], kp_syn["qjl_p"], kp_syn["k_norm"], kp_syn["r_norm"], c_syn, s_syn, cd0, bucket_pad=True
            )
            torch.cuda.synchronize()
            assert int((out_u["idx_p"] != out_p["idx_p"]).sum().item()) == 0
            assert int((out_u["qjl_p"] != out_p["qjl_p"]).sum().item()) == 0
            assert float((out_u["k_norm"].float() - out_p["k_norm"].float()).abs().max().item()) == 0.0
            assert float((out_u["r_norm"].float() - out_p["r_norm"].float()).abs().max().item()) == 0.0
        self.gpu_bucket_pad_exact_diff = 0.0
        log("GPU_BUCKET_PAD_BIT_EXACT_PARITY: 0.0 diff verified!")

        # Warm BF16 SDPA path once (untimed) for Kill Flag #4 control
        self._supports_logits_to_keep = True
        with torch.inference_mode():
            w_ids = torch.tensor([self.hdr_ids + [100] * 512], dtype=torch.long, device=self.device)
            try:
                w_out = self.model(input_ids=w_ids, use_cache=True, logits_to_keep=1)
            except TypeError:
                self._supports_logits_to_keep = False
                w_out = self.model(input_ids=w_ids, use_cache=True)
            _ = self.model(
                input_ids=torch.tensor([[100]], dtype=torch.long, device=self.device),
                past_key_values=w_out.past_key_values,
                use_cache=True,
            )
            del w_out, w_ids
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Offline pre-compiled 3-bit Pre-RoPE block cache (simulates NVMe cartridge store cleanly!)
        self.max_block_tokens = int(DEFAULT_MAX_BLOCK_TOKENS)
        self._block_kv_cache: dict[str, tuple[list[int], dict[int, dict[str, np.ndarray]]]] = {}
        self._blob_counter = 0

    def count_tokens(self, text: str) -> int:
        return len(self.tk.encode(text, add_special_tokens=False).ids)

    def truncate_block_text(self, text: str) -> str:
        """Return the exact decoded text surviving the `[:max_block_tokens]` precompiler cap (for honest grounding checks)."""
        ids = self.tk.encode(text, add_special_tokens=False).ids
        if len(ids) <= self.max_block_tokens:
            return text
        return self.tk.decode(ids[: self.max_block_tokens], skip_special_tokens=False)

    def _ensure_blocks_precompiled(self, texts: list[str]) -> list[tuple[list[int], dict[int, dict[str, np.ndarray]]]]:
        """Offline pre-compile any unseen blocks into 3-bit Pre-RoPE KV (untimed; simulates Tier-3 NVMe archive)."""
        torch = self.torch
        missing_keys: list[str] = []
        missing_toks: list[list[int]] = []
        keys: list[str] = []

        for t in texts:
            k = hashlib.sha256(t.encode("utf-8", errors="ignore")).hexdigest()[:24]
            keys.append(k)
            if k not in self._block_kv_cache and k not in missing_keys:
                missing_keys.append(k)
                toks = self.tk.encode(t, add_special_tokens=False).ids[: self.max_block_tokens]
                if not toks:
                    toks = [2]
                missing_toks.append(toks)

        if missing_keys:
            with torch.no_grad():
                for s0 in range(0, len(missing_toks), 16):
                    grp_keys = missing_keys[s0 : s0 + 16]
                    grp_toks = missing_toks[s0 : s0 + 16]
                    grp = [[self.bos_id] + s for s in grp_toks]
                    ml = max(len(x) for x in grp)
                    bt = torch.zeros((len(grp), ml), dtype=torch.long, device=self.device)
                    bm = torch.zeros((len(grp), ml), dtype=torch.long, device=self.device)
                    for ri, x in enumerate(grp):
                        bt[ri, : len(x)] = torch.tensor(x, dtype=torch.long, device=self.device)
                        bm[ri, : len(x)] = 1
                    bo = self.S2.extract_batched_l14_features(self.model, bt, bm, self.nope, return_kv=True)
                    for ri, (k_hex, toks) in enumerate(zip(grp_keys, grp_toks)):
                        ln = len(toks) + 1
                        per_layer: dict[int, dict[str, np.ndarray]] = {}
                        for li in self.global_lis:
                            kp = self.codecs[li].quantize_keys(bo["kv_global_pre"][li][0][ri : ri + 1, :, 1:ln, :])
                            vp = self.codecs[li].quantize_values(bo["kv_global_pre"][li][1][ri : ri + 1, :, 1:ln, :])
                            per_layer[li] = {
                                "k_idx": kp["idx_p"].cpu().numpy(),
                                "k_qjl": kp["qjl_p"].cpu().numpy(),
                                "k_norm": kp["k_norm"].cpu().numpy(),
                                "r_norm": kp["r_norm"].cpu().numpy(),
                                "v_idx": vp["idx_p"].cpu().numpy(),
                                "v_norm": vp["v_norm"].cpu().numpy(),
                            }
                        self._block_kv_cache[k_hex] = (toks, per_layer)

        return [self._block_kv_cache[k] for k in keys]

    def _reset_cache_with_header_only(self) -> Any:
        """Reset `persistent_cache` with ONLY the short RoPE'd archive header (used when 1 block goes straight to sliding tail)."""
        torch = self.torch
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        cache = self.persistent_cache
        h_len = int(self.hdr_kv[self.global_lis[0]][0].shape[1])
        for li in self.global_lis:
            cache._ensure_cap(li, ACTIVE_KV_BUCKET_TOKENS + 512)
            cache.layer_len[li] = 0
        cache.slide_k.clear()
        cache.slide_v.clear()
        cache.seq_len = 0

        pos_ids = torch.arange(0, h_len, dtype=torch.long, device=self.device).unsqueeze(0)
        dummy_h = torch.empty((1, h_len, 1), dtype=torch.bfloat16, device=self.device)
        cos_f, sin_f = self.tm.rotary_emb(dummy_h, pos_ids, "full_attention")
        for li in self.global_lis:
            hk = self.hdr_kv[li][0].unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
            hv = self.hdr_kv[li][1].unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
            hk_rot = apply_rotary_pos_emb(
                hk.transpose(1, 2), cos_f, sin_f, unsqueeze_dim=2
            ).transpose(1, 2)
            cache.update(li, hk_rot, hv)
            cache.layer_len[li] = h_len
        cache.seq_len = h_len
        return cache

    def page_and_decode(
        self,
        blocks: list[dict[str, Any]],
        question_prompt: str,
        *,
        active_kv_budget: int = ACTIVE_KV_BUCKET_TOKENS,
        tail_sliding_window: bool = True,
        max_new_tokens: int = 24,
        buckets: tuple[int, ...] | None = None,
    ) -> DecodeStepResult:
        """Real cold NVMe `.kv3` read -> fused Triton RoPE page-in -> Triton Split-K decode!"""
        torch = self.torch
        if buckets is not None:
            use_buckets = buckets
        elif int(active_kv_budget) <= ACTIVE_KV_BUCKET_TOKENS:
            use_buckets = (ACTIVE_KV_BUCKET_TOKENS,)
        else:
            use_buckets = self.KV_SEQ_BUCKETS

        q_full = f"{question_prompt}{self.c_post}" if not question_prompt.endswith(self.c_post) else question_prompt
        q_ids = self.tk.encode(q_full, add_special_tokens=False).ids

        # Relevance-nearest ordering: highest-ranked block (`blocks[0]`) placed closest to Question!
        ordered_texts = [str(b.get("text", "")) for b in reversed(blocks) if str(b.get("text", "")).strip()]
        if not ordered_texts:
            ordered_texts = ["// empty retrieval\n"]

        compiled = self._ensure_blocks_precompiled(ordered_texts)
        # Strictly enforce `active_kv_budget` by dropping lowest-rank blocks from the front if needed
        max_blk_budget = max(64, int(active_kv_budget) - len(self.hdr_ids) - len(q_ids))
        while len(compiled) > 1 and sum(len(it[0]) for it in compiled) > max_blk_budget:
            compiled = compiled[1:]

        if tail_sliding_window:
            paged_items = compiled[:-1]
            tail_blk_ids = list(compiled[-1][0])
        else:
            paged_items = compiled
            tail_blk_ids = []

        tot_blk_toks = sum(len(it[0]) for it in paged_items)
        cold_nvme_ms = 0.0

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize()
        if paged_items:
            # Assemble contiguous NVMe `.kv3` blob for the paged blocks and evict OS pagecache!
            self._blob_counter += 1
            blob_p = self.nvme_dir / f"hop_{self._blob_counter}.kv3"
            parts_meta: list[tuple[int, str, tuple[int, ...], str, int, int]] = []
            raw_blob = bytearray()

            for li in self.global_lis:
                for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm"):
                    arr = np.concatenate([it[1][li][name] for it in paged_items], axis=2)
                    b = arr.tobytes()
                    parts_meta.append((li, name, arr.shape, str(arr.dtype), len(raw_blob), len(b)))
                    raw_blob.extend(b)
            blob_p.write_bytes(bytes(raw_blob))
            drop_pagecache_file(blob_p)

            # 1) REAL cold NVMe read
            t_nv0 = time.perf_counter()
            cold_bytes = blob_p.read_bytes()
            cold_nvme_ms = (time.perf_counter() - t_nv0) * 1000.0
            blob_p.unlink(missing_ok=True)

            # 2) REAL H2D + Track 2 Fused Triton Kronecker-FWHT Virtual-RoPE Repack into PreallocTurboQuantKVCache
            torch.cuda.synchronize()
            t_pg0 = time.perf_counter()
            layer_gpu: dict[int, dict[str, Any]] = {li: {} for li in self.global_lis}
            for li, name, shp, dt_s, off_b, _ in parts_meta:
                arr = np.frombuffer(cold_bytes, dtype=np.dtype(dt_s), count=int(np.prod(shp)), offset=off_b).reshape(shp)
                layer_gpu[li][name] = torch.from_numpy(arr.copy()).to(device=self.device, non_blocking=True)
            torch.cuda.synchronize()
            cache_q = self.page_fused_fn(
                self.model,
                self.hdr_kv,
                layer_gpu,
                tot_blk_toks,
                self.global_lis,
                self.codecs,
                cache=self.persistent_cache,
                bucket_pad=True,
                buckets=use_buckets,
            )
            torch.cuda.synchronize()
            page_in_ms = (time.perf_counter() - t_pg0) * 1000.0
        else:
            # Single-block retrieval with `tail_sliding_window=True`: keep it in full BF16 sliding-window tail!
            t_pg0 = time.perf_counter()
            cache_q = self._reset_cache_with_header_only()
            torch.cuda.synchronize()
            page_in_ms = (time.perf_counter() - t_pg0) * 1000.0

        # 3) REAL Triton prefill (tail sliding block + prompt) + Split-K decode
        qp_ids = tail_blk_ids + q_ids
        total_ctx_tokens = len(self.hdr_ids) + tot_blk_toks + len(qp_ids)
        assert total_ctx_tokens <= int(active_kv_budget), (
            f"Active KV exceeded budget: {total_ctx_tokens} > {active_kv_budget}"
        )
        bucket_used = select_fixed_bucket_4k(total_ctx_tokens, max(use_buckets)) if max(use_buckets) == 4096 else (
            next((b for b in sorted(use_buckets) if total_ctx_tokens <= b), max(use_buckets))
        )

        t_dec0 = time.perf_counter()
        with torch.no_grad():
            p_t = torch.tensor([qp_ids], dtype=torch.long, device=self.device)
            st = self.TTQ.prefill_into_cache_triton(
                self.model, p_t, cache_q, chunk_size=2048, need_final_logits_state=True, use_bf16_dot=False
            )
            h_last, skv, pli_l, pe_l = st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"]
            gen: list[int] = []
            seen_nonws = False
            for _ in range(int(max_new_tokens)):
                h_top = self.TTQ._run_upper_single_triton(
                    self.tm, self.tc, self.kv_split, self.n_layers, h_last, skv, pli_l, pe_l, use_bf16_dot=False
                )
                nxt = int(torch.argmax(self.TTQ._compute_lm_logits(self.model, h_top, self.softcap)[0, 0]).item())
                gen.append(nxt)
                if nxt == self.turn_end_id:
                    break
                tok_s = self.tk.decode([nxt], skip_special_tokens=True)
                if tok_s.strip():
                    seen_nonws = True
                if seen_nonws and "\n" in tok_s:
                    break
                h_last, skv, pli_l, pe_l = self.TTQ._run_chunk_lower_triton(
                    self.tm,
                    self.tc,
                    self.kv_split,
                    cache_q,
                    torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                    start_pos=cache_q.seq_len,
                    need_shared_kv=True,
                    use_bf16_dot=False,
                )
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        peak_vram_gib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))
        out_text = self.tk.decode(gen, skip_special_tokens=True)

        return DecodeStepResult(
            text=out_text,
            paged_3bit_tokens=tot_blk_toks,
            tail_sliding_tokens=len(tail_blk_ids),
            total_context_tokens=total_ctx_tokens,
            triton_bucket=bucket_used,
            io_ms=cold_nvme_ms,
            page_in_ms=page_in_ms,
            decode_ms=decode_ms,
            peak_vram_gib=peak_vram_gib,
        )

    def decode_raw_bf16_control(
        self,
        blocks: list[dict[str, Any]],
        question_prompt: str,
        *,
        max_new_tokens: int = 24,
    ) -> dict[str, Any]:
        """Kill Flag #4 Raw BF16 Control on the EXACT same 4K blocks + prompt (zero 3-bit KV quantization)."""
        torch = self.torch
        ordered_texts = [str(b.get("text", "")) for b in reversed(blocks) if str(b.get("text", "")).strip()]
        ctx_ids: list[int] = list(self.hdr_ids)
        for txt in ordered_texts:
            ctx_ids.extend(self.tk.encode(txt, add_special_tokens=False).ids[: self.max_block_tokens])
        q_full = f"{question_prompt}{self.c_post}" if not question_prompt.endswith(self.c_post) else question_prompt
        full_ids = ctx_ids + self.tk.encode(q_full, add_special_tokens=False).ids

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            extra_kw = {"logits_to_keep": 1} if self._supports_logits_to_keep else {}
            out = self.model(input_ids=inp, use_cache=True, **extra_kw)
            pkv = out.past_key_values
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        gen: list[int] = []
        with torch.inference_mode():
            nxt = int(torch.argmax(last_logits[0]).item())
            gen.append(nxt)
            for _ in range(int(max_new_tokens) - 1):
                if nxt == self.turn_end_id:
                    break
                od = self.model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = od.past_key_values
                nxt = int(torch.argmax(od.logits[0, -1]).item())
                gen.append(nxt)
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        peak_vram_gib = float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3))
        del pkv, inp, last_logits
        torch.cuda.empty_cache()

        raw_pred = self.tk.decode(gen, skip_special_tokens=True)
        return {
            "raw_pred": raw_pred,
            "pred": normalize_literal_answer(raw_pred),
            "total_tokens": len(full_ids),
            "bf16_prefill_ms": round(prefill_ms, 2),
            "bf16_decode_ms": round(decode_ms, 2),
            "bf16_total_ms": round(prefill_ms + decode_ms, 2),
            "peak_vram_gib": round(peak_vram_gib, 4),
        }


def run_oneshot_32k_suite(
    engine: FusedTritonKVEngine,
    retriever: WorkspaceRetrieverAdapter,
    items: list[dict[str, Any]],
    *,
    arm_name: str,
    tail_sliding_window: bool,
    use_symbol_query: bool = False,
    fixed_packets_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run One-Shot 32K stuffing (`top_k=64` -> `32768` fixed Triton bucket -> decode) on a query list."""
    rows: list[dict[str, Any]] = []
    honest_misses: list[dict[str, Any]] = []
    peak_vram = 0.0

    for it in items:
        gold = normalize_answer(str(it["val"]))
        tgt_sym = str(it.get("target_sym", it["sym"]))
        tgt_rp = str(it["target_rel_path"])

        if fixed_packets_by_id is not None and it["id"] in fixed_packets_by_id:
            pkt = fixed_packets_by_id[it["id"]]
            route_ms = float(pkt.get("route_ms", 0.0))
            blocks = [
                {"bid": idx, "rel_path": rp, "text": txt}
                for idx, (rp, txt) in enumerate(zip(pkt["routed_paths"][:64], pkt["routed_texts"][:64]))
            ]
        else:
            q_route = str(it["sym"]) if use_symbol_query else str(it["query"])
            t_r0 = time.perf_counter()
            blocks = retriever.locate(q_route, top_k=64, expand_graph=True, rerank=False)[:64]
            route_ms = (time.perf_counter() - t_r0) * 1000.0

        fed_blocks = [{"rel_path": b.get("rel_path", ""), "text": engine.truncate_block_text(str(b.get("text", "")))} for b in blocks]
        needle_in_top64 = is_literal_grounded_in_blocks(gold, fed_blocks, focus_symbol=tgt_sym)
        prompt = f"\n--- END ARCHIVE ---\nQuestion: {it['query']} Reply with ONLY the exact value."
        dec = engine.page_and_decode(
            blocks,
            prompt,
            active_kv_budget=32768,
            tail_sliding_window=tail_sliding_window,
            max_new_tokens=16,
            buckets=engine.KV_SEQ_BUCKETS,
        )
        pred = normalize_literal_answer(dec.text)
        ok_em = pred == gold
        ok_sub = gold in pred if gold else False
        e2e_ms = route_ms + dec.io_ms + dec.page_in_ms + dec.decode_ms
        peak_vram = max(peak_vram, dec.peak_vram_gib)

        row = {
            "id": it["id"],
            "kind": it.get("kind", "gate_b_1hop"),
            "is_hex": bool(it.get("is_hex", gold.lower().startswith("0x"))),
            "entry_sym": it.get("entry_sym", it["sym"]),
            "target_sym": tgt_sym,
            "target_rel_path": tgt_rp,
            "gold": gold,
            "pred": pred[:80],
            "ok_em": ok_em,
            "ok_sub": ok_sub,
            "target_in_context": needle_in_top64,
            "n_blocks": len(blocks),
            "routed_tokens": dec.paged_3bit_tokens + dec.tail_sliding_tokens,
            "paged_3bit_tokens": dec.paged_3bit_tokens,
            "tail_sliding_tokens": dec.tail_sliding_tokens,
            "triton_bucket": dec.triton_bucket,
            "route_ms": round(route_ms, 2),
            "io_ms": round(dec.io_ms, 2),
            "page_in_ms": round(dec.page_in_ms, 2),
            "decode_ms": round(dec.decode_ms, 2),
            "e2e_total_ms": round(e2e_ms, 2),
        }
        rows.append(row)
        if not ok_em:
            honest_misses.append({
                "id": it["id"],
                "target_sym": tgt_sym,
                "gold": gold,
                "pred": pred[:80],
                "target_in_context": needle_in_top64,
                "routed_tokens": row["routed_tokens"],
            })
        log(
            f"  [{arm_name}] {it['id']}: gold={gold} pred={pred[:24]!r} em={ok_em} "
            f"in64={needle_in_top64} toks={row['routed_tokens']} bkt={dec.triton_bucket} "
            f"route={route_ms:.1f}ms io={dec.io_ms:.1f}ms pg={dec.page_in_ms:.1f}ms dec={dec.decode_ms:.1f}ms e2e={e2e_ms:.1f}ms"
        )

    n = max(1, len(rows))
    n_em = sum(1 for r in rows if r["ok_em"])
    n_sub = sum(1 for r in rows if r["ok_sub"])
    n_in = sum(1 for r in rows if r["target_in_context"])
    return {
        "arm": arm_name,
        "tail_sliding_window": tail_sliding_window,
        "n_queries": len(rows),
        "target_in_context_count": n_in,
        "target_in_context_rate": round(n_in / n, 4),
        "strict_em_count": n_em,
        "strict_em_rate": round(n_em / n, 4),
        "substring_acc": round(n_sub / n, 4),
        "latency_route": format_latency_stats([r["route_ms"] for r in rows]),
        "latency_io": format_latency_stats([r["io_ms"] for r in rows]),
        "latency_page_in": format_latency_stats([r["page_in_ms"] for r in rows]),
        "latency_decode": format_latency_stats([r["decode_ms"] for r in rows]),
        "latency_e2e": format_latency_stats([r["e2e_total_ms"] for r in rows]),
        "peak_vram_gib": round(peak_vram, 4),
        "rows": rows,
        "honest_misses": honest_misses,
    }


def run_multihop_4k_suite(
    engine: FusedTritonKVEngine,
    retriever: WorkspaceRetrieverAdapter,
    items: list[dict[str, Any]],
    *,
    arm_name: str,
    tail_sliding_window: bool = True,
    always_verify_hop2: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Phase 1 bounded 2-to-3 hop 4K (`4096` bucket) active KV paging loop on a query list."""
    ctrl = ActiveMultiHop4KController(
        retriever,
        engine,
        max_hops=3,
        active_kv_budget=ACTIVE_KV_BUCKET_TOKENS,
        max_blocks_per_hop=5,
        tail_sliding_window=tail_sliding_window,
        always_verify_hop2=always_verify_hop2,
        use_rerank_hop1=False,
    )

    rows: list[dict[str, Any]] = []
    honest_misses: list[dict[str, Any]] = []
    control_payloads: list[dict[str, Any]] = []
    peak_vram = 0.0

    for it in items:
        gold = normalize_answer(str(it["val"]))
        tgt_sym = str(it.get("target_sym", it["sym"]))
        tgt_rp = str(it["target_rel_path"])

        res = ctrl.run(it["query"])
        pred = normalize_literal_answer(res.pred)
        ok_em = pred == gold
        ok_sub = gold in pred if gold else False
        fed_final_blocks = [
            {"rel_path": b.get("rel_path", ""), "text": engine.truncate_block_text(str(b.get("text", "")))}
            for b in res.final_blocks
        ]
        target_in_final = is_literal_grounded_in_blocks(gold, fed_final_blocks, focus_symbol=tgt_sym)
        peak_vram = max(peak_vram, res.peak_vram_gib)

        row = {
            "id": it["id"],
            "kind": it.get("kind", "gate_b_1hop"),
            "is_hex": bool(it.get("is_hex", gold.lower().startswith("0x"))),
            "hops_required": int(it.get("hops_required", 1)),
            "hops_used": res.hops_used,
            "entry_sym": it.get("entry_sym", it["sym"]),
            "target_sym": tgt_sym,
            "target_rel_path": tgt_rp,
            "final_focus_symbol": res.final_focus_symbol,
            "gold": gold,
            "pred": pred[:80],
            "ok_em": ok_em,
            "ok_sub": ok_sub,
            "target_in_final_4k": target_in_final,
            "max_active_kv_tokens": res.max_active_kv_tokens,
            "triton_bucket": res.triton_bucket,
            "route_ms": round(res.route_ms, 2),
            "io_ms": round(res.io_ms, 2),
            "page_in_ms": round(res.page_in_ms, 2),
            "decode_ms": round(res.decode_ms, 2),
            "e2e_total_ms": round(res.e2e_total_ms, 2),
            "hops": [
                {
                    "hop_idx": h.hop_idx,
                    "action": h.action,
                    "query_symbol": h.query_symbol,
                    "selected_rel_paths": h.selected_rel_paths,
                    "emitted_next_symbol": h.emitted_next_symbol,
                    "active_kv_tokens": h.active_kv_tokens,
                    "triton_bucket": h.triton_bucket,
                    "normalized_decode": h.normalized_decode[:60],
                    "hop_total_ms": h.hop_total_ms,
                }
                for h in res.hops
            ],
        }
        rows.append(row)
        control_payloads.append({
            "item": it,
            "row": row,
            "final_blocks": res.final_blocks,
            "final_prompt": res.final_prompt,
        })
        if not ok_em:
            honest_misses.append({
                "id": it["id"],
                "kind": row["kind"],
                "is_hex": row["is_hex"],
                "target_sym": tgt_sym,
                "final_focus_symbol": res.final_focus_symbol,
                "gold": gold,
                "pred": pred[:80],
                "target_in_final_4k": target_in_final,
                "hops_used": res.hops_used,
                "max_active_kv_tokens": res.max_active_kv_tokens,
            })
        log(
            f"  [{arm_name}] {it['id']}: gold={gold} pred={pred[:24]!r} em={ok_em} "
            f"hops={res.hops_used} in4k={target_in_final} max_tok={res.max_active_kv_tokens} bkt={res.triton_bucket} "
            f"route={res.route_ms:.1f}ms io={res.io_ms:.1f}ms pg={res.page_in_ms:.1f}ms dec={res.decode_ms:.1f}ms e2e={res.e2e_total_ms:.1f}ms"
        )

    n = max(1, len(rows))
    n_em = sum(1 for r in rows if r["ok_em"])
    n_sub = sum(1 for r in rows if r["ok_sub"])
    n_in = sum(1 for r in rows if r["target_in_final_4k"])
    refine_rows = [r for r in rows if r["hops"] and r["hops"][0]["action"] == "refine_symbol"]
    n_h1_model = sum(
        1 for r in refine_rows if r["hops"][0]["normalized_decode"] == r["hops"][0]["emitted_next_symbol"]
    )
    n_h1_fallback = len(refine_rows) - n_h1_model
    summary = {
        "arm": arm_name,
        "tail_sliding_window": tail_sliding_window,
        "always_verify_hop2": always_verify_hop2,
        "active_kv_cap_tokens": ACTIVE_KV_BUCKET_TOKENS,
        "max_observed_active_kv_tokens": max((r["max_active_kv_tokens"] for r in rows), default=0),
        "all_hops_within_4096_bucket": all(r["triton_bucket"] == ACTIVE_KV_BUCKET_TOKENS for r in rows),
        "n_queries": len(rows),
        "mean_hops": round(float(np.mean([r["hops_used"] for r in rows])), 2) if rows else 0.0,
        "hop1_refine_total": len(refine_rows),
        "hop1_model_emitted_count": n_h1_model,
        "hop1_inspector_fallback_count": n_h1_fallback,
        "target_in_final_4k_count": n_in,
        "target_in_final_4k_rate": round(n_in / n, 4),
        "strict_em_count": n_em,
        "strict_em_rate": round(n_em / n, 4),
        "substring_acc": round(n_sub / n, 4),
        "latency_route": format_latency_stats([r["route_ms"] for r in rows]),
        "latency_io": format_latency_stats([r["io_ms"] for r in rows]),
        "latency_page_in": format_latency_stats([r["page_in_ms"] for r in rows]),
        "latency_decode": format_latency_stats([r["decode_ms"] for r in rows]),
        "latency_e2e": format_latency_stats([r["e2e_total_ms"] for r in rows]),
        "peak_vram_gib": round(peak_vram, 4),
        "rows": rows,
        "honest_misses": honest_misses,
    }
    return summary, control_payloads


def run_bf16_4k_control(
    engine: FusedTritonKVEngine,
    payloads: list[dict[str, Any]],
    *,
    tag: str,
    only_misses_and_hex: bool = False,
) -> dict[str, Any]:
    """Kill Flag #4 Raw BF16 4K Control isolating 3-bit KV quantization noise vs 2B base decode capacity."""
    rows: list[dict[str, Any]] = []
    counts = {"ROUTING_MISS": 0, "KV_3BIT_QUANT_NOISE": 0, "E2B_2B_DECODE_CAPACITY": 0, "BOTH_PASS": 0}
    for p in payloads:
        r = p["row"]
        if only_misses_and_hex and r["ok_em"] and not r["is_hex"]:
            continue
        bf = engine.decode_raw_bf16_control(p["final_blocks"], p["final_prompt"], max_new_tokens=24)
        gold = r["gold"]
        bf_ok = bf["pred"] == gold
        if r["ok_em"]:
            diag = "BOTH_PASS" if bf_ok else "TRITON_PASS_BF16_MISS"
        else:
            if not r["target_in_final_4k"]:
                diag = "ROUTING_MISS"
            elif bf_ok:
                diag = "KV_3BIT_QUANT_NOISE"
            else:
                diag = "E2B_2B_DECODE_CAPACITY"
        counts[diag] = counts.get(diag, 0) + 1
        rows.append({
            "id": r["id"],
            "is_hex": r["is_hex"],
            "gold": gold,
            "triton_4k_pred": r["pred"],
            "triton_4k_ok": r["ok_em"],
            "bf16_4k_pred": bf["pred"][:80],
            "bf16_4k_ok": bf_ok,
            "target_in_final_4k": r["target_in_final_4k"],
            "diagnosis": diag,
            "bf16_total_ms": bf["bf16_total_ms"],
            "bf16_tokens": bf["total_tokens"],
            "peak_vram_gib": bf["peak_vram_gib"],
        })
        log(
            f"  [BF16_4K_CTRL:{tag}] {r['id']}: gold={gold} tq4k={r['pred']!r}({r['ok_em']}) "
            f"bf16={bf['pred']!r}({bf_ok}) -> {diag} ({bf['bf16_total_ms']:.1f}ms)"
        )
    return {
        "tag": tag,
        "n_evaluated": len(rows),
        "bf16_em_count": sum(1 for x in rows if x["bf16_4k_ok"]),
        "bf16_em_rate": round(sum(1 for x in rows if x["bf16_4k_ok"]) / max(1, len(rows)), 4),
        "diagnosis_counts": counts,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: Active Multi-Hop 4K KV Paging Loop Same-GPU Benchmark")
    ap.add_argument("--fivepack-dir", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--qa-1b-packets", type=Path, default=None, help="Optional frozen 1.02B qa_1b_packets.json for Gate B 1.02B parity cross-check")
    ap.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    ap.add_argument("--out-json", type=Path, default=Path("/content/phase1_multihop_4k_raw.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    verified_p0 = verify_frozen_manifests(args.suites_dir)
    p1_sha, multihop_suite = verify_phase1_manifest(args.suites_dir)
    gate_b_suite = load_verified_suite("gate_b_qa_1b_suite.json", args.suites_dir)
    log("Verified frozen manifests:", json.dumps({**verified_p0, "phase1_multihop_code_32_suite.json": p1_sha}))

    cartridge_specs = discover_fivepack_specs(args.fivepack_dir)
    log("Discovered 5-pack cartridges:", [(n, str(p)) for n, p in cartridge_specs])

    # 1. Isolated Zero-PyTorch CPU RSS measurement BEFORE loading PyTorch/CUDA in parent!
    iso_cpu = measure_isolated_zero_torch_cpu_rss(
        cartridge_specs,
        [x["query"] for x in gate_b_suite["qa_1b_needles"][:4]],
    )
    log("Isolated Zero-PyTorch CPU RSS:", json.dumps(iso_cpu))

    # 2. Mount live 5-pack workspace (138.49M unique tokens, 429,774 blocks) on the exact same machine
    from kvhawk.workspace import KVHawkWorkspace

    ws = KVHawkWorkspace(
        mode="hybrid_cpu",
        dense_model="Xenova/bge-small-en-v1.5",
        reranker="none",
        max_open_shards=8,
        level0_top_m=5,
        level0_shard_threshold=4,
    )
    t_m0 = time.perf_counter()
    tot_tokens = 0
    tot_blocks = 0
    for cname, cdir in cartridge_specs:
        ws.mount_image(cname, cdir, namespace=cname, verify=False)
        tot_tokens += (cdir / "token_ids.bin").stat().st_size // 4
        man = json.loads((cdir / "image_manifest.json").read_text(encoding="utf-8"))
        tot_blocks += int(man["n_blocks"])
    mount_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
    # Warm up CPU ONNX embedder & mmap structures once (untimed)
    _ = ws.locate("warmup symbol query", top_k=8, rerank=False)
    _ = ws.find_symbol("GGML_CUDA_CC_BLACKWELL", top_k=4)
    retriever = WorkspaceRetrieverAdapter(ws)
    log(f"Mounted 5-pack live workspace: {tot_tokens:,d} unique tokens, {tot_blocks:,d} blocks in {mount_ms}ms")

    # 3. Boot shared Gemma-4 E2B (`stitch-v1`) GPU engine once on the exact same GPU
    nvme_tmp = Path("/tmp/kvhawk_phase1_nvme")
    shutil.rmtree(nvme_tmp, ignore_errors=True)
    engine = FusedTritonKVEngine(args.adapter_dir, nvme_tmp)

    gate_b_items = gate_b_suite["qa_1b_needles"]
    mh32_items = multihop_suite["multihop_code_32"]

    # -------------------- SUITE 1: GATE B (8 QUERIES, SAME GPU) --------------------
    log("\n=== SUITE 1: GATE B (8 QUERIES) — ARM GB-1: ONE-SHOT 32K GLOBAL-ONLY (b223583 REPRO) ===")
    gb_32k_global = run_oneshot_32k_suite(
        engine, retriever, gate_b_items, arm_name="gb_oneshot_32k_global_only", tail_sliding_window=False, use_symbol_query=True
    )

    log("\n=== SUITE 1: GATE B (8 QUERIES) — ARM GB-2: ONE-SHOT 32K + SLIDING TAIL (7b61863 BASELINE) ===")
    gb_32k_swtail = run_oneshot_32k_suite(
        engine, retriever, gate_b_items, arm_name="gb_oneshot_32k_swtail", tail_sliding_window=True, use_symbol_query=True
    )

    log("\n=== SUITE 1: GATE B (8 QUERIES) — ARM GB-3: ACTIVE 2-3 HOP 4K GLOBAL-ONLY (DILUTION ISOLATION) ===")
    gb_4k_global, gb_4k_global_payloads = run_multihop_4k_suite(
        engine, retriever, gate_b_items, arm_name="gb_multihop_4k_global_only", tail_sliding_window=False, always_verify_hop2=True
    )

    log("\n=== SUITE 1: GATE B (8 QUERIES) — ARM GB-4: ACTIVE 2-3 HOP 4K + SLIDING TAIL (PHASE 1 PRIMARY, ADAPTIVE GROUNDED VERIFIER) ===")
    gb_4k_active, gb_4k_active_payloads = run_multihop_4k_suite(
        engine, retriever, gate_b_items, arm_name="gb_multihop_4k_active", tail_sliding_window=True, always_verify_hop2=False
    )

    log("\n=== SUITE 1: GATE B (8 QUERIES) — ARM GB-4b: ACTIVE 2-3 HOP 4K FORCED-2HOP DIAGNOSTIC ===")
    gb_4k_forced2, _ = run_multihop_4k_suite(
        engine, retriever, gate_b_items, arm_name="gb_multihop_4k_forced_2hop", tail_sliding_window=True, always_verify_hop2=True
    )

    # Optional cross-check on exact frozen 1.02B qa_1b_packets.json (if supplied)
    gb_1b_pkt_check = None
    if args.qa_1b_packets is not None and args.qa_1b_packets.is_file():
        log("\n=== SUITE 1 BONUS: GATE B ON EXACT FROZEN 1.02B `qa_1b_packets.json` (SAME GPU) ===")
        pkts = json.loads(args.qa_1b_packets.read_text(encoding="utf-8"))
        pkt_map = {p["id"]: p for p in pkts}
        gb_1b_32k_global = run_oneshot_32k_suite(
            engine, retriever, gate_b_items, arm_name="gb_1b_pkt_32k_global_only", tail_sliding_window=False, fixed_packets_by_id=pkt_map
        )
        gb_1b_32k_swtail = run_oneshot_32k_suite(
            engine, retriever, gate_b_items, arm_name="gb_1b_pkt_32k_swtail", tail_sliding_window=True, fixed_packets_by_id=pkt_map
        )
        gb_1b_pkt_check = {
            "oneshot_32k_global_only": gb_1b_32k_global,
            "oneshot_32k_swtail": gb_1b_32k_swtail,
        }

    # -------------------- SUITE 2: 32-QUERY MULTI-HOP CODE STRESS SUITE (SAME GPU) --------------------
    log("\n=== SUITE 2: 32-QUERY MULTI-HOP STRESS — ARM MH-1: ONE-SHOT 32K + SLIDING TAIL ===")
    mh_32k_swtail = run_oneshot_32k_suite(
        engine, retriever, mh32_items, arm_name="mh32_oneshot_32k_swtail", tail_sliding_window=True, use_symbol_query=False
    )

    log("\n=== SUITE 2: 32-QUERY MULTI-HOP STRESS — ARM MH-2: ACTIVE 2-3 HOP 4K + SLIDING TAIL (PHASE 1 PRIMARY) ===")
    mh_4k_active, mh_4k_active_payloads = run_multihop_4k_suite(
        engine, retriever, mh32_items, arm_name="mh32_multihop_4k_active", tail_sliding_window=True, always_verify_hop2=False
    )

    # Paired exact McNemar test on 32-query multi-hop suite!
    n00 = n01 = n10 = n11 = 0
    for r32, r4 in zip(mh_32k_swtail["rows"], mh_4k_active["rows"]):
        assert r32["id"] == r4["id"]
        a, b = bool(r32["ok_em"]), bool(r4["ok_em"])
        if not a and not b:
            n00 += 1
        elif not a and b:
            n01 += 1  # 4K active WON where 32K one-shot FAILED
        elif a and not b:
            n10 += 1  # 32K one-shot WON where 4K active FAILED
        else:
            n11 += 1
    mcnemar_p = mcnemar_exact_two_sided_p(n01, n10)
    em_lift_pts = round((mh_4k_active["strict_em_rate"] - mh_32k_swtail["strict_em_rate"]) * 100.0, 2)
    log(
        f"\n[MCNEMAR MH32] 32K={mh_32k_swtail['strict_em_count']}/32 vs 4K_Active={mh_4k_active['strict_em_count']}/32 | "
        f"lift=+{em_lift_pts} pts | n01(4K_wins)={n01} n10(32K_wins)={n10} | exact_p={mcnemar_p}"
    )

    # -------------------- KILL FLAG #4: RAW BF16 4K CONTROL --------------------
    log("\n=== KILL FLAG #4: RAW BF16 4K CONTROL (EXACT SAME 4K BLOCKS) ===")
    bf16_ctrl_gb_active = run_bf16_4k_control(engine, gb_4k_active_payloads, tag="gate_b_4k_active", only_misses_and_hex=False)
    bf16_ctrl_gb_global = (
        run_bf16_4k_control(engine, gb_4k_global_payloads, tag="gate_b_4k_global_misses", only_misses_and_hex=True)
        if gb_4k_global["strict_em_count"] < 8
        else None
    )
    bf16_ctrl_mh32 = run_bf16_4k_control(engine, mh_4k_active_payloads, tag="mh32_4k_active_misses_and_hex", only_misses_and_hex=True)

    # Evaluate Pass Gates & Kill Flags honestly!
    gb_em_pass = gb_4k_active["strict_em_count"] == 8
    mh_lift_pass = (mh_4k_active["strict_em_count"] > mh_32k_swtail["strict_em_count"]) and (mcnemar_p < 0.05)
    gb_lat_pass = gb_4k_active["latency_e2e"]["p50_ms"] <= 1200.0
    mh_lat_pass = mh_4k_active["latency_e2e"]["p50_ms"] <= 1200.0

    kill_flags: list[str] = []
    if not gb_em_pass:
        kill_flags.append(f"GATE_B_EM_BELOW_100PCT ({gb_4k_active['strict_em_count']}/8)")
    if not mh_lift_pass:
        kill_flags.append(
            f"MH32_LIFT_NOT_SIGNIFICANT (4K={mh_4k_active['strict_em_count']}/32 vs 32K={mh_32k_swtail['strict_em_count']}/32, p={mcnemar_p})"
        )
    if not gb_lat_pass:
        kill_flags.append(f"GATE_B_E2E_P50_ABOVE_1200MS ({gb_4k_active['latency_e2e']['p50_ms']}ms)")
    if not mh_lat_pass:
        kill_flags.append(f"MH32_E2E_P50_ABOVE_1200MS ({mh_4k_active['latency_e2e']['p50_ms']}ms)")
    tot_qnoise = (
        bf16_ctrl_gb_active["diagnosis_counts"].get("KV_3BIT_QUANT_NOISE", 0)
        + bf16_ctrl_mh32["diagnosis_counts"].get("KV_3BIT_QUANT_NOISE", 0)
    )
    tot_cap = (
        bf16_ctrl_gb_active["diagnosis_counts"].get("E2B_2B_DECODE_CAPACITY", 0)
        + bf16_ctrl_mh32["diagnosis_counts"].get("E2B_2B_DECODE_CAPACITY", 0)
    )
    if tot_qnoise > 0:
        kill_flags.append(f"KILL_FLAG_4_KV_3BIT_QUANT_NOISE ({tot_qnoise} queries)")
    if tot_cap > 0:
        kill_flags.append(f"KILL_FLAG_4_E2B_DECODE_CAPACITY ({tot_cap} queries)")

    ws.close()
    shutil.rmtree(nvme_tmp, ignore_errors=True)
    gc.collect()

    report = {
        "schema": "kvhawk.kill_suite_v2.phase1_multihop_4k.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_same_gpu": {
            "gpu_name": engine.gpu_name,
            "vram_total_gib": engine.vram_total_gib,
            "adapter": engine.adapter_used,
            "corpus_live_routing": f"5-pack real code cartridges ({tot_tokens:,d} unique tokens, {tot_blocks:,d} blocks, mount={mount_ms}ms)",
            "zero_torch_cpu_rss_gib": iso_cpu["zero_torch_cpu_rss_gib"],
            "full_gpu_process_rss_gib": get_process_rss_gib(),
            "gpu_bucket_pad_exact_diff": engine.gpu_bucket_pad_exact_diff,
            "triton_bucket_warmup": engine.warmup_report,
        },
        "verified_manifests": {
            **verified_p0,
            "phase1_multihop_code_32_suite.json": p1_sha,
        },
        "gate_b_8q": {
            "oneshot_32k_global_only": gb_32k_global,
            "oneshot_32k_swtail": gb_32k_swtail,
            "multihop_4k_global_only": gb_4k_global,
            "multihop_4k_active": gb_4k_active,
            "multihop_4k_forced_2hop": gb_4k_forced2,
            "frozen_1b_packets_crosscheck": gb_1b_pkt_check,
        },
        "multihop_code_32q": {
            "suite_breakdown": multihop_suite["breakdown"],
            "oneshot_32k_swtail": mh_32k_swtail,
            "multihop_4k_active": mh_4k_active,
            "paired_significance": {
                "n_queries": len(mh32_items),
                "em_lift_pct_pts": em_lift_pts,
                "contingency": {"both_fail_00": n00, "4k_wins_01": n01, "32k_wins_10": n10, "both_pass_11": n11},
                "mcnemar_exact_two_sided_p": mcnemar_p,
                "statistically_significant_p_lt_0_05": bool(mcnemar_p < 0.05 and n01 > n10),
            },
        },
        "kill_flag_4_raw_bf16_4k_control": {
            "gate_b_4k_active": bf16_ctrl_gb_active,
            "gate_b_4k_global_misses": bf16_ctrl_gb_global,
            "multihop_32q_misses_and_hex": bf16_ctrl_mh32,
        },
        "pass_gate_verdict": {
            "gate_b_em_100pct": gb_em_pass,
            "multihop32_stat_sig_lift": mh_lift_pass,
            "gate_b_e2e_p50_le_1200ms": gb_lat_pass,
            "multihop32_e2e_p50_le_1200ms": mh_lat_pass,
            "all_phase1_gates_passed": bool(gb_em_pass and mh_lift_pass and gb_lat_pass and mh_lat_pass),
        },
        "kill_flags": kill_flags,
        "wall_s": round(time.perf_counter() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"DONE Phase 1 Active Multi-Hop 4K Benchmark -> {args.out_json} (wall={report['wall_s']}s)")
    log("PASS_GATE_VERDICT:", json.dumps(report["pass_gate_verdict"]))
    log("KILL_FLAGS:", json.dumps(report["kill_flags"]))


if __name__ == "__main__":
    main()
