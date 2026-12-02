"""Live 4K 3-bit Pre-RoPE CUDAGraph GPU Backend + Incremental Per-File Re-Mint (`Live3BitRepoServer`).

Fuses KVHawk's Tier-B 3-bit `.kvimage` minting (`demo_tierb_3bit.py`), W4A16 + CUDAGraph decode
(`gemma4_26b_engine.Gemma4Paged3BitCudaGraphDecodeRunner`), and multi-commit incremental
per-file `.kvlayer` re-minting + periodic `BackgroundKVLSMCompactor` compaction
(`benchmarks/v074/eval_live_repo_drift_l4.py`).

Hard invariant: ZERO top-level `torch`, `triton`, or `transformers` imports.
Supports `dry_run=True` for CPU-only verification of full wiring, watcher callbacks,
Pool-0 swaps, and LSM compaction without a GPU.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .firewall import IgnoreFirewall
from .kv_lsm_compactor import BackgroundKVLSMCompactor, LSMCompactionConfig
from .workspace import BINARY_EXTS, _iter_repo_files

GPU_LIVE_BACKEND_SCHEMA = "kvhawk.gpu_live_backend/v1"
DEFAULT_GPU_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_SEGMENT_TOKENS = 4096
DEFAULT_LEFT_CTX_TOKENS = 256
DEFAULT_K_CODEC_MODE = "pure3b_lloyd_max"
DEFAULT_COMPACTION_INTERVAL = 5
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_CONTEXT_TOKENS_BUDGET = 30_720
DEFAULT_TAIL_TOKENS_BUDGET = 768
EST_CHARS_PER_TOKEN = 3.3

HEADER_TEXT = (
    "You are a senior systems engineer answering precise code questions about the "
    "mounted repository. Each excerpt begins with '# FILE: <path>'. Always answer "
    "from the CURRENT code shown below concisely with exact identifiers or file paths.\n\n"
    "=== REPOSITORY SNAPSHOT ===\n"
)
QUESTION_TEMPLATE = "=== END SNAPSHOT ===\n\nQuestion: {q}\nAnswer concisely."


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return int(math.ceil(len(text) / EST_CHARS_PER_TOKEN))


def _format_file_segment(rel_path: str, body: str) -> str:
    n_lines = len(body.splitlines())
    return f"# FILE: {rel_path} (lines 1-{n_lines})\n{body.rstrip()}\n\n"


def _extract_user_query(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [
                    str(item.get("text", "")) if isinstance(item, Mapping) else str(item)
                    for item in content
                ]
                joined = "\n".join(p for p in parts if p).strip()
                if joined:
                    return joined
    if messages:
        raw = messages[-1].get("content")
        return str(raw or "").strip()
    return ""


def _scan_repo_texts(repo_path: Path, *, max_files: int = 256) -> dict[str, str]:
    fw = IgnoreFirewall(repo_path, block_secrets=True)
    out: dict[str, str] = {}
    for fp, rel in _iter_repo_files(repo_path, firewall=fw):
        if rel.startswith(".kvhawk/") or rel == ".kvhawk" or rel.startswith(".git/"):
            continue
        if fp.suffix.lower() in BINARY_EXTS:
            continue
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        out[rel] = raw.decode("utf-8", errors="replace")
        if len(out) >= max_files:
            break
    return out


@dataclass(frozen=True)
class Live3BitRepoConfig:
    """Configuration for `Live3BitRepoServer`."""

    model_id: str = DEFAULT_GPU_MODEL_ID
    segment_tokens: int = DEFAULT_SEGMENT_TOKENS
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS
    k_codec_mode: str = DEFAULT_K_CODEC_MODE
    use_cuda_graph: bool = True
    cache_tail_on_mount: bool = True
    w4a16_cache_dir: str | None = None
    compaction_interval: int = DEFAULT_COMPACTION_INTERVAL
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    context_tokens_budget: int = DEFAULT_CONTEXT_TOKENS_BUDGET
    tail_tokens_budget: int = DEFAULT_TAIL_TOKENS_BUDGET
    dry_run: bool = False


class Live3BitRepoServer:
    """Live 4K-segment 3-bit Pre-RoPE `.kvimage` server with incremental per-file re-mint.

    - Mints repo files into 4K-segment 3-bit `.kvimage` (`left_ctx=256`, `pure3b_lloyd_max`).
    - Serves `/v1/chat/completions` via paged 3-bit + `Gemma4Paged3BitCudaGraphDecodeRunner`
      (`use_cuda_graph=True` by default).
    - Exposes `incremental_remint_files(changed_paths)` so the file watcher re-mints ONLY
      modified files, swaps Pool-0, and triggers `BackgroundKVLSMCompactor` every `N` updates.
    - Supports `dry_run=True` for CPU-only verification without GPU or `torch` imports.
    """

    def __init__(
        self,
        repo_path: str | Path,
        *,
        store_dir: str | Path | None = None,
        config: Live3BitRepoConfig | None = None,
        model_id: str | None = None,
        use_cuda_graph: bool | None = None,
        cache_tail_on_mount: bool | None = None,
        w4a16_cache_dir: str | Path | None = None,
        dry_run: bool | None = None,
        compaction_interval: int | None = None,
    ) -> None:
        base_cfg = config or Live3BitRepoConfig()
        resolved_w4_cache = (
            str(Path(w4a16_cache_dir).resolve())
            if w4a16_cache_dir is not None
            else base_cfg.w4a16_cache_dir
        )
        self.config = Live3BitRepoConfig(
            model_id=model_id if model_id is not None else base_cfg.model_id,
            segment_tokens=base_cfg.segment_tokens,
            left_ctx_tokens=base_cfg.left_ctx_tokens,
            k_codec_mode=base_cfg.k_codec_mode,
            use_cuda_graph=base_cfg.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph),
            cache_tail_on_mount=base_cfg.cache_tail_on_mount if cache_tail_on_mount is None else bool(cache_tail_on_mount),
            w4a16_cache_dir=resolved_w4_cache,
            compaction_interval=max(
                1,
                int(compaction_interval if compaction_interval is not None else base_cfg.compaction_interval),
            ),
            max_new_tokens=base_cfg.max_new_tokens,
            context_tokens_budget=base_cfg.context_tokens_budget,
            tail_tokens_budget=base_cfg.tail_tokens_budget,
            dry_run=base_cfg.dry_run if dry_run is None else bool(dry_run),
        )
        self.repo_path = Path(repo_path).resolve()
        self.store_dir = Path(store_dir).resolve() if store_dir is not None else (self.repo_path / ".kvhawk")

        self._lock = threading.RLock()
        self._initialized = False
        self._file_texts: dict[str, str] = {}
        self._file_order: list[str] = []
        self._file_kv: dict[str, Any] = {}
        self._file_tokens: dict[str, int] = {}
        self._file_to_bid: dict[str, int] = {}
        self._next_bid = 0
        self._pool0_state: dict[str, Any] = {"host": None, "n_paged": 0, "generation": 0}
        self._compactor: BackgroundKVLSMCompactor | None = None

        # Lazy GPU runtime handles (populated only when dry_run=False)
        self._tok: Any = None
        self._model: Any = None
        self._dev: Any = None
        self._bos: int = 2
        self._eos: set[int] = set()
        self._suf_chat: str = ""
        self._left_ctx: list[int] = []
        self._hdr_ids: list[int] = []
        self._hdr_kv: dict[int, Any] = {}
        self._tail_ids: list[int] = []
        self._global_lis: list[int] = []
        self._cache: Any = None
        self._snap0: Any = None
        self._tail_snap: Any = None
        self._tail_snap_generation: int = -1
        self._tail_snapshot_mib: float = 0.0
        self._tail_mount_prefill_ms: float = 0.0
        self._buckets: tuple[int, ...] = ()
        self._cg_runner: Any = None
        self._cuda_graph_mode: str = "dry_run" if self.config.dry_run else "uninitialized"

        # Operational telemetry
        self._full_mints = 0
        self._incremental_remints = 0
        self._files_reminted_total = 0
        self._pool0_swaps = 0
        self._compactions_triggered = 0
        self._updates_since_compaction = 0
        self._chat_requests = 0
        self._last_remint_ms = 0.0
        self._last_remint_paths: list[str] = []
        self._initial_mint_ms = 0.0
        self._gpu_init_ms = 0.0
        self._pure_mint_ms = 0.0
        self._cuda_graph_capture_ms = 0.0
        self._kv_total_bytes = 0
        self._kv_bytes_per_token = 0.0

    # ------------------------------------------------------------------
    # Minting & Pool-0 Assembly (Dry-Run CPU & Live GPU)
    # ------------------------------------------------------------------
    def _mint_single_file_dry(self, rel: str, body: str) -> tuple[dict[str, Any], int, float]:
        t0 = time.perf_counter()
        seg = _format_file_segment(rel, body)
        n_tok = min(self.config.segment_tokens, max(1, _est_tokens(seg)))
        digest = hashlib.sha256(seg.encode("utf-8")).hexdigest()[:16]
        kv_desc = {
            "rel_path": rel,
            "sha256": digest,
            "n_tokens": n_tok,
            "segment_tokens": self.config.segment_tokens,
            "left_ctx_tokens": self.config.left_ctx_tokens,
            "k_codec_mode": self.config.k_codec_mode,
        }
        return kv_desc, n_tok, (time.perf_counter() - t0) * 1000.0

    def _assemble_pool0_dry(self) -> tuple[dict[str, Any], int, float]:
        t0 = time.perf_counter()
        order = sorted(self._file_kv.keys())
        self._file_order = order
        n_paged = sum(int(self._file_tokens.get(r, 0)) for r in order)
        slab = {
            "files": list(order),
            "digests": {r: self._file_kv[r]["sha256"] for r in order},
            "n_paged": n_paged,
            "k_codec_mode": self.config.k_codec_mode,
        }
        return slab, n_paged, (time.perf_counter() - t0) * 1000.0

    def _tok_file_gpu(self, rel: str, body: str) -> list[int]:
        seg = _format_file_segment(rel, body)
        ids = list(self._tok.encode(seg, add_special_tokens=False))
        return ids[: self.config.segment_tokens]

    def _mint_single_file_gpu(self, rel: str, body: str) -> tuple[dict[int, dict[str, Any]], int, float]:  # pragma: no cover
        import torch
        from .gemma4_26b_engine import extract_pre_rope_global_kv_batched

        if self._dev is not None and self._dev.type == "cuda":
            torch.cuda.set_device(self._dev)
        ftoks = self._tok_file_gpu(rel, body)
        seq = [self._bos] + self._left_ctx + ftoks
        ids = torch.tensor([seq], dtype=torch.long, device=self._dev)
        am = torch.ones_like(ids)
        st = 1 + len(self._left_ctx)
        en = st + len(ftoks)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            cap = extract_pre_rope_global_kv_batched(
                self._model,
                ids,
                attention_mask=am,
                global_lis=self._global_lis,
                k_eq_v_mode=True,
            )
            fkv: dict[int, dict[str, Any]] = {}
            for li in self._global_lis:
                v = cap[li][1][:, :, st:en, :]
                vp = self._cache.codecs[li].quantize_values(v)
                fkv[li] = {
                    "v_idx": vp["idx_p"][0].to("cpu").contiguous(),
                    "v_norm": vp["v_norm"][0].to(torch.float16).to("cpu").contiguous(),
                }
            del cap, ids, am
        torch.cuda.synchronize()
        return fkv, len(ftoks), (time.perf_counter() - t0) * 1000.0

    def _assemble_pool0_gpu(self) -> tuple[dict[int, dict[str, Any]], int, float]:  # pragma: no cover
        import torch

        t0 = time.perf_counter()
        order = sorted(self._file_kv.keys())
        self._file_order = order
        host: dict[int, dict[str, Any]] = {}
        n_tok = 0
        total_bytes = 0
        if order:
            for li in self._global_lis:
                idx_cat = torch.cat([self._file_kv[r][li]["v_idx"] for r in order], dim=1).unsqueeze(0).contiguous().pin_memory()
                nrm_cat = torch.cat([self._file_kv[r][li]["v_norm"] for r in order], dim=1).unsqueeze(0).contiguous().pin_memory()
                host[li] = {"v_idx": idx_cat, "v_norm": nrm_cat}
                total_bytes += int(idx_cat.numel() * idx_cat.element_size() + nrm_cat.numel() * nrm_cat.element_size())
                n_tok = int(idx_cat.shape[2])
        self._kv_total_bytes = total_bytes
        self._kv_bytes_per_token = round(total_bytes / n_tok, 2) if n_tok > 0 else 0.0
        return host, n_tok, (time.perf_counter() - t0) * 1000.0

    def _init_gpu_runtime(self, initial_files: dict[str, str]) -> None:  # pragma: no cover
        import torch
        from . import demo_tierb_3bit as TB3
        from . import fused_rope_paging as FRP
        from . import gemma4_turboquant_paging_pt as TQ
        from . import triton_turboquant_attn as TTQ
        from .block_speculation import SharedCudaGraphPoolManager
        from .gemma4_26b_engine import (
            Gemma4Paged3BitCudaGraphDecodeRunner,
            extract_pre_rope_global_kv_batched,
            measure_keqv_condition_number_parity,
        )

        tok, model, _geom, _load_s, _load_stats = TB3._load_26b(
            self.config.model_id,
            w4a16_cache_dir=self.config.w4a16_cache_dir,
        )
        dev = torch.device("cuda:0")
        bos = int(tok.bos_token_id) if tok.bos_token_id is not None else 2
        eos = TB3._eos_ids(tok)
        pre_chat, suf_chat = TB3._chat_parts(tok)

        hdr_ids = list(tok.encode(pre_chat + HEADER_TEXT, add_special_tokens=False))
        if not hdr_ids or hdr_ids[0] != bos:
            hdr_ids = [bos] + hdr_ids
        hdr_no_bos = hdr_ids[1:] if hdr_ids[0] == bos else list(hdr_ids)
        left_ctx = hdr_no_bos[-self.config.left_ctx_tokens :]

        self._tok = tok
        self._model = model
        self._dev = dev
        self._bos = bos
        self._eos = set(eos)
        self._suf_chat = suf_chat
        self._hdr_ids = hdr_ids
        self._left_ctx = left_ctx

        # Reserve budget and build preallocated 3-bit cache
        n_est = sum(len(self._tok_file_gpu(r, b)) for r, b in initial_files.items())
        n_cap_tokens = min(self.config.context_tokens_budget, max(4096, n_est + 4096))
        bucket = FRP.select_kv_bucket(len(hdr_ids) + n_cap_tokens)
        cache_cap = bucket + 512
        live_cap = max(2048, len(hdr_ids) + self.config.tail_tokens_budget + self.config.max_new_tokens + 512)
        cache = TTQ.PreallocTurboQuantKVCache(
            model,
            k_codec_mode=self.config.k_codec_mode,
            max_seq_len=cache_cap,
            keep_bf16_live=True,
            bf16_live_cap=live_cap,
        )
        global_lis = sorted(cache.codecs)
        self._cache = cache
        self._global_lis = global_lis
        self._buckets = (bucket,)

        # Mandatory K==V condition-number gate
        first_rel = next(iter(sorted(initial_files.keys())), None)
        sample_toks = self._tok_file_gpu(first_rel, initial_files[first_rel])[:31] if first_rel else [bos]
        gate_codecs = {
            li: TQ.TurboQuantCodec(int(cache.codecs[li].dim), k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=dev)
            for li in global_lis
        }
        sample = torch.tensor([[bos] + sample_toks], dtype=torch.long, device=dev)
        gate = measure_keqv_condition_number_parity(model, sample, gate_codecs, global_lis, cos_threshold=0.965)
        if not gate.get("selected_k_eq_v_single_buffer"):
            raise RuntimeError(f"K==V condition-number gate failed for {self.config.model_id}: {gate}")

        # Header sink + Triton fixed-bucket warmup
        del gate_codecs, sample
        hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=dev)
        cap_h = extract_pre_rope_global_kv_batched(model, hdr_t, global_lis=global_lis, k_eq_v_mode=False)
        self._hdr_kv = {li: (cap_h[li][0][0], cap_h[li][1][0]) for li in global_lis}
        del hdr_t, cap_h
        FRP.warmup_fixed_bucket_triton_kernels(
            model,
            self._hdr_kv,
            global_lis,
            cache.codecs,
            cache,
            buckets=self._buckets,
            use_bf16_dot=False,
            k_eq_v_mode=True,
            k_codec_mode=self.config.k_codec_mode,
            keep_hdr_bf16=True,
        )
        torch.cuda.empty_cache()

        # Optional CUDAGraph decode runner (default True)
        if self.config.use_cuda_graph and dev.type == "cuda":
            cg_pool = SharedCudaGraphPoolManager(enable_cuda_graph=True)
            self._cg_runner = Gemma4Paged3BitCudaGraphDecodeRunner(
                model,
                cache,
                max_decode_steps=max(self.config.max_new_tokens + 16, 128),
                num_splits=64,
                use_bf16_dot=False,
                graph_pool_manager=cg_pool,
                dtype=torch.bfloat16,
            )
            torch.cuda.synchronize()
            t_cg0 = time.perf_counter()
            self._cuda_graph_mode = str(self._cg_runner.capture())
            torch.cuda.synchronize()
            self._cuda_graph_capture_ms = round((time.perf_counter() - t_cg0) * 1000.0, 2)
        else:
            self._cg_runner = None
            self._cuda_graph_mode = "eager"
            self._cuda_graph_capture_ms = 0.0

        cache.seq_len = 0
        for li in global_lis:
            cache.layer_len[li] = 0
            cache.bf16_live_len[li] = 0
        cache.slide_k.clear()
        cache.slide_v.clear()
        self._snap0 = cache.snapshot_state()

    def _init_compactor(self) -> None:
        def _lsm_extract(dirty_blocks: dict[int, Any]) -> dict[str, Any]:
            if self.config.dry_run:
                new_host, new_np, repack_ms = self._assemble_pool0_dry()
            else:
                new_host, new_np, repack_ms = self._assemble_pool0_gpu()
            return {
                "host": new_host,
                "n_paged": new_np,
                "repack_ms": repack_ms,
                "dirty_bids": sorted(dirty_blocks.keys()),
            }

        def _lsm_swap(new_handle: dict[str, Any]) -> None:
            self._pool0_state["host"] = new_handle["host"]
            self._pool0_state["n_paged"] = int(new_handle["n_paged"])
            self._pool0_state["generation"] = int(self._pool0_state.get("generation", 0)) + 1
            self._pool0_swaps += 1

        self._compactor = BackgroundKVLSMCompactor(
            config=LSMCompactionConfig(tombstone_ratio_watermark=0.25, max_erratum_blocks=16),
            initial_blocks={self._file_to_bid[r]: self._file_texts[r] for r in self._file_order},
            initial_slab_handle={"n_paged": self._pool0_state["n_paged"]},
            extract_fn=_lsm_extract,
            swap_pool0_fn=_lsm_swap,
        )

    def mint_initial(self, files: dict[str, str] | None = None) -> dict[str, Any]:
        """Mint repository files into 4K-segment 3-bit Pool-0 slab (`left_ctx=256`, `pure3b_lloyd_max`)."""
        with self._lock:
            t0 = time.perf_counter()
            repo_files = dict(files) if files is not None else _scan_repo_texts(self.repo_path)
            if not self.config.dry_run and not self._initialized:
                t_init0 = time.perf_counter()
                self._init_gpu_runtime(repo_files)
                self._gpu_init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

            t_mint0 = time.perf_counter()
            self._file_texts.clear()
            self._file_kv.clear()
            self._file_tokens.clear()
            self._file_to_bid.clear()
            self._next_bid = 0

            budget_used = 0
            for rel in sorted(repo_files.keys()):
                body = repo_files[rel]
                if self.config.dry_run:
                    fkv, ntok, _ms = self._mint_single_file_dry(rel, body)
                else:
                    fkv, ntok, _ms = self._mint_single_file_gpu(rel, body)
                if budget_used + ntok > self.config.context_tokens_budget and self._file_kv:
                    break
                self._file_texts[rel] = body
                self._file_kv[rel] = fkv
                self._file_tokens[rel] = ntok
                self._file_to_bid[rel] = self._next_bid
                self._next_bid += 1
                budget_used += ntok

            if self.config.dry_run:
                host, n_paged, _swap_ms = self._assemble_pool0_dry()
            else:
                host, n_paged, _swap_ms = self._assemble_pool0_gpu()

            self._pool0_state = {"host": host, "n_paged": n_paged, "generation": 1}
            self._pool0_swaps += 1
            self._full_mints += 1
            self._initialized = True
            self._init_compactor()
            self._pure_mint_ms = round((time.perf_counter() - t_mint0) * 1000.0, 2)
            self._initial_mint_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            return {
                "ok": True,
                "dry_run": self.config.dry_run,
                "model_id": self.config.model_id,
                "k_codec_mode": self.config.k_codec_mode,
                "segment_tokens": self.config.segment_tokens,
                "left_ctx_tokens": self.config.left_ctx_tokens,
                "use_cuda_graph": self.config.use_cuda_graph,
                "cache_tail_on_mount": self.config.cache_tail_on_mount,
                "tail_snapshot_mib": self._tail_snapshot_mib,
                "tail_mount_prefill_ms": self._tail_mount_prefill_ms,
                "w4a16_cache_dir": self.config.w4a16_cache_dir,
                "cuda_graph_mode": self._cuda_graph_mode,
                "cuda_graph_capture_ms": self._cuda_graph_capture_ms,
                "gpu_init_ms": self._gpu_init_ms,
                "pure_mint_ms": self._pure_mint_ms,
                "n_files": len(self._file_kv),
                "n_paged_tokens": n_paged,
                "kv_total_bytes": self._kv_total_bytes,
                "kv_bytes_per_token": self._kv_bytes_per_token,
                "initial_mint_ms": self._initial_mint_ms,
                "generation": self._pool0_state["generation"],
            }

    def _normalize_rel_path(self, path_like: str | Path) -> str:
        p = Path(path_like)
        if p.is_absolute():
            try:
                return p.resolve().relative_to(self.repo_path).as_posix()
            except ValueError:
                return p.as_posix()
        rel = str(path_like).replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        return rel

    def incremental_remint_files(
        self,
        changed_paths: Sequence[str | Path] | Mapping[str, str | None],
    ) -> dict[str, Any]:
        """Re-mint ONLY modified files, swap Pool-0, and trigger `BackgroundKVLSMCompactor` every N updates."""
        with self._lock:
            if not self._initialized:
                self.mint_initial()

            t0 = time.perf_counter()
            reminted: list[str] = []
            deleted: list[str] = []

            if isinstance(changed_paths, Mapping):
                items: list[tuple[str, str | None]] = [
                    (self._normalize_rel_path(str(k)), v) for k, v in changed_paths.items()
                ]
            else:
                items = []
                for p in changed_paths:
                    rel = self._normalize_rel_path(p)
                    fp = self.repo_path / rel
                    if fp.is_file():
                        try:
                            raw = fp.read_bytes()
                            txt = None if b"\x00" in raw[:4096] else raw.decode("utf-8", errors="replace")
                        except OSError:
                            txt = None
                        items.append((rel, txt))
                    else:
                        items.append((rel, None))

            for rel, body in items:
                if body is None:
                    if rel in self._file_kv:
                        self._file_kv.pop(rel, None)
                        self._file_texts.pop(rel, None)
                        self._file_tokens.pop(rel, None)
                        deleted.append(rel)
                        if self._compactor is not None and rel in self._file_to_bid:
                            self._compactor.record_mutation(self._file_to_bid[rel], "")
                    continue

                if self.config.dry_run:
                    fkv, ntok, _fms = self._mint_single_file_dry(rel, body)
                else:
                    fkv, ntok, _fms = self._mint_single_file_gpu(rel, body)

                self._file_texts[rel] = body
                self._file_kv[rel] = fkv
                self._file_tokens[rel] = ntok
                if rel not in self._file_to_bid:
                    self._file_to_bid[rel] = self._next_bid
                    self._next_bid += 1
                if self._compactor is not None:
                    self._compactor.record_mutation(self._file_to_bid[rel], body)
                reminted.append(rel)

            compacted = False
            compact_ms = 0.0
            swap_ms = 0.0
            if reminted or deleted:
                self._incremental_remints += 1
                self._files_reminted_total += len(reminted) + len(deleted)
                self._updates_since_compaction += 1

                if (
                    self._compactor is not None
                    and self._updates_since_compaction >= self.config.compaction_interval
                ):
                    tc0 = time.perf_counter()
                    self._compactor.compact_once(force=True)
                    compact_ms = (time.perf_counter() - tc0) * 1000.0
                    self._compactions_triggered += 1
                    self._updates_since_compaction = 0
                    compacted = True
                else:
                    if self.config.dry_run:
                        new_host, new_np, swap_ms = self._assemble_pool0_dry()
                    else:
                        new_host, new_np, swap_ms = self._assemble_pool0_gpu()
                    self._pool0_state["host"] = new_host
                    self._pool0_state["n_paged"] = new_np
                    self._pool0_state["generation"] = int(self._pool0_state.get("generation", 0)) + 1
                    self._pool0_swaps += 1

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._last_remint_ms = total_ms
            self._last_remint_paths = reminted + deleted
            return {
                "ok": True,
                "dry_run": self.config.dry_run,
                "reminted_files": reminted,
                "deleted_files": deleted,
                "remint_ms": total_ms,
                "pool0_swap_ms": round(swap_ms, 2),
                "compacted": compacted,
                "compact_ms": round(compact_ms, 2),
                "n_paged_tokens": int(self._pool0_state.get("n_paged", 0)),
                "generation": int(self._pool0_state.get("generation", 0)),
            }

    # ------------------------------------------------------------------
    # OpenAI `/v1/chat/completions` Serving
    # ------------------------------------------------------------------
    def handle_chat_completions(
        self,
        payload: dict[str, Any],
        *,
        workspace: Any = None,
    ) -> dict[str, Any]:
        """Serve `/v1/chat/completions` via paged 3-bit + CUDAGraph (or dry-run CPU fallback)."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("OpenAI payload requires a non-empty 'messages' list")
        query = _extract_user_query(messages)
        if not query:
            raise ValueError("Request must contain at least one non-empty message")
        max_new_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or self.config.max_new_tokens)

        with self._lock:
            if not self._initialized:
                self.mint_initial()
            self._chat_requests += 1

            if self.config.dry_run:
                t0 = time.perf_counter()
                snippets: list[str] = []
                if workspace is not None and hasattr(workspace, "search"):
                    res = workspace.search(query, top_k=3, expand_graph=False)
                    for h in (res.get("hits") or res.get("results") or [])[:3]:
                        snippets.append(f"{h.get('rel_path', '?')}:{h.get('line_start', 1)}: {str(h.get('text', '')).strip()[:160]}")
                if not snippets:
                    for rel in self._file_order[:2]:
                        snippets.append(f"{rel}: {self._file_texts.get(rel, '').strip()[:160]}")
                answer = (
                    f"[KVHawk 3-bit GPU dry-run | gen={self._pool0_state['generation']}] "
                    + (" | ".join(snippets) if snippets else f"Mounted {len(self._file_kv)} files.")
                )
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                prompt_toks = _est_tokens(query)
                comp_toks = max(1, _est_tokens(answer))
                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": str(payload.get("model") or self.config.model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                    "x_kvhawk": {
                        "schema": GPU_LIVE_BACKEND_SCHEMA,
                        "backend": "live_3bit_dry_run",
                        "k_codec_mode": self.config.k_codec_mode,
                        "segment_tokens": self.config.segment_tokens,
                        "left_ctx_tokens": self.config.left_ctx_tokens,
                        "use_cuda_graph": self.config.use_cuda_graph,
                        "used_cuda_graph": False,
                        "pool0_generation": int(self._pool0_state.get("generation", 0)),
                        "n_paged_tokens": int(self._pool0_state.get("n_paged", 0)),
                        "latency_ms": lat_ms,
                    },
                }

            return self._serve_gpu_turn(query, payload=payload, max_new_tokens=max_new_tokens)

    def _mount_pool0_and_tail_gpu(self) -> tuple[float, float]:  # pragma: no cover
        """Page Pool-0 3-bit KV into GPU cache ONCE and prefill/snapshot the live tail."""
        import torch
        from . import fused_rope_paging as FRP
        from . import triton_turboquant_attn as TTQ

        self._cache.restore_state(self._snap0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        host_slab = self._pool0_state["host"]
        n_paged = int(self._pool0_state["n_paged"])
        if n_paged > 0 and host_slab:
            layer_gpu = {
                li: {k: v.to(self._dev, non_blocking=True) for k, v in host_slab[li].items()}
                for li in self._global_lis
            }
            FRP.page_packed_blocks_into_triton_cache_fused(
                self._model,
                self._hdr_kv,
                layer_gpu,
                n_paged,
                self._global_lis,
                self._cache.codecs,
                cache=self._cache,
                bucket_pad=True,
                buckets=self._buckets,
                k_eq_v_mode=True,
                k_codec_mode=self.config.k_codec_mode,
                keep_hdr_bf16=True,
            )
            del layer_gpu
        torch.cuda.synchronize()
        mount_page_ms = (time.perf_counter() - t0) * 1000.0

        tail_prefill_ms = 0.0
        if self._tail_ids:
            t_tp = time.perf_counter()
            tail_t = torch.tensor([self._tail_ids], dtype=torch.long, device=self._dev)
            TTQ.prefill_into_cache_triton(
                self._model,
                tail_t,
                self._cache,
                chunk_size=2048,
                use_bf16_dot=False,
            )
            del tail_t
            torch.cuda.synchronize()
            tail_prefill_ms = (time.perf_counter() - t_tp) * 1000.0

        self._tail_snap = self._cache.snapshot_state(include_bf16_live=True)
        self._tail_snap_generation = int(self._pool0_state.get("generation", 0))
        self._tail_snapshot_mib = round(TTQ.PreallocTurboQuantKVCache.snapshot_memory_mib(self._tail_snap), 2)
        self._tail_mount_prefill_ms = round(tail_prefill_ms, 2)
        return mount_page_ms, tail_prefill_ms

    def _serve_gpu_turn(
        self,
        query: str,
        *,
        payload: dict[str, Any],
        max_new_tokens: int,
    ) -> dict[str, Any]:  # pragma: no cover
        import torch
        from . import fused_rope_paging as FRP
        from . import triton_turboquant_attn as TTQ

        if self._dev is not None and self._dev.type == "cuda":
            torch.cuda.set_device(self._dev)

        q_ids = list(self._tok.encode(QUESTION_TEMPLATE.format(q=query) + self._suf_chat, add_special_tokens=False))
        n_paged = int(self._pool0_state["n_paged"])
        gen_now = int(self._pool0_state.get("generation", 0))

        if self.config.cache_tail_on_mount:
            if self._tail_snap is None or self._tail_snap_generation != gen_now:
                self._mount_pool0_and_tail_gpu()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self._cache.restore_state(self._tail_snap)
            torch.cuda.synchronize()
            h2d_ms = 0.0
            page_ms = (time.perf_counter() - t0) * 1000.0
            qt = torch.tensor([q_ids], dtype=torch.long, device=self._dev)
        else:
            self._cache.restore_state(self._snap0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            host_slab = self._pool0_state["host"]
            if n_paged > 0 and host_slab:
                layer_gpu = {
                    li: {k: v.to(self._dev, non_blocking=True) for k, v in host_slab[li].items()}
                    for li in self._global_lis
                }
                torch.cuda.synchronize()
                h2d_ms = (time.perf_counter() - t0) * 1000.0
                FRP.page_packed_blocks_into_triton_cache_fused(
                    self._model,
                    self._hdr_kv,
                    layer_gpu,
                    n_paged,
                    self._global_lis,
                    self._cache.codecs,
                    cache=self._cache,
                    bucket_pad=True,
                    buckets=self._buckets,
                    k_eq_v_mode=True,
                    k_codec_mode=self.config.k_codec_mode,
                    keep_hdr_bf16=True,
                )
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t0) * 1000.0
                del layer_gpu
            else:
                h2d_ms = 0.0
                page_ms = 0.0
            qt = torch.tensor([self._tail_ids + q_ids], dtype=torch.long, device=self._dev)
        if self._cg_runner is not None:
            eff_max_new = max(1, min(int(max_new_tokens), int(getattr(self._cg_runner, "max_decode_steps", max_new_tokens))))
            o = self._cg_runner.generate_from_cache(
                qt,
                max_new_tokens=eff_max_new,
                eos_ids=self._eos,
                chunk_size=2048,
            )
        else:
            o = TTQ.generate_from_cache_triton(
                self._model,
                self._cache,
                qt,
                max_new_tokens=max(1, int(max_new_tokens)),
                eos_ids=self._eos,
                chunk_size=2048,
                use_bf16_dot=False,
            )
        torch.cuda.synchronize()
        q_len = int(qt.shape[1])
        del qt
        ttft_ms = page_ms + float(o["query_prefill_s"]) * 1000.0 + float(o["first_tok_upper_ms"])
        gen_ids = [t for t in o["generated_ids"] if t not in self._eos]
        answer = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
        prompt_toks = n_paged + q_len
        comp_toks = max(1, len(o["generated_ids"]))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(payload.get("model") or self.config.model_id),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            },
            "x_kvhawk": {
                "schema": GPU_LIVE_BACKEND_SCHEMA,
                "backend": "live_3bit_cuda",
                "k_codec_mode": self.config.k_codec_mode,
                "segment_tokens": self.config.segment_tokens,
                "left_ctx_tokens": self.config.left_ctx_tokens,
                "use_cuda_graph": self.config.use_cuda_graph,
                "cache_tail_on_mount": self.config.cache_tail_on_mount,
                "tail_snapshot_mib": self._tail_snapshot_mib,
                "used_cuda_graph": bool(o.get("used_cuda_graph", False)),
                "pool0_generation": int(self._pool0_state.get("generation", 0)),
                "n_paged_tokens": n_paged,
                "h2d_ms": round(h2d_ms, 2),
                "page_in_ms": round(page_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "decode_tok_s": o.get("decode_tok_s"),
            },
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": GPU_LIVE_BACKEND_SCHEMA,
                "initialized": self._initialized,
                "dry_run": self.config.dry_run,
                "model_id": self.config.model_id,
                "k_codec_mode": self.config.k_codec_mode,
                "segment_tokens": self.config.segment_tokens,
                "left_ctx_tokens": self.config.left_ctx_tokens,
                "use_cuda_graph": self.config.use_cuda_graph,
                "cache_tail_on_mount": self.config.cache_tail_on_mount,
                "tail_snapshot_mib": self._tail_snapshot_mib,
                "tail_mount_prefill_ms": self._tail_mount_prefill_ms,
                "w4a16_cache_dir": self.config.w4a16_cache_dir,
                "cuda_graph_mode": self._cuda_graph_mode,
                "cuda_graph_capture_ms": self._cuda_graph_capture_ms,
                "n_files": len(self._file_kv),
                "n_paged_tokens": int(self._pool0_state.get("n_paged", 0)),
                "kv_total_bytes": self._kv_total_bytes,
                "kv_bytes_per_token": self._kv_bytes_per_token,
                "pool0_generation": int(self._pool0_state.get("generation", 0)),
                "full_mints": self._full_mints,
                "incremental_remints": self._incremental_remints,
                "files_reminted_total": self._files_reminted_total,
                "pool0_swaps": self._pool0_swaps,
                "compactions_triggered": self._compactions_triggered,
                "compaction_interval": self.config.compaction_interval,
                "chat_requests": self._chat_requests,
                "gpu_init_ms": self._gpu_init_ms,
                "pure_mint_ms": self._pure_mint_ms,
                "initial_mint_ms": self._initial_mint_ms,
                "last_remint_ms": self._last_remint_ms,
                "last_remint_paths": list(self._last_remint_paths),
            }

    def close(self) -> None:
        with self._lock:
            if self._compactor is not None:
                try:
                    self._compactor.stop()
                except Exception:
                    pass
                self._compactor = None
            self._cg_runner = None
            self._tail_snap = None
            self._cache = None
            self._model = None


__all__ = [
    "DEFAULT_COMPACTION_INTERVAL",
    "DEFAULT_GPU_MODEL_ID",
    "DEFAULT_K_CODEC_MODE",
    "DEFAULT_LEFT_CTX_TOKENS",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_SEGMENT_TOKENS",
    "GPU_LIVE_BACKEND_SCHEMA",
    "Live3BitRepoConfig",
    "Live3BitRepoServer",
]
