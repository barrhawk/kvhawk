"""KVHawk v1.2.0 Play 1: `PhysCostContext` (KVH-254) + `KV-Repurpose` (KVH-257) + `BurstsOutlast` (KVH-260)
and `kvhawk up` Hybrid Gateway Economics.

STRICT `ZERO_TORCH_OK`:
    Importing this module MUST NEVER import `torch`, `triton`, or `transformers`.
    All hardware probing uses `nvidia-smi` via `kvhawk.up.detect_environment()`.

Core components:
  1. `BurstsOutlast` (KVH-260): Multi-agent burst-arrival simulator and live admission/eviction
     controller comparing Stock BF16 prefix cache vs KVHawk 3-bit `.kvimage` + `.kvlayer` cache
     under bounded KV VRAM budgets. Quantifies persistent post-burst tail-latency degradation,
     eviction thrash rate, and recovery time.
  2. `PhysCostContext` (KVH-254) + `KV-Repurpose` (KVH-257): Quality-constrained resource
     accounting ledger tracking `$/task`, `$/correct-task`, cloud input tokens routed vs
     offloaded to local `.kvimage`, VRAM-GiB-seconds, Joules, stale-code errors on live repo
     mutations, and cross-task KV repurpose amortization.
  3. `kvhawk up` Hybrid Gateway Helper: `HybridGatewayConfig`, `GatewayConfig` bridge,
     `detect_gateway_hardware()`, `build_hybrid_gateway_routes()`, and `HybridGatewayLauncher`
     building directly on `kvhawk.up` and `kvhawk.gateway`.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .gateway import GatewayConfig
from .system1_contracts import GatewayMode
from .up import (
    DEFAULT_UP_HOST,
    DEFAULT_UP_PORT,
    DEFAULT_UPSTREAM_API_KEY_ENV,
    DEFAULT_UPSTREAM_PRICE_IN,
    DEFAULT_UPSTREAM_PRICE_OUT,
    KVHawkUpRuntime,
    build_client_configs,
    detect_environment,
)

HYBRID_GATEWAY_ECONOMICS_SCHEMA = "kvhawk.v120.hybrid_gateway_economics/v1"

# Qwen2.5-Coder-7B-Instruct exact Dual-KV (K != V) geometry constants:
# 28 layers * 4 KV heads * 128 head_dim * 2 (K+V) * 2 B (BF16) = 57,344 B/tok
# 28 layers * 4 KV heads * 128 head_dim * 2 (K+V) * (50/128 B 3-bit+FP16 norm) = 11,200 B/tok (5.12x)
DEFAULT_BF16_BYTES_PER_TOKEN = 57_344
DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN = 11_200

CachePolicy = Literal["stock_bf16_prefix", "kvhawk_3bit_kvimage"]
BurstPhase = Literal["pre_burst", "burst", "post_burst"]


# ---------------------------------------------------------------------------
# 0. Exact Linear-Interpolated Percentiles (NumPy-free, Zero-Torch)
# ---------------------------------------------------------------------------
def percentile_linear(values: Sequence[float], q: float) -> float:
    """Compute exact linear-interpolated percentile `q` in `[0, 100]`."""
    if not values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}")
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (q / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


# ---------------------------------------------------------------------------
# 1. `BurstsOutlast` (KVH-260): Multi-Agent Burst Simulator & Admission Controller
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BurstTrafficConfig:
    """Configuration for `BurstsOutlast` multi-agent burst-arrival workload."""

    vram_budget_bytes: int = 768 * 1024 * 1024  # 768 MiB shared KV prefix pool
    bf16_bytes_per_token: int = DEFAULT_BF16_BYTES_PER_TOKEN
    kvimage_3bit_bytes_per_token: int = DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN
    tokens_per_repo: int = 5_000
    primary_repos: int = 2
    burst_repos: int = 4
    pre_burst_turns: int = 6
    burst_turns: int = 6
    post_burst_turns: int = 8
    mutated_post_burst_turns: int = 4
    delta_file_tokens: int = 384
    # Hardware timing parameters for analytical simulation (overridden by live GPU measurements)
    bf16_prefill_tok_per_s: float = 9_500.0
    bf16_hit_ttft_ms: float = 35.0
    kvimage_page_in_tok_per_s: float = 42_000.0
    kvimage_base_ttft_ms: float = 42.0
    kvlayer_delta_mint_ms: float = 55.0
    recovery_threshold_multiplier: float = 1.25

    def __post_init__(self) -> None:
        if self.vram_budget_bytes <= 0:
            raise ValueError(f"vram_budget_bytes must be > 0, got {self.vram_budget_bytes}")
        if self.bf16_bytes_per_token <= 0 or self.kvimage_3bit_bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be > 0")
        if self.tokens_per_repo <= 0:
            raise ValueError("tokens_per_repo must be > 0")
        if self.primary_repos < 1 or self.burst_repos < 1:
            raise ValueError("primary_repos and burst_repos must be >= 1")

    @property
    def compression_ratio(self) -> float:
        return self.bf16_bytes_per_token / float(self.kvimage_3bit_bytes_per_token)


@dataclass
class CacheEntry:
    """One resident prefix/workspace entry in the KV VRAM pool."""

    workspace_id: str
    num_tokens: int
    size_bytes: int
    version: int = 1
    pinned: bool = False
    last_access_step: int = 0
    hits: int = 0


@dataclass
class BurstTurnTrace:
    """Per-turn telemetry recorded by `BurstAdmissionController`."""

    step: int
    phase: BurstPhase
    workspace_id: str
    policy: CachePolicy
    cache_hit: bool
    evicted_workspaces: list[str]
    mutation_applied: bool
    full_reprefill_forced: bool
    kvlayer_delta_applied: bool
    ttft_ms: float
    resident_bytes_after: int
    resident_workspaces_after: int


@dataclass
class BurstPhaseSummary:
    """Aggregated TTFT & eviction statistics for one workload phase."""

    phase: BurstPhase
    num_turns: int
    cache_hits: int
    cache_hit_rate: float
    evictions: int
    full_reprefills: int
    kvlayer_deltas: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_mean_ms: float


@dataclass
class BurstsOutlastReport:
    """Complete `BurstsOutlast` (KVH-260) report for a single cache policy."""

    policy: CachePolicy
    vram_budget_gib: float
    bytes_per_token: int
    total_turns: int
    cache_hits: int
    cache_hit_rate: float
    eviction_count: int
    eviction_thrash_rate: float
    full_reprefill_count: int
    kvlayer_delta_count: int
    peak_vram_gib: float
    pre_burst: BurstPhaseSummary
    burst: BurstPhaseSummary
    post_burst: BurstPhaseSummary
    persistent_tail_degradation_ratio: float
    recovery_turns: int
    recovery_time_ms: float
    recovered: bool
    traces: list[BurstTurnTrace] = field(default_factory=list)

    def to_dict(self, *, include_traces: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "policy": self.policy,
            "vram_budget_gib": round(self.vram_budget_gib, 4),
            "bytes_per_token": self.bytes_per_token,
            "total_turns": self.total_turns,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "eviction_count": self.eviction_count,
            "eviction_thrash_rate": round(self.eviction_thrash_rate, 4),
            "full_reprefill_count": self.full_reprefill_count,
            "kvlayer_delta_count": self.kvlayer_delta_count,
            "peak_vram_gib": round(self.peak_vram_gib, 4),
            "pre_burst": asdict(self.pre_burst),
            "burst": asdict(self.burst),
            "post_burst": asdict(self.post_burst),
            "persistent_tail_degradation_ratio": round(self.persistent_tail_degradation_ratio, 4),
            "recovery_turns": self.recovery_turns,
            "recovery_time_ms": round(self.recovery_time_ms, 2),
            "recovered": self.recovered,
        }
        if include_traces:
            out["traces"] = [asdict(t) for t in self.traces]
        return out


class BurstAdmissionController:
    """Bounded-VRAM KV prefix admission & LRU eviction controller for `BurstsOutlast` (KVH-260).

    Supports both:
      - Stock BF16 prefix cache (`stock_bf16_prefix`): high per-token footprint -> burst
        arrivals trigger LRU eviction cascades; a 1-file repo mutation invalidates the entire
        cached prefix and forces full-context re-prefill.
      - KVHawk 3-bit `.kvimage` + `.kvlayer` (`kvhawk_3bit_kvimage`): 5.12x smaller per-token
        footprint -> absorbs multi-agent bursts inside the exact same VRAM budget without
        eviction thrash; 1-file mutations swap only the mutated `.kvlayer` segment.
    """

    def __init__(
        self,
        *,
        policy: CachePolicy,
        vram_budget_bytes: int,
        bytes_per_token: int | None = None,
        recovery_threshold_multiplier: float = 1.25,
    ) -> None:
        if policy not in ("stock_bf16_prefix", "kvhawk_3bit_kvimage"):
            raise ValueError(f"Unsupported policy={policy!r}")
        if vram_budget_bytes <= 0:
            raise ValueError(f"vram_budget_bytes must be > 0, got {vram_budget_bytes}")
        self.policy: CachePolicy = policy
        self.vram_budget_bytes = int(vram_budget_bytes)
        if bytes_per_token is None:
            bytes_per_token = (
                DEFAULT_BF16_BYTES_PER_TOKEN
                if policy == "stock_bf16_prefix"
                else DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN
            )
        self.bytes_per_token = int(bytes_per_token)
        self.recovery_threshold_multiplier = float(recovery_threshold_multiplier)

        self._pool: OrderedDict[str, CacheEntry] = OrderedDict()
        self._resident_bytes: int = 0
        self._peak_bytes: int = 0
        self._step: int = 0
        self._eviction_count: int = 0
        self._traces: list[BurstTurnTrace] = []

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    @property
    def peak_bytes(self) -> int:
        return self._peak_bytes

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    @property
    def resident_workspaces(self) -> list[str]:
        return list(self._pool.keys())

    def entry_size_bytes(self, num_tokens: int) -> int:
        return int(num_tokens) * self.bytes_per_token

    def is_resident(self, workspace_id: str) -> bool:
        return workspace_id in self._pool

    def _evict_to_fit(self, needed_bytes: int, *, exclude: str | None = None) -> list[str]:
        evicted: list[str] = []
        while self._resident_bytes + needed_bytes > self.vram_budget_bytes and self._pool:
            victim_key: str | None = None
            for k, entry in self._pool.items():
                if k == exclude:
                    continue
                if not entry.pinned:
                    victim_key = k
                    break
            if victim_key is None:
                # Fall back to oldest non-excluded entry if all are pinned
                for k in self._pool:
                    if k != exclude:
                        victim_key = k
                        break
            if victim_key is None:
                break
            victim = self._pool.pop(victim_key)
            self._resident_bytes -= victim.size_bytes
            self._eviction_count += 1
            evicted.append(victim_key)
        return evicted

    def admit_or_access(
        self,
        *,
        workspace_id: str,
        num_tokens: int,
        phase: BurstPhase,
        mutation_applied: bool = False,
        measured_ttft_ms: float | None = None,
        config: BurstTrafficConfig | None = None,
        pinned: bool = False,
    ) -> BurstTurnTrace:
        """Process one agent turn, updating LRU cache residency and recording TTFT telemetry.

        If `measured_ttft_ms` is provided (from live GPU execution), that exact measurement is
        recorded; otherwise analytical timing from `config` is used.
        """
        self._step += 1
        cfg = config or BurstTrafficConfig(
            vram_budget_bytes=self.vram_budget_bytes,
            bf16_bytes_per_token=self.bytes_per_token
            if self.policy == "stock_bf16_prefix"
            else DEFAULT_BF16_BYTES_PER_TOKEN,
            kvimage_3bit_bytes_per_token=self.bytes_per_token
            if self.policy == "kvhawk_3bit_kvimage"
            else DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
        )
        size_bytes = self.entry_size_bytes(num_tokens)
        evicted: list[str] = []
        full_reprefill_forced = False
        kvlayer_delta_applied = False
        cache_hit = False

        if workspace_id in self._pool:
            entry = self._pool[workspace_id]
            if mutation_applied:
                if self.policy == "stock_bf16_prefix":
                    # Stock prefix cache must invalidate & re-prefill entire workspace on mutation
                    self._pool.pop(workspace_id)
                    self._resident_bytes -= entry.size_bytes
                    evicted.extend(self._evict_to_fit(size_bytes, exclude=workspace_id))
                    if size_bytes <= self.vram_budget_bytes:
                        self._pool[workspace_id] = CacheEntry(
                            workspace_id=workspace_id,
                            num_tokens=num_tokens,
                            size_bytes=size_bytes,
                            version=entry.version + 1,
                            pinned=pinned,
                            last_access_step=self._step,
                            hits=0,
                        )
                        self._resident_bytes += size_bytes
                    cache_hit = False
                    full_reprefill_forced = True
                else:
                    # KVHawk 3-bit .kvimage + .kvlayer: swap only the mutated file segment
                    delta_bytes = size_bytes - entry.size_bytes
                    if delta_bytes > 0:
                        evicted.extend(self._evict_to_fit(delta_bytes, exclude=workspace_id))
                    entry.num_tokens = num_tokens
                    self._resident_bytes += delta_bytes
                    entry.size_bytes = size_bytes
                    entry.version += 1
                    entry.last_access_step = self._step
                    entry.hits += 1
                    self._pool.move_to_end(workspace_id)
                    cache_hit = True
                    kvlayer_delta_applied = True
            else:
                entry.last_access_step = self._step
                entry.hits += 1
                self._pool.move_to_end(workspace_id)
                cache_hit = True
        else:
            # Cache miss: admit into bounded VRAM pool (evicting LRU entries if over budget)
            evicted.extend(self._evict_to_fit(size_bytes, exclude=workspace_id))
            if size_bytes <= self.vram_budget_bytes:
                self._pool[workspace_id] = CacheEntry(
                    workspace_id=workspace_id,
                    num_tokens=num_tokens,
                    size_bytes=size_bytes,
                    version=1,
                    pinned=pinned,
                    last_access_step=self._step,
                    hits=0,
                )
                self._resident_bytes += size_bytes
            cache_hit = False
            if self.policy == "stock_bf16_prefix":
                full_reprefill_forced = True
            else:
                # For KVHawk .kvimage, a workspace already minted on disk pages in via 3-bit
                # RoPE-on-page-in rather than full BF16 prefill; mutation adds only delta mint.
                kvlayer_delta_applied = bool(mutation_applied)

        if self._resident_bytes > self._peak_bytes:
            self._peak_bytes = self._resident_bytes

        if measured_ttft_ms is not None:
            ttft_ms = float(measured_ttft_ms)
        else:
            if self.policy == "stock_bf16_prefix":
                if cache_hit:
                    ttft_ms = cfg.bf16_hit_ttft_ms
                else:
                    ttft_ms = cfg.bf16_hit_ttft_ms + (num_tokens / cfg.bf16_prefill_tok_per_s) * 1000.0
            else:
                page_in_ms = (num_tokens / cfg.kvimage_page_in_tok_per_s) * 1000.0
                delta_ms = cfg.kvlayer_delta_mint_ms if kvlayer_delta_applied else 0.0
                ttft_ms = cfg.kvimage_base_ttft_ms + page_in_ms + delta_ms

        trace = BurstTurnTrace(
            step=self._step,
            phase=phase,
            workspace_id=workspace_id,
            policy=self.policy,
            cache_hit=cache_hit,
            evicted_workspaces=evicted,
            mutation_applied=mutation_applied,
            full_reprefill_forced=full_reprefill_forced,
            kvlayer_delta_applied=kvlayer_delta_applied,
            ttft_ms=ttft_ms,
            resident_bytes_after=self._resident_bytes,
            resident_workspaces_after=len(self._pool),
        )
        self._traces.append(trace)
        return trace

    def summarize(self) -> BurstsOutlastReport:
        """Compute `BurstsOutlast` phase summaries, tail degradation, and recovery metrics."""
        def _phase_summary(phase: BurstPhase) -> BurstPhaseSummary:
            pts = [t for t in self._traces if t.phase == phase]
            ttfts = [t.ttft_ms for t in pts]
            hits = sum(1 for t in pts if t.cache_hit)
            evicts = sum(len(t.evicted_workspaces) for t in pts)
            reprefills = sum(1 for t in pts if t.full_reprefill_forced)
            deltas = sum(1 for t in pts if t.kvlayer_delta_applied)
            n = len(pts)
            return BurstPhaseSummary(
                phase=phase,
                num_turns=n,
                cache_hits=hits,
                cache_hit_rate=(hits / n) if n else 0.0,
                evictions=evicts,
                full_reprefills=reprefills,
                kvlayer_deltas=deltas,
                ttft_p50_ms=round(percentile_linear(ttfts, 50.0), 2),
                ttft_p95_ms=round(percentile_linear(ttfts, 95.0), 2),
                ttft_mean_ms=round((sum(ttfts) / n) if n else 0.0, 2),
            )

        pre = _phase_summary("pre_burst")
        burst = _phase_summary("burst")
        post = _phase_summary("post_burst")

        total = len(self._traces)
        total_hits = sum(1 for t in self._traces if t.cache_hit)
        total_reprefills = sum(1 for t in self._traces if t.full_reprefill_forced)
        total_deltas = sum(1 for t in self._traces if t.kvlayer_delta_applied)

        # Persistent tail-latency degradation: post-burst p95 / pre-burst p95
        denom = pre.ttft_p95_ms if pre.ttft_p95_ms > 0 else 1.0
        degradation = post.ttft_p95_ms / denom

        # Recovery time: how many post-burst turns & ms until TTFT returns within
        # `recovery_threshold_multiplier * pre.ttft_p50_ms` (and stays there for 2 consecutive turns
        # or reaches end of post-burst cleanly).
        baseline_target = max(pre.ttft_p50_ms, 1.0) * self.recovery_threshold_multiplier
        post_traces = [t for t in self._traces if t.phase == "post_burst"]
        recovery_turns = 0
        recovery_time_ms = 0.0
        recovered = True
        if post_traces:
            first_degraded_idx: int | None = None
            for idx, tr in enumerate(post_traces):
                if tr.ttft_ms > baseline_target:
                    first_degraded_idx = idx
                    break
            if first_degraded_idx is not None:
                recovered = False
                for idx in range(first_degraded_idx, len(post_traces)):
                    tr = post_traces[idx]
                    if tr.ttft_ms <= baseline_target:
                        recovered = True
                        break
                    recovery_turns += 1
                    recovery_time_ms += tr.ttft_ms

        return BurstsOutlastReport(
            policy=self.policy,
            vram_budget_gib=self.vram_budget_bytes / float(1024**3),
            bytes_per_token=self.bytes_per_token,
            total_turns=total,
            cache_hits=total_hits,
            cache_hit_rate=(total_hits / total) if total else 0.0,
            eviction_count=self._eviction_count,
            eviction_thrash_rate=(self._eviction_count / total) if total else 0.0,
            full_reprefill_count=total_reprefills,
            kvlayer_delta_count=total_deltas,
            peak_vram_gib=self._peak_bytes / float(1024**3),
            pre_burst=pre,
            burst=burst,
            post_burst=post,
            persistent_tail_degradation_ratio=degradation,
            recovery_turns=recovery_turns,
            recovery_time_ms=recovery_time_ms,
            recovered=recovered,
            traces=list(self._traces),
        )


def simulate_bursts_outlast(config: BurstTrafficConfig | None = None) -> dict[str, Any]:
    """Run deterministic analytical `BurstsOutlast` comparison: Stock BF16 vs KVHawk 3-bit."""
    cfg = config or BurstTrafficConfig()

    # Build deterministic multi-agent arrival schedule
    schedule: list[tuple[BurstPhase, str, bool]] = []
    # Warm-up pre-burst turns on primary workspaces
    for i in range(cfg.pre_burst_turns):
        ws = f"repo_primary_{i % cfg.primary_repos}"
        schedule.append(("pre_burst", ws, False))
    # Burst storm: concurrent arrivals from new workspaces
    for i in range(cfg.burst_turns):
        ws = f"repo_burst_{i % cfg.burst_repos}"
        schedule.append(("burst", ws, False))
    # Post-burst recovery returning to primary workspaces (with live file mutations on first k turns)
    for i in range(cfg.post_burst_turns):
        ws = f"repo_primary_{i % cfg.primary_repos}"
        mutated = i < cfg.mutated_post_burst_turns
        schedule.append(("post_burst", ws, mutated))

    stock = BurstAdmissionController(
        policy="stock_bf16_prefix",
        vram_budget_bytes=cfg.vram_budget_bytes,
        bytes_per_token=cfg.bf16_bytes_per_token,
        recovery_threshold_multiplier=cfg.recovery_threshold_multiplier,
    )
    kvhawk = BurstAdmissionController(
        policy="kvhawk_3bit_kvimage",
        vram_budget_bytes=cfg.vram_budget_bytes,
        bytes_per_token=cfg.kvimage_3bit_bytes_per_token,
        recovery_threshold_multiplier=cfg.recovery_threshold_multiplier,
    )

    # Pre-warm primary repos before measuring pre-burst steady state
    for idx in range(cfg.primary_repos):
        ws = f"repo_primary_{idx}"
        for ctrl in (stock, kvhawk):
            size_bytes = ctrl.entry_size_bytes(cfg.tokens_per_repo)
            if size_bytes <= ctrl.vram_budget_bytes and ctrl._resident_bytes + size_bytes <= ctrl.vram_budget_bytes:
                ctrl._pool[ws] = CacheEntry(
                    workspace_id=ws,
                    num_tokens=cfg.tokens_per_repo,
                    size_bytes=size_bytes,
                )
                ctrl._resident_bytes += size_bytes
                ctrl._peak_bytes = max(ctrl._peak_bytes, ctrl._resident_bytes)

    for phase, ws, mutated in schedule:
        stock.admit_or_access(
            workspace_id=ws,
            num_tokens=cfg.tokens_per_repo,
            phase=phase,
            mutation_applied=mutated,
            config=cfg,
        )
        kvhawk.admit_or_access(
            workspace_id=ws,
            num_tokens=cfg.tokens_per_repo,
            phase=phase,
            mutation_applied=mutated,
            config=cfg,
        )

    stock_rep = stock.summarize()
    kvhawk_rep = kvhawk.summarize()

    post_p95_speedup = (
        stock_rep.post_burst.ttft_p95_ms / kvhawk_rep.post_burst.ttft_p95_ms
        if kvhawk_rep.post_burst.ttft_p95_ms > 0
        else 0.0
    )
    return {
        "schema": HYBRID_GATEWAY_ECONOMICS_SCHEMA,
        "compression_ratio": round(cfg.compression_ratio, 4),
        "vram_budget_gib": round(cfg.vram_budget_bytes / float(1024**3), 4),
        "stock_bf16_prefix": stock_rep.to_dict(),
        "kvhawk_3bit_kvimage": kvhawk_rep.to_dict(),
        "comparison": {
            "evictions_eliminated": stock_rep.eviction_count - kvhawk_rep.eviction_count,
            "post_burst_p95_speedup": round(post_p95_speedup, 3),
            "stock_degradation_ratio": round(stock_rep.persistent_tail_degradation_ratio, 3),
            "kvhawk_degradation_ratio": round(kvhawk_rep.persistent_tail_degradation_ratio, 3),
            "stock_recovery_turns": stock_rep.recovery_turns,
            "kvhawk_recovery_turns": kvhawk_rep.recovery_turns,
        },
    }


# ---------------------------------------------------------------------------
# 2. `PhysCostContext` (KVH-254) + `KV-Repurpose` (KVH-257) Accounting Ledger
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PricingProfile:
    """Transparent pricing & physical power profile for `PhysCostContext`."""

    cloud_price_per_1m_in_usd: float = DEFAULT_UPSTREAM_PRICE_IN   # e.g., $3.00 / 1M input tokens
    cloud_price_per_1m_out_usd: float = DEFAULT_UPSTREAM_PRICE_OUT  # e.g., $15.00 / 1M output tokens
    local_gpu_usd_per_hour: float = 0.80                           # e.g., Colab/cloud L4 ~$0.80/hr
    electricity_usd_per_kwh: float = 0.15
    gpu_tdp_watts: float = 72.0                                    # NVIDIA L4 72W TDP


@dataclass
class TaskAccountingRecord:
    """Single task/turn physical + economic record in `PhysCostLedger`."""

    task_id: str
    arm: str
    phase: BurstPhase
    workspace_id: str
    task_kind: str
    total_context_tokens: int
    cloud_input_tokens_routed: int
    cloud_output_tokens: int
    local_kvimage_tokens_offloaded: int
    repurposed_prefix: bool
    cache_hit: bool
    mutation_applied: bool
    stale_code_error: bool
    task_correct: bool
    ttft_ms: float
    total_latency_ms: float
    vram_gib: float
    gpu_power_watts: float | None = None
    amortized_mint_ms: float = 0.0

    def cloud_cost_usd(self, pricing: PricingProfile) -> float:
        return (
            (self.cloud_input_tokens_routed / 1_000_000.0) * pricing.cloud_price_per_1m_in_usd
            + (self.cloud_output_tokens / 1_000_000.0) * pricing.cloud_price_per_1m_out_usd
        )

    def local_compute_seconds(self) -> float:
        return max(0.0, (self.total_latency_ms + self.amortized_mint_ms) / 1000.0)

    def local_cost_usd(self, pricing: PricingProfile) -> float:
        secs = self.local_compute_seconds()
        gpu_rental = (secs / 3600.0) * pricing.local_gpu_usd_per_hour
        watts = float(self.gpu_power_watts) if self.gpu_power_watts is not None else pricing.gpu_tdp_watts
        kwh = (watts * secs) / 3_600_000.0
        return gpu_rental + kwh * pricing.electricity_usd_per_kwh

    def total_cost_usd(self, pricing: PricingProfile) -> float:
        return self.cloud_cost_usd(pricing) + self.local_cost_usd(pricing)

    def energy_joules(self, pricing: PricingProfile) -> float:
        watts = float(self.gpu_power_watts) if self.gpu_power_watts is not None else pricing.gpu_tdp_watts
        return watts * self.local_compute_seconds()

    def vram_gib_seconds(self) -> float:
        return max(0.0, self.vram_gib) * self.local_compute_seconds()


class PhysCostLedger:
    """Quality-constrained physical & dollar accounting ledger (`PhysCostContext` KVH-254 + `KV-Repurpose` KVH-257)."""

    def __init__(self, pricing: PricingProfile | None = None) -> None:
        self.pricing = pricing or PricingProfile()
        self._records: list[TaskAccountingRecord] = []

    @property
    def records(self) -> list[TaskAccountingRecord]:
        return list(self._records)

    def record(self, rec: TaskAccountingRecord) -> None:
        self._records.append(rec)

    def arms(self) -> list[str]:
        seen: list[str] = []
        for r in self._records:
            if r.arm not in seen:
                seen.append(r.arm)
        return seen

    def summarize_arm(self, arm: str) -> dict[str, Any]:
        recs = [r for r in self._records if r.arm == arm]
        n = len(recs)
        if n == 0:
            return {"arm": arm, "num_tasks": 0}

        correct = sum(1 for r in recs if r.task_correct)
        stale_errors = sum(1 for r in recs if r.stale_code_error)
        mutated_turns = sum(1 for r in recs if r.mutation_applied)
        repurpose_hits = sum(1 for r in recs if r.repurposed_prefix)
        cache_hits = sum(1 for r in recs if r.cache_hit)

        total_ctx_tokens = sum(r.total_context_tokens for r in recs)
        cloud_in_tokens = sum(r.cloud_input_tokens_routed for r in recs)
        cloud_out_tokens = sum(r.cloud_output_tokens for r in recs)
        local_kv_tokens = sum(r.local_kvimage_tokens_offloaded for r in recs)

        cloud_token_cut_pct = (
            100.0 * (1.0 - (cloud_in_tokens / float(total_ctx_tokens)))
            if total_ctx_tokens > 0
            else 0.0
        )

        cloud_usd = sum(r.cloud_cost_usd(self.pricing) for r in recs)
        local_usd = sum(r.local_cost_usd(self.pricing) for r in recs)
        total_usd = cloud_usd + local_usd
        cost_per_task = total_usd / n
        cost_per_correct_task = (total_usd / correct) if correct > 0 else float("inf")

        joules = [r.energy_joules(self.pricing) for r in recs]
        vram_s = [r.vram_gib_seconds() for r in recs]
        ttfts = [r.ttft_ms for r in recs]
        lats = [r.total_latency_ms for r in recs]
        peak_vram = max(r.vram_gib for r in recs)

        distinct_workspaces = len({r.workspace_id for r in recs})
        repurpose_amortization = (repurpose_hits / float(distinct_workspaces)) if distinct_workspaces > 0 else 0.0

        return {
            "arm": arm,
            "num_tasks": n,
            "tasks_correct": correct,
            "accuracy_pct": round(100.0 * correct / n, 2),
            "mutated_turns": mutated_turns,
            "stale_code_errors": stale_errors,
            "stale_error_rate_pct": round((100.0 * stale_errors / mutated_turns) if mutated_turns else 0.0, 2),
            "cache_hits": cache_hits,
            "cache_hit_rate_pct": round(100.0 * cache_hits / n, 2),
            "repurpose_hits": repurpose_hits,
            "repurpose_hit_rate_pct": round(100.0 * repurpose_hits / n, 2),
            "repurpose_amortization_factor": round(repurpose_amortization, 3),
            "total_context_tokens": total_ctx_tokens,
            "cloud_input_tokens_routed": cloud_in_tokens,
            "cloud_output_tokens": cloud_out_tokens,
            "local_kvimage_tokens_offloaded": local_kv_tokens,
            "cloud_token_cut_pct": round(cloud_token_cut_pct, 2),
            "cloud_cost_usd": round(cloud_usd, 6),
            "local_cost_usd": round(local_usd, 6),
            "total_cost_usd": round(total_usd, 6),
            "cost_per_task_usd": round(cost_per_task, 6),
            "cost_per_correct_task_usd": round(cost_per_correct_task, 6)
            if math.isfinite(cost_per_correct_task)
            else None,
            "total_energy_joules": round(sum(joules), 2),
            "mean_energy_joules_per_task": round(sum(joules) / n, 2),
            "total_vram_gib_seconds": round(sum(vram_s), 3),
            "mean_vram_gib_seconds_per_task": round(sum(vram_s) / n, 3),
            "peak_vram_gib": round(peak_vram, 4),
            "ttft_p50_ms": round(percentile_linear(ttfts, 50.0), 2),
            "ttft_p95_ms": round(percentile_linear(ttfts, 95.0), 2),
            "latency_p50_ms": round(percentile_linear(lats, 50.0), 2),
            "latency_p95_ms": round(percentile_linear(lats, 95.0), 2),
        }

    def compare_arms(self, baseline_arm: str, candidate_arm: str) -> dict[str, Any]:
        base = self.summarize_arm(baseline_arm)
        cand = self.summarize_arm(candidate_arm)
        if base.get("num_tasks", 0) == 0 or cand.get("num_tasks", 0) == 0:
            return {"baseline_arm": baseline_arm, "candidate_arm": candidate_arm, "valid": False}

        base_cpt = float(base["cost_per_task_usd"])
        cand_cpt = float(cand["cost_per_task_usd"])
        cost_savings_pct = (100.0 * (1.0 - cand_cpt / base_cpt)) if base_cpt > 0 else 0.0

        base_cpct = base.get("cost_per_correct_task_usd")
        cand_cpct = cand.get("cost_per_correct_task_usd")
        if base_cpct and cand_cpct and base_cpct > 0:
            quality_adj_savings_pct = 100.0 * (1.0 - cand_cpct / base_cpct)
        else:
            quality_adj_savings_pct = 0.0

        ttft_p50_speedup = (
            base["ttft_p50_ms"] / cand["ttft_p50_ms"] if cand["ttft_p50_ms"] > 0 else 0.0
        )
        ttft_p95_speedup = (
            base["ttft_p95_ms"] / cand["ttft_p95_ms"] if cand["ttft_p95_ms"] > 0 else 0.0
        )
        joules_ratio = (
            cand["mean_energy_joules_per_task"] / base["mean_energy_joules_per_task"]
            if base["mean_energy_joules_per_task"] > 0
            else 0.0
        )
        vram_s_ratio = (
            cand["mean_vram_gib_seconds_per_task"] / base["mean_vram_gib_seconds_per_task"]
            if base["mean_vram_gib_seconds_per_task"] > 0
            else 0.0
        )

        return {
            "valid": True,
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
            "cost_per_task_savings_pct": round(cost_savings_pct, 2),
            "cost_per_correct_task_savings_pct": round(quality_adj_savings_pct, 2),
            "cloud_token_cut_pct": cand["cloud_token_cut_pct"],
            "ttft_p50_speedup": round(ttft_p50_speedup, 3),
            "ttft_p95_speedup": round(ttft_p95_speedup, 3),
            "energy_joules_ratio": round(joules_ratio, 3),
            "vram_gib_seconds_ratio": round(vram_s_ratio, 3),
            "accuracy_delta_pct": round(cand["accuracy_pct"] - base["accuracy_pct"], 2),
            "stale_code_errors_delta": cand["stale_code_errors"] - base["stale_code_errors"],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": HYBRID_GATEWAY_ECONOMICS_SCHEMA,
            "pricing": asdict(self.pricing),
            "arms": {arm: self.summarize_arm(arm) for arm in self.arms()},
        }


# ---------------------------------------------------------------------------
# 3. `kvhawk up` Hybrid Gateway Config / Hardware Auto-Detect / Launcher Helper
# ---------------------------------------------------------------------------
def _parse_gpu_memory_mib(mem_str: str) -> int:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(MiB|MB|GiB|GB)?", str(mem_str or ""), re.IGNORECASE)
    if not m:
        return 0
    val = float(m.group(1))
    unit = (m.group(2) or "MiB").lower()
    if unit in ("gib", "gb"):
        return int(round(val * 1024.0))
    return int(round(val))


def detect_gateway_hardware() -> dict[str, Any]:
    """Zero-PyTorch hardware probe building on `kvhawk.up.detect_environment()`.

    Returns GPU inventory, total VRAM GiB, and recommended 3-bit KV cache pool budget.
    """
    env = detect_environment()
    gpus = env.get("gpus") or []
    vram_mib_list = [_parse_gpu_memory_mib(g.get("memory", "")) for g in gpus]
    primary_vram_gib = (vram_mib_list[0] / 1024.0) if vram_mib_list else 0.0

    # Reserve ~16 GiB for 7B/8B BF16 weights + activations on 22-24 GiB cards, or 25% of VRAM
    if primary_vram_gib >= 20.0:
        recommended_kv_budget_gib = round(min(4.0, max(1.0, primary_vram_gib - 16.5)), 2)
        recommended_profile = "tier_b_3bit_gpu"
    elif primary_vram_gib >= 8.0:
        recommended_kv_budget_gib = round(max(0.5, primary_vram_gib * 0.15), 2)
        recommended_profile = "tier_b_3bit_gpu_compact"
    else:
        recommended_kv_budget_gib = 0.0
        recommended_profile = "tier_a_cpu_zero_pytorch"

    return {
        **env,
        "primary_gpu_vram_gib": round(primary_vram_gib, 2),
        "recommended_kv_budget_gib": recommended_kv_budget_gib,
        "recommended_profile": recommended_profile,
    }


@dataclass(frozen=True)
class HybridGatewayConfig:
    """Declarative configuration for launching `kvhawk up` with `PhysCostContext` + `BurstsOutlast`."""

    repo_path: str = "."
    host: str = DEFAULT_UP_HOST
    port: int = DEFAULT_UP_PORT
    store_dir: str | None = None
    index_mode: Literal["lexical", "hybrid_cpu"] = "lexical"
    gateway_mode: GatewayMode = "managed_hybrid"
    upstream_url: str | None = None
    upstream_model: str | None = None
    upstream_api_key_env: str = DEFAULT_UPSTREAM_API_KEY_ENV
    gpu: bool = False
    gpu_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    gpu_dry_run: bool = False
    local_first: bool = True
    watch: bool = True
    vram_budget_gib: float = 0.75
    pricing: PricingProfile = field(default_factory=PricingProfile)
    mcp_mode: Literal["lexical", "hybrid_cpu"] = "lexical"

    def to_gateway_config(self) -> GatewayConfig:
        """Bridge cleanly to core `kvhawk.gateway.GatewayConfig`."""
        return GatewayConfig(
            mode=self.gateway_mode,
            local_model=self.gpu_model if self.gpu else "kvhawk-managed-hybrid",
            managed_endpoint=self.upstream_url,
            managed_model=self.upstream_model or "managed-frontier-model",
            managed_api_key_env=self.upstream_api_key_env,
        )


def build_hybrid_gateway_routes(cfg: HybridGatewayConfig, *, bound_port: int | None = None) -> dict[str, Any]:
    """Build OpenAI-compatible + MCP + economics route manifest for `kvhawk up`."""
    port = int(bound_port if bound_port is not None else cfg.port)
    repo_p = Path(cfg.repo_path).resolve()
    model_id = cfg.upstream_model or (cfg.gpu_model if cfg.gpu else "kvhawk-managed-hybrid")
    client_configs = build_client_configs(
        repo_path=repo_p,
        host=cfg.host,
        port=port,
        model_id=model_id,
    )
    return {
        "schema": HYBRID_GATEWAY_ECONOMICS_SCHEMA,
        "gateway_mode": cfg.gateway_mode,
        "local_first": cfg.local_first,
        "openai_compat": {
            "base_url": client_configs["base_url"],
            "endpoints": client_configs["endpoints"],
            "model_id": model_id,
        },
        "mcp": {
            "command": "kvhawk-mcp",
            "args": [str(repo_p), "--mode", cfg.mcp_mode],
            "claude_cli": client_configs["claude_code_mcp"]["cli"],
            "mcp_json": client_configs["claude_code_mcp"]["mcp_json"],
        },
        "clients": {
            "cline": client_configs["cline"],
            "continue": client_configs["continue"],
            "aider": client_configs["aider"],
        },
        "economics": {
            "vram_budget_gib": cfg.vram_budget_gib,
            "pricing": asdict(cfg.pricing),
        },
    }


class HybridGatewayLauncher:
    """High-level `kvhawk up` launcher wiring `KVHawkUpRuntime` + `PhysCostLedger` + `BurstAdmissionController`."""

    def __init__(self, config: HybridGatewayConfig) -> None:
        self.config = config
        self.hardware = detect_gateway_hardware()
        self.ledger = PhysCostLedger(pricing=config.pricing)
        self.burst_controller = BurstAdmissionController(
            policy="kvhawk_3bit_kvimage",
            vram_budget_bytes=max(1, int(config.vram_budget_gib * (1024**3))),
            bytes_per_token=DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
        )
        self.runtime = KVHawkUpRuntime(
            repo_path=Path(config.repo_path).resolve(),
            host=config.host,
            port=config.port,
            store_dir=config.store_dir,
            mode=config.index_mode,
            gateway_mode=config.gateway_mode,
            upstream_url=config.upstream_url,
            upstream_model=config.upstream_model,
            upstream_api_key_env=config.upstream_api_key_env,
            upstream_price_per_1m_in=config.pricing.cloud_price_per_1m_in_usd,
            upstream_price_per_1m_out=config.pricing.cloud_price_per_1m_out_usd,
            local_first=config.local_first,
            gpu=config.gpu,
            gpu_model=config.gpu_model,
            gpu_dry_run=config.gpu_dry_run,
            watch=config.watch,
        )

    def start(self) -> dict[str, Any]:
        info = self.runtime.start()
        routes = build_hybrid_gateway_routes(self.config, bound_port=self.runtime.bound_port)
        return {
            **info,
            "hardware": self.hardware,
            "routes": routes,
            "economics": self.economics_snapshot(),
        }

    def self_check(self) -> dict[str, Any]:
        return self.runtime.self_check()

    def economics_snapshot(self) -> dict[str, Any]:
        return {
            "ledger": self.ledger.to_dict(),
            "burst_controller": self.burst_controller.summarize().to_dict(),
        }

    def stop(self) -> None:
        self.runtime.stop()


__all__ = [
    "BurstAdmissionController",
    "BurstPhase",
    "BurstPhaseSummary",
    "BurstTrafficConfig",
    "BurstTurnTrace",
    "BurstsOutlastReport",
    "CacheEntry",
    "CachePolicy",
    "DEFAULT_BF16_BYTES_PER_TOKEN",
    "DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN",
    "GatewayConfig",
    "HYBRID_GATEWAY_ECONOMICS_SCHEMA",
    "HybridGatewayConfig",
    "HybridGatewayLauncher",
    "PhysCostLedger",
    "PricingProfile",
    "TaskAccountingRecord",
    "build_hybrid_gateway_routes",
    "detect_gateway_hardware",
    "percentile_linear",
    "simulate_bursts_outlast",
]
