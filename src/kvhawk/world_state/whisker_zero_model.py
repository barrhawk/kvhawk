"""KVHawk v2.0 Track 2: From-Scratch Zero-Base-Model `KVHawk-Whisker-Zero`.

A 100% clean-room, from-scratch (~121M param) Reactive Whisker Transformer with:
  - 100% Native Global NoPE (zero RoPE rotation cost on Whisker pointer flips & splices)
  - Native 3-Bit STE Quantized KV Cache built directly into attention from step 0
  - Native Post-SDPA `G1` Sigmoid Head-Router (`ExecMode.REFLEX` / `CARTRIDGE` / `PROCEDURAL`)
  - Native `L-4` Interrupt / Uncertainty Probe
  - Speculative Whisker KV Pre-Loading (`arm_whisker`, `commit_whisker`, `drop_whisker`)
  - 100% Glass-Box Introspection API (`inspect_state()`)

PyTorch module (lazily exposed by `kvhawk.world_state.__init__` to preserve `ZERO_TORCH_OK`).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvhawk.world_state.gated_attention import ExecMode, RMSNorm


# ---------------------------------------------------------------------------
# Compact Structured + Byte-Fallback Vocabulary (vocab_size = 2048)
# ---------------------------------------------------------------------------

CORE_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    # World-state opcodes
    "<tick>",
    "<noop>",
    "<ground>",
    "<spawn>",
    "<compact>",
    # Whisker opcodes
    "<arm_whisker:0>",
    "<arm_whisker:1>",
    "<arm_whisker:2>",
    "<arm_whisker:3>",
    "<commit_whisker:0>",
    "<commit_whisker:1>",
    "<commit_whisker:2>",
    "<commit_whisker:3>",
    "<drop_whisker>",
    # Reflex / Diablo 2 action opcodes
    "<act:rejuv>",
    "<act:teleport>",
    "<act:move>",
    "<act:cast>",
    "<act:potion>",
    # Stream / channel delimiters & interrupts
    "<speak>",
    "</speak>",
    "<text>",
    "</text>",
    "<interrupt>",
    "<interrupt:hp_crit>",
    "<interrupt:build_fail>",
    "<interrupt:build_ok>",
    "<interrupt:notif>",
    "<user>",
    "</user>",
    "<sys>",
    "</sys>",
    "<dir>",
    "</dir>",
    "<whisker>",
    "</whisker>",
    "<state>",
    "</state>",
    "<query>",
    "</query>",
    "<clean>",
    "<drift>",
    "<ready>",
    "<prereq_ok>",
    "<prereq_missing>",
    "<partial>",
    "</partial>",
    "<final>",
    "</final>",
)

LEAF_TOKENS: tuple[str, ...] = tuple(f"<leaf_{i:02d}>" for i in range(64))

DOMAIN_WORDPIECE_TOKENS: tuple[str, ...] = (
    # Common reactive / systems / gaming / conversation terms
    " ",
    "\n",
    ":",
    "=",
    "->",
    "|",
    "/",
    ".",
    ",",
    "?",
    "!",
    "-",
    "_",
    "(",
    ")",
    "[",
    "]",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "hp",
    "mp",
    "pos",
    "boss",
    "mephisto",
    "baal",
    "diablo",
    "andariel",
    "duriel",
    "chaos",
    "sanctuary",
    "town",
    "portal",
    "safe",
    "crit",
    "low",
    "ok",
    "warn",
    "err",
    "fail",
    "pass",
    "build",
    "test",
    "ci",
    "deploy",
    "git",
    "commit",
    "branch",
    "merge",
    "pr",
    "issue",
    "alert",
    "email",
    "msg",
    "ping",
    "idle",
    "active",
    "stale",
    "fresh",
    "sync",
    "kv",
    "cache",
    "page",
    "slot",
    "leaf",
    "dir",
    "hop",
    "ptr",
    "route",
    "index",
    "shard",
    "cluster",
    "node",
    "gpu",
    "cpu",
    "ram",
    "disk",
    "nvme",
    "net",
    "rpc",
    "api",
    "sql",
    "db",
    "auth",
    "key",
    "token",
    "user",
    "agent",
    "task",
    "plan",
    "step",
    "done",
    "wait",
    "run",
    "stop",
    "kill",
    "retry",
    "check",
    "verify",
    "status",
    "report",
    "summary",
    "weather",
    "calendar",
    "meeting",
    "timer",
    "alarm",
    "music",
    "code",
    "bug",
    "fix",
    "patch",
    "diff",
    "log",
    "trace",
    "stack",
    "metric",
    "latency",
    "throughput",
    "memory",
    "kernel",
    "shader",
    "tensor",
    "weight",
    "layer",
    "head",
    "gate",
    "probe",
    "reflex",
    "cartridge",
    "procedural",
    "whisker",
    "arm",
    "drop",
    "ground",
    "spawn",
    "compact",
    "noop",
    "tick",
    "what",
    "where",
    "when",
    "why",
    "how",
    "who",
    "is",
    "are",
    "was",
    "were",
    "the",
    "a",
    "an",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "from",
    "by",
    "about",
    "my",
    "your",
    "our",
    "this",
    "that",
    "it",
    "we",
    "you",
    "i",
    "can",
    "will",
    "should",
    "need",
    "now",
    "next",
    "last",
    "today",
    "tomorrow",
    "open",
    "close",
    "start",
    "finish",
    "update",
    "delete",
    "create",
    "fetch",
    "load",
    "save",
    "send",
    "read",
    "write",
    "find",
    "search",
    "show",
    "tell",
    "give",
    "help",
    "please",
    "yes",
    "no",
    "true",
    "false",
    "none",
    "null",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "prod",
    "staging",
    "dev",
    "main",
    "v1",
    "v2",
    "sec",
    "ms",
    "hz",
    "gb",
    "mb",
    "kb",
    "pct",
    "dir0",
    "dir1",
    "dir2",
    "dir3",
    "dir4",
    "dir5",
    "dir6",
    "dir7",
    "d0",
    "d1",
    "d2",
    "d3",
    "d4",
    "d5",
    "d6",
    "d7",
    "s0",
    "s1",
    "s2",
    "s3",
    "k0",
    "k1",
    "k2",
    "k3",
    "k4",
    "k5",
    "k6",
    "k7",
)


class WhiskerZeroTokenizer:
    """Deterministic, zero-dependency 2048-vocab structured + byte-fallback tokenizer.

    Every KVHawk world-state opcode (`<tick>`, `<noop>`, `<arm_whisker:0..3>`,
    `<commit_whisker:0..3>`, `<leaf_00..63>`, `<act:rejuv>`, etc.) is guaranteed
    to occupy a single atomic token ID.
    """

    def __init__(self, vocab_size: int = 2048) -> None:
        if vocab_size < 512:
            raise ValueError(f"vocab_size must be >= 512, got {vocab_size}")
        self.vocab_size = vocab_size
        self._id_to_tok: list[str] = []
        self._tok_to_id: dict[str, int] = {}

        def _add(tok: str) -> None:
            if tok not in self._tok_to_id:
                idx = len(self._id_to_tok)
                self._id_to_tok.append(tok)
                self._tok_to_id[tok] = idx

        for tok in CORE_SPECIAL_TOKENS:
            _add(tok)
        for tok in LEAF_TOKENS:
            _add(tok)
        for tok in DOMAIN_WORDPIECE_TOKENS:
            _add(tok)

        # 256 byte-fallback tokens so arbitrary UTF-8 strings encode losslessly
        self._byte_offset = len(self._id_to_tok)
        for b in range(256):
            _add(f"<byte_{b:02x}>")

        # Pad remaining slots up to exact vocab_size with reserved opcode/subword slots
        extra_idx = 0
        while len(self._id_to_tok) < vocab_size:
            _add(f"<res_{extra_idx:04d}>")
            extra_idx += 1

        # Precompile regex to split atomic <...> opcodes and words cleanly
        special_escaped = sorted(
            [t for t in self._tok_to_id if t.startswith("<") and t.endswith(">") and not t.startswith("<byte_") and not t.startswith("<res_")],
            key=len,
            reverse=True,
        )
        word_escaped = sorted(
            [t for t in DOMAIN_WORDPIECE_TOKENS if len(t) > 1],
            key=len,
            reverse=True,
        )
        pattern_parts = [re.escape(t) for t in special_escaped] + [
            r"\b(?:" + "|".join(re.escape(w) for w in word_escaped if w.isalnum()) + r")\b",
            r"->",
            r".|\n",
        ]
        self._regex = re.compile("|".join(pattern_parts))

        self.pad_id = self._tok_to_id["<pad>"]
        self.bos_id = self._tok_to_id["<bos>"]
        self.eos_id = self._tok_to_id["<eos>"]
        self.unk_id = self._tok_to_id["<unk>"]

    def token_to_id(self, tok: str) -> int:
        return self._tok_to_id.get(tok, self.unk_id)

    def id_to_token(self, idx: int) -> str:
        if 0 <= idx < len(self._id_to_tok):
            return self._id_to_tok[idx]
        return "<unk>"

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for m in self._regex.finditer(text):
            piece = m.group(0)
            tid = self._tok_to_id.get(piece)
            if tid is not None:
                ids.append(tid)
            else:
                for b in piece.encode("utf-8"):
                    ids.append(self._byte_offset + b)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int] | torch.Tensor, *, skip_special: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        out_parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        skip_set = {self.pad_id, self.bos_id, self.eos_id} if skip_special else set()
        for idx in ids:
            if idx in skip_set:
                continue
            if self._byte_offset <= idx < self._byte_offset + 256:
                byte_buf.append(idx - self._byte_offset)
            else:
                _flush_bytes()
                out_parts.append(self.id_to_token(idx))
        _flush_bytes()
        return "".join(out_parts)


# ---------------------------------------------------------------------------
# Native 3-Bit STE KV Quantization
# ---------------------------------------------------------------------------

def ste_quantize_kv(
    x: torch.Tensor,
    *,
    quant_bits: int | None = 3,
    group_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """Symmetric group-wise Straight-Through Estimator (STE) KV quantization.

    For `quant_bits=3`, uses signed symmetric levels `[-3, -2, -1, 0, 1, 2, 3]`
    (`qmax = 3`) over groups of `group_size` along `head_dim`.
    Returns `(x_quant_ste, snr_db)`.
    """
    if quant_bits is None or quant_bits >= 16:
        return x, float("inf")
    if quant_bits < 2 or quant_bits > 8:
        raise ValueError(f"quant_bits must be in [2, 8] or None, got {quant_bits}")

    qmax = float((1 << (quant_bits - 1)) - 1)  # 3 for 3-bit
    orig_shape = x.shape
    head_dim = orig_shape[-1]
    if head_dim % group_size != 0:
        group_size = head_dim

    xg = x.reshape(*orig_shape[:-1], head_dim // group_size, group_size)
    xf = xg.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    x_dq = (q * scale).to(x.dtype).reshape(orig_shape)

    # Compute glass-box quantization SNR (dB) without tracking grad
    with torch.no_grad():
        sig_power = x.float().pow(2).mean().clamp_min(1e-12)
        err_power = (x.float() - x_dq.float()).pow(2).mean().clamp_min(1e-12)
        snr_db = float((10.0 * torch.log10(sig_power / err_power)).item())

    # Straight-through estimator: forward uses quantized value, backward passes exact grad
    x_ste = x + (x_dq - x).detach()
    return x_ste, snr_db


# ---------------------------------------------------------------------------
# Whisker Speculative KV Cache
# ---------------------------------------------------------------------------

@dataclass
class WhiskerSlot:
    """Pre-loaded speculative Whisker KV cache slot (100% NoPE, zero RoPE rotation)."""

    slot_id: int
    kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]]
    num_tokens: int
    label: str = ""
    quant_bits: int | None = 3
    armed_at_s: float = field(default_factory=time.perf_counter)


@dataclass
class WhiskerKVCache:
    """Active trunk KV + conv state + 4 speculative Whisker slots for O(1) NoPE pointer flips."""

    num_layers: int
    trunk_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = field(default_factory=list)
    conv_state: list[torch.Tensor | None] = field(default_factory=list)
    whisker_slots: dict[int, WhiskerSlot] = field(default_factory=dict)
    active_whisker_slot: int | None = None
    last_commit_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.trunk_kv:
            self.trunk_kv = [None] * self.num_layers
        if not self.conv_state:
            self.conv_state = [None] * self.num_layers

    @classmethod
    def empty(cls, num_layers: int) -> "WhiskerKVCache":
        return cls(
            num_layers=num_layers,
            trunk_kv=[None] * num_layers,
            conv_state=[None] * num_layers,
        )

    def trunk_seq_len(self) -> int:
        if self.trunk_kv and self.trunk_kv[0] is not None:
            return int(self.trunk_kv[0][0].shape[2])
        return 0

    def active_whisker_len(self) -> int:
        if self.active_whisker_slot is not None and self.active_whisker_slot in self.whisker_slots:
            return self.whisker_slots[self.active_whisker_slot].num_tokens
        return 0

    def slot_summary(self) -> dict[str, Any]:
        slots: dict[str, Any] = {}
        for sid in range(4):
            if sid in self.whisker_slots:
                s = self.whisker_slots[sid]
                slots[f"slot_{sid}"] = {
                    "armed": True,
                    "committed": (self.active_whisker_slot == sid),
                    "num_tokens": s.num_tokens,
                    "label": s.label,
                    "quant_bits": s.quant_bits,
                }
            else:
                slots[f"slot_{sid}"] = {
                    "armed": False,
                    "committed": False,
                    "num_tokens": 0,
                    "label": "",
                    "quant_bits": None,
                }
        return {
            "trunk_seq_len": self.trunk_seq_len(),
            "active_whisker_slot": self.active_whisker_slot,
            "last_commit_latency_ms": self.last_commit_latency_ms,
            "slots": slots,
        }


# ---------------------------------------------------------------------------
# Model Config & Components
# ---------------------------------------------------------------------------

@dataclass
class WhiskerZeroConfig:
    """Configuration for From-Scratch `KVHawkWhiskerZero` (~121.3M params by default)."""

    vocab_size: int = 2048
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_kv_heads: int = 4
    head_dim: int = 64
    d_ff: int = 3584
    max_seq_len: int = 2048
    kv_quant_bits: int | None = 3
    kv_quant_group_size: int = 32
    interrupt_probe_offset: int = 4  # L - 4
    num_whisker_slots: int = 4
    rms_norm_eps: float = 1e-6
    logit_softcap: float = 30.0
    tie_word_embeddings: bool = False
    init_std: float = 0.02
    allow_decoupled_head_dim: bool = False

    def __post_init__(self) -> None:
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if not self.allow_decoupled_head_dim and self.num_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"num_heads * head_dim ({self.num_heads * self.head_dim}) must equal d_model ({self.d_model})"
            )
        if self.num_layers <= self.interrupt_probe_offset:
            raise ValueError(
                f"num_layers ({self.num_layers}) must be > interrupt_probe_offset ({self.interrupt_probe_offset})"
            )

    @property
    def interrupt_probe_layer(self) -> int:
        return self.num_layers - self.interrupt_probe_offset


class WhiskerNoPEAttention(nn.Module):
    """100% Native Global NoPE GQA + Native 3-Bit STE KV + Post-SDPA `G1` Head-Router."""

    def __init__(self, cfg: WhiskerZeroConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = cfg.num_heads // cfg.num_kv_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps, elementwise_affine=True, frozen=False)
        self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps, elementwise_affine=True, frozen=False)

        # Post-SDPA G1 Sigmoid Head-Router conditioned on hidden_states + ExecMode
        # Asymmetric per-head mode priors break symmetry so REFLEX routes through
        # sparse fast heads (~35-45% active) while PROCEDURAL opens full capacity.
        self.g1_gate = nn.Linear(cfg.d_model, cfg.num_heads, bias=True)
        mode_priors = torch.stack([
            torch.linspace(0.6, -1.4, cfg.num_heads, dtype=torch.float32),   # ExecMode.REFLEX
            torch.linspace(1.2, -0.2, cfg.num_heads, dtype=torch.float32),   # ExecMode.CARTRIDGE
            torch.full((cfg.num_heads,), 1.4, dtype=torch.float32),          # ExecMode.PROCEDURAL
        ], dim=0)
        self.g1_mode_bias = nn.Parameter(mode_priors)
        nn.init.zeros_(self.g1_gate.weight)
        nn.init.zeros_(self.g1_gate.bias)

        # Glass-box telemetry buffers (updated on every forward pass)
        self.last_g1_mean_per_head: list[float] = [0.5] * cfg.num_heads
        self.last_g1_active_frac: float = 0.5
        self.last_k_snr_db: float = float("inf")
        self.last_v_snr_db: float = float("inf")

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return x
        b, kv_h, t, d = x.shape
        return (
            x.unsqueeze(2)
            .expand(b, kv_h, self.num_kv_groups, t, d)
            .reshape(b, self.num_heads, t, d)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        exec_mode: ExecMode = ExecMode.PROCEDURAL,
        quant_bits: int | None = 3,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        whisker_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        prefix_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Run Global NoPE attention with 3-bit STE KV and G1 Head-Router.

        Returns:
            (out, (k_new_q, v_new_q), g1_gates)
            where `k_new_q, v_new_q` are the newly computed (quantized) KV tensors for this call,
            and `g1_gates` has shape `(B, T, H_q)`.
        """
        b, t, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 100% Global NoPE: QK-RMSNorm, ZERO RoPE rotation
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Native 3-Bit STE KV Quantization
        k_q, k_snr = ste_quantize_kv(k, quant_bits=quant_bits, group_size=self.cfg.kv_quant_group_size)
        v_q, v_snr = ste_quantize_kv(v, quant_bits=quant_bits, group_size=self.cfg.kv_quant_group_size)
        self.last_k_snr_db = k_snr
        self.last_v_snr_db = v_snr

        # Assemble effective KV bank: [past_trunk_kv] + [committed_whisker_kv] + [current_step_kv]
        # Zero RoPE re-rotation needed when splicing whisker_kv because we are 100% NoPE!
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if past_kv is not None:
            k_parts.append(past_kv[0])
            v_parts.append(past_kv[1])
        if whisker_kv is not None:
            k_parts.append(whisker_kv[0])
            v_parts.append(whisker_kv[1])
        k_parts.append(k_q)
        v_parts.append(v_q)

        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)

        k_exp = self._expand_kv(k_all)
        v_exp = self._expand_kv(v_all)

        # Native PyTorch SDPA
        t_k = k_exp.shape[2]
        if prefix_mask is not None and t_k > t:
            prefix_len = t_k - t
            p_mask = prefix_mask[:, :prefix_len].bool()[:, None, None, :].expand(b, 1, t, prefix_len)
            if is_causal and t > 1:
                c_mask = torch.tril(
                    torch.ones((t, t), dtype=torch.bool, device=q.device)
                )[None, None, :, :].expand(b, 1, t, t)
            else:
                c_mask = torch.ones((b, 1, t, t), dtype=torch.bool, device=q.device)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=torch.cat([p_mask, c_mask], dim=-1))
        elif is_causal and t == t_k:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        elif is_causal and t > 1 and t_k > t:
            # Causal mask where queries attend to all prefix (t_k - t) + causal triangle of current t
            prefix_len = t_k - t
            mask = torch.ones((t, t_k), dtype=torch.bool, device=q.device)
            mask[:, prefix_len:] = torch.tril(
                torch.ones((t, t), dtype=torch.bool, device=q.device)
            )
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)

        # Post-SDPA G1 Sigmoid Head-Router
        mode_bias = self.g1_mode_bias[int(exec_mode)].to(hidden_states.dtype)
        g1 = torch.sigmoid(self.g1_gate(hidden_states) + mode_bias)  # (B, T, H_q)
        gated_out = attn_out * g1.transpose(1, 2).unsqueeze(-1)

        with torch.no_grad():
            g1_f = g1.float()
            self.last_g1_mean_per_head = [float(x) for x in g1_f.mean(dim=(0, 1)).cpu().tolist()]
            self.last_g1_active_frac = float((g1_f > 0.5).float().mean().item())

        merged = gated_out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        out = self.o_proj(merged)
        return out, (k_q, v_q), g1


class WhiskerSwiGLU(nn.Module):
    """Standard SwiGLU FFN block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class WhiskerTransformerBlock(nn.Module):
    """Pre-Norm Global NoPE Transformer block with causal short-conv, 3-bit STE KV, and G1 Head-Router.

    The depthwise causal short-conv (`kernel_size=4`) binds local token pairs
    (e.g., `s0=weather`, `dir2:prod-><leaf_42>`) into each token's Key/Value
    before 100% Global NoPE attention — requiring ZERO RoPE rotation on Whisker
    pointer flips or `.kvimage` splices.
    """

    def __init__(self, cfg: WhiskerZeroConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_kernel_size = 6
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.short_conv = nn.Conv1d(
            cfg.d_model,
            cfg.d_model,
            kernel_size=self.conv_kernel_size,
            groups=cfg.d_model,
            bias=False,
        )
        self.attn = WhiskerNoPEAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = WhiskerSwiGLU(cfg.d_model, cfg.d_ff)

    def _apply_causal_short_conv(
        self,
        x_norm: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply stateful causal depthwise 1D short-conv (exact prefill/decode parity)."""
        # x_norm: (B, T, D) -> (B, D, T)
        xt = x_norm.transpose(1, 2)
        pad_len = self.conv_kernel_size - 1
        if conv_state is None:
            xp = F.pad(xt, (pad_len, 0))
        else:
            xp = torch.cat([conv_state.to(xt.dtype), xt], dim=-1)
        new_state = xp[:, :, -pad_len:].detach()
        conv_out = self.short_conv(xp).transpose(1, 2)
        return x_norm + conv_out, new_state

    def forward(
        self,
        x: torch.Tensor,
        *,
        exec_mode: ExecMode = ExecMode.PROCEDURAL,
        quant_bits: int | None = 3,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        whisker_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        conv_state: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        x_norm = self.attn_norm(x)
        x_local, new_conv_state = self._apply_causal_short_conv(x_norm, conv_state=conv_state)
        attn_out, new_kv, g1 = self.attn(
            x_local,
            exec_mode=exec_mode,
            quant_bits=quant_bits,
            past_kv=past_kv,
            whisker_kv=whisker_kv,
            prefix_mask=prefix_mask,
            is_causal=is_causal,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv, g1, new_conv_state


class LMinus4InterruptProbe(nn.Module):
    """Lightweight sidecar probe at layer L-4 predicting interrupt, uncertainty, and whisker slot."""

    def __init__(self, d_model: int, num_whisker_slots: int = 4, probe_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, probe_dim, bias=False)
        self.interrupt_head = nn.Linear(probe_dim, 1, bias=True)
        self.uncertainty_head = nn.Linear(probe_dim, 1, bias=True)
        self.whisker_slot_head = nn.Linear(probe_dim, num_whisker_slots, bias=True)

    def forward(self, hidden_l_minus_4: torch.Tensor) -> dict[str, torch.Tensor]:
        h = F.silu(self.proj(hidden_l_minus_4))
        interrupt_logit = self.interrupt_head(h).squeeze(-1)
        uncertainty_logit = self.uncertainty_head(h).squeeze(-1)
        whisker_slot_logits = self.whisker_slot_head(h)
        return {
            "interrupt_logit": interrupt_logit,
            "interrupt_prob": torch.sigmoid(interrupt_logit.float()),
            "uncertainty_logit": uncertainty_logit,
            "uncertainty": torch.sigmoid(uncertainty_logit.float()),
            "whisker_slot_logits": whisker_slot_logits,
        }


# ---------------------------------------------------------------------------
# Main From-Scratch Model: KVHawkWhiskerZero
# ---------------------------------------------------------------------------

class KVHawkWhiskerZero(nn.Module):
    """From-scratch (~121.3M param) Reactive Whisker Transformer.

    100% clean-room random initialization with:
      - Native Global NoPE (zero RoPE rotation on Whisker pointer flips)
      - Native 3-Bit STE Quantized KV Cache from step 0
      - Native Post-SDPA `G1` Sigmoid Head-Router (`ExecMode`)
      - Native `L-4` Interrupt / Uncertainty Probe
      - Speculative Whisker KV Pre-Loading (`arm_whisker`, `commit_whisker`, `drop_whisker`)
      - 100% Glass-Box Introspection API (`inspect_state()`)
    """

    def __init__(self, config: WhiskerZeroConfig | None = None) -> None:
        super().__init__()
        self.config = config or WhiskerZeroConfig()
        cfg = self.config

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [WhiskerTransformerBlock(cfg, layer_idx=i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.interrupt_probe = LMinus4InterruptProbe(
            cfg.d_model, num_whisker_slots=cfg.num_whisker_slots
        )

        # Glass-box state tracking
        self._last_exec_mode: ExecMode = ExecMode.PROCEDURAL
        self._last_quant_bits: int | None = cfg.kv_quant_bits
        self._last_probe_summary: dict[str, Any] = {
            "interrupt_prob_mean": 0.0,
            "interrupt_prob_last": 0.0,
            "uncertainty_mean": 0.0,
            "uncertainty_last": 0.0,
            "top_whisker_slot_last": 0,
        }
        self._last_cache_summary: dict[str, Any] | None = None

        self.apply(self._init_weights)
        # Re-apply explicit G1 init (zeros on gate weight/bias, mode-aware bias)
        for layer in self.layers:
            nn.init.zeros_(layer.attn.g1_gate.weight)
            nn.init.zeros_(layer.attn.g1_gate.bias)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        exec_mode: ExecMode = ExecMode.PROCEDURAL,
        quant_bits: int | None = None,
        kv_cache: WhiskerKVCache | None = None,
        whisker_kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        prefix_mask: torch.Tensor | None = None,
        update_cache: bool = True,
        return_aux: bool = False,
        return_kv: bool = False,
    ) -> dict[str, Any]:
        """Forward pass through KVHawkWhiskerZero.

        Args:
            input_ids: `(B, T)` integer token IDs.
            exec_mode: `ExecMode.REFLEX`, `CARTRIDGE`, or `PROCEDURAL`.
            quant_bits: Override KV quantization bits (`None` uses `config.kv_quant_bits`;
                pass `16` to disable 3-bit quantization for BF16 parity evaluation).
            kv_cache: Optional `WhiskerKVCache` for stateful incremental decoding & Whisker flips.
            whisker_kv_per_layer: Optional batched `(B, H_kv, S, D)` Pre-RoPE K/V list mounted
                directly per layer with Identity-Spoke $W = I$ (zero matmul).
            prefix_mask: Optional boolean mask `(B, S)` (`True` = valid, `False` = pad) when
                mounting padded batched `.kvlight` prefixes.
            update_cache: Whether to append newly computed KV to `kv_cache.trunk_kv`.
            return_aux: If True, also returns full `g1_gates` tensor stack and `probe_outputs`.
            return_kv: If True, also returns per-layer Pre-RoPE KV tensors (`new_kv`).
        """
        eff_quant_bits = self.config.kv_quant_bits if quant_bits is None else (
            None if quant_bits >= 16 else quant_bits
        )
        self._last_exec_mode = exec_mode
        self._last_quant_bits = eff_quant_bits

        h = self.embed_tokens(input_ids)
        probe_layer = self.config.interrupt_probe_layer
        probe_out: dict[str, torch.Tensor] | None = None
        g1_list: list[torch.Tensor] = []
        kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []

        active_whisker: WhiskerSlot | None = None
        if (
            kv_cache is not None
            and kv_cache.active_whisker_slot is not None
            and kv_cache.active_whisker_slot in kv_cache.whisker_slots
        ):
            active_whisker = kv_cache.whisker_slots[kv_cache.active_whisker_slot]

        for i, layer in enumerate(self.layers):
            past_kv = kv_cache.trunk_kv[i] if kv_cache is not None else None
            conv_state = kv_cache.conv_state[i] if kv_cache is not None else None
            if whisker_kv_per_layer is not None:
                whisker_kv = whisker_kv_per_layer[i]
            elif active_whisker is not None:
                whisker_kv = active_whisker.kv_per_layer[i]
            else:
                whisker_kv = None

            h, new_kv, g1, new_conv_state = layer(
                h,
                exec_mode=exec_mode,
                quant_bits=eff_quant_bits,
                past_kv=past_kv,
                whisker_kv=whisker_kv,
                conv_state=conv_state,
                prefix_mask=prefix_mask,
                is_causal=True,
            )
            g1_list.append(g1)
            if return_kv:
                kv_list.append(new_kv)

            if kv_cache is not None and update_cache:
                kv_cache.conv_state[i] = new_conv_state
                if past_kv is None:
                    kv_cache.trunk_kv[i] = new_kv
                else:
                    kv_cache.trunk_kv[i] = (
                        torch.cat([past_kv[0], new_kv[0]], dim=2),
                        torch.cat([past_kv[1], new_kv[1]], dim=2),
                    )

            if i == probe_layer:
                probe_out = self.interrupt_probe(h)

        h_final = self.final_norm(h)
        logits = self.lm_head(h_final)
        if self.config.logit_softcap > 0.0:
            sc = self.config.logit_softcap
            logits = sc * torch.tanh(logits / sc)

        if probe_out is not None:
            with torch.no_grad():
                ip = probe_out["interrupt_prob"]
                unc = probe_out["uncertainty"]
                w_logits = probe_out["whisker_slot_logits"]
                self._last_probe_summary = {
                    "interrupt_prob_mean": float(ip.mean().item()),
                    "interrupt_prob_last": float(ip[:, -1].mean().item()),
                    "uncertainty_mean": float(unc.mean().item()),
                    "uncertainty_last": float(unc[:, -1].mean().item()),
                    "top_whisker_slot_last": int(w_logits[:, -1].mean(dim=0).argmax().item()),
                }

        if kv_cache is not None:
            self._last_cache_summary = kv_cache.slot_summary()

        result: dict[str, Any] = {
            "logits": logits,
            "hidden_states": h_final,
            "probe_outputs": probe_out,
        }
        if return_aux:
            result["g1_gates"] = torch.stack(g1_list, dim=0)  # (L, B, T, H_q)
        if return_kv:
            result["prerope_kv"] = kv_list
        return result

    # -----------------------------------------------------------------------
    # Speculative Whisker Pre-Loading & O(1) Pointer-Flip API
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def arm_whisker(
        self,
        kv_cache: WhiskerKVCache,
        slot_id: int,
        whisker_input_ids: torch.Tensor,
        *,
        label: str = "",
        exec_mode: ExecMode = ExecMode.CARTRIDGE,
        quant_bits: int | None = None,
    ) -> WhiskerSlot:
        """Pre-load a speculative Whisker KV cache into `slot_id` (0..3) off the critical path.

        Because KVHawkWhiskerZero is 100% Native Global NoPE, this pre-loaded KV
        can be committed at any future trunk position via O(1) pointer flip with
        ZERO RoPE rotation!
        """
        if not (0 <= slot_id < self.config.num_whisker_slots):
            raise ValueError(f"slot_id must be in [0, {self.config.num_whisker_slots}), got {slot_id}")

        eff_quant_bits = self.config.kv_quant_bits if quant_bits is None else (
            None if quant_bits >= 16 else quant_bits
        )
        h = self.embed_tokens(whisker_input_ids)
        kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            h, new_kv, _, _ = layer(
                h,
                exec_mode=exec_mode,
                quant_bits=eff_quant_bits,
                past_kv=None,
                whisker_kv=None,
                conv_state=None,
                is_causal=True,
            )
            kv_per_layer.append(new_kv)

        slot = WhiskerSlot(
            slot_id=slot_id,
            kv_per_layer=kv_per_layer,
            num_tokens=int(whisker_input_ids.shape[1]),
            label=label,
            quant_bits=eff_quant_bits,
        )
        kv_cache.whisker_slots[slot_id] = slot
        self._last_cache_summary = kv_cache.slot_summary()
        return slot

    @staticmethod
    def map_layer_to_kvlight_band(layer_idx: int, num_layers: int, num_bands: int) -> int:
        """Deterministic zero-parameter depth-proportional mapping from layer to `.kvlight` band."""
        return min(num_bands - 1, (layer_idx * num_bands) // max(1, num_layers))

    @torch.no_grad()
    def mount_kvlight_slot(
        self,
        kv_cache: WhiskerKVCache,
        slot_id: int,
        kvlight_k: torch.Tensor,
        kvlight_v: torch.Tensor,
        *,
        label: str = "kvlight_v1",
        quant_bits: int | None = 3,
    ) -> WhiskerSlot:
        """Mount unpacked `.kvlight v1.0` Pre-RoPE K/V `(B_g, S, H_kv, D)` directly with W = I (zero matmul)."""
        if not (0 <= slot_id < self.config.num_whisker_slots):
            raise ValueError(f"slot_id must be in [0, {self.config.num_whisker_slots}), got {slot_id}")
        if kvlight_k.ndim != 4 or kvlight_v.shape != kvlight_k.shape:
            raise ValueError(f"Expected matching 4D (B_g, S, H_kv, D) tensors, got {kvlight_k.shape} vs {kvlight_v.shape}")
        n_bands, s_len, h_kv, d_head = kvlight_k.shape
        if h_kv != self.config.num_kv_heads or d_head != self.config.head_dim:
            raise ValueError(
                f"Identity-Spoke W=I requires H_kv={self.config.num_kv_heads}, D={self.config.head_dim}; "
                f"got H_kv={h_kv}, D={d_head}"
            )
        ref_dtype = self.embed_tokens.weight.dtype
        ref_dev = self.embed_tokens.weight.device
        k_t = kvlight_k.to(device=ref_dev, dtype=ref_dtype)
        v_t = kvlight_v.to(device=ref_dev, dtype=ref_dtype)
        kv_per_layer: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(self.config.num_layers):
            b_idx = self.map_layer_to_kvlight_band(i, self.config.num_layers, n_bands)
            kv_per_layer.append((
                k_t[b_idx].permute(1, 0, 2).unsqueeze(0).contiguous(),
                v_t[b_idx].permute(1, 0, 2).unsqueeze(0).contiguous(),
            ))
        slot = WhiskerSlot(
            slot_id=slot_id,
            kv_per_layer=kv_per_layer,
            num_tokens=int(s_len),
            label=label,
            quant_bits=quant_bits,
        )
        kv_cache.whisker_slots[slot_id] = slot
        self._last_cache_summary = kv_cache.slot_summary()
        return slot

    def commit_whisker(self, kv_cache: WhiskerKVCache, slot_id: int) -> float:
        """O(1) Whisker pointer flip — zero re-prefill, zero RoPE rotation.

        Returns exact wall-clock pointer-flip latency in milliseconds.
        """
        if slot_id not in kv_cache.whisker_slots:
            raise KeyError(f"Whisker slot {slot_id} is not armed")
        t0 = time.perf_counter()
        kv_cache.active_whisker_slot = slot_id
        latency_ms = (time.perf_counter() - t0) * 1000.0
        kv_cache.last_commit_latency_ms = latency_ms
        self._last_cache_summary = kv_cache.slot_summary()
        return latency_ms

    def drop_whisker(self, kv_cache: WhiskerKVCache, slot_id: int | None = None) -> None:
        """Drop a specific speculative Whisker slot or all slots."""
        if slot_id is None:
            kv_cache.whisker_slots.clear()
            kv_cache.active_whisker_slot = None
        else:
            kv_cache.whisker_slots.pop(slot_id, None)
            if kv_cache.active_whisker_slot == slot_id:
                kv_cache.active_whisker_slot = None
        self._last_cache_summary = kv_cache.slot_summary()

    # -----------------------------------------------------------------------
    # 100% Glass-Box Introspection API
    # -----------------------------------------------------------------------

    def inspect_state(self, kv_cache: WhiskerKVCache | None = None) -> dict[str, Any]:
        """Return complete glass-box telemetry of the reactive transformer state.

        Includes:
          - Per-layer `G1` head gate maps & active head fractions
          - Active 3-bit KV quantization SNR (dB) per layer & global mean
          - Speculative Whisker slot status (`slot_0..3`)
          - Latest `L-4` interrupt / uncertainty probe scores
        """
        per_layer_g1: list[dict[str, Any]] = []
        per_layer_snr: list[dict[str, float]] = []
        active_fracs: list[float] = []
        finite_snrs: list[float] = []

        for layer in self.layers:
            attn = layer.attn
            per_layer_g1.append({
                "layer_idx": layer.layer_idx,
                "mean_per_head": list(attn.last_g1_mean_per_head),
                "active_head_fraction": attn.last_g1_active_frac,
            })
            active_fracs.append(attn.last_g1_active_frac)
            per_layer_snr.append({
                "layer_idx": layer.layer_idx,
                "k_snr_db": attn.last_k_snr_db,
                "v_snr_db": attn.last_v_snr_db,
            })
            if math.isfinite(attn.last_k_snr_db):
                finite_snrs.append(attn.last_k_snr_db)
            if math.isfinite(attn.last_v_snr_db):
                finite_snrs.append(attn.last_v_snr_db)

        cache_summary = (
            kv_cache.slot_summary()
            if kv_cache is not None
            else (self._last_cache_summary or WhiskerKVCache.empty(self.config.num_layers).slot_summary())
        )

        return {
            "model": "KVHawkWhiskerZero",
            "param_count": self.parameter_count(),
            "exec_mode": self._last_exec_mode.name,
            "quant_bits": self._last_quant_bits if self._last_quant_bits is not None else 16,
            "active_head_fraction_mean": (
                sum(active_fracs) / len(active_fracs) if active_fracs else 0.0
            ),
            "kv_quant_snr_db_mean": (
                sum(finite_snrs) / len(finite_snrs) if finite_snrs else float("inf")
            ),
            "per_layer_g1": per_layer_g1,
            "per_layer_kv_snr_db": per_layer_snr,
            "whisker_slots": cache_summary,
            "interrupt_probe": dict(self._last_probe_summary),
        }
