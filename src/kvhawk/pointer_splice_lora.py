"""KVHawk v0.8.4 — Stage 2: Attention-Addressable `<COPY>` Pointer Head via Tiny Query LoRA.

Implements:
  - `mine_git_copy_spans(repo_path)`: mines real git commit history `(blob_pre, blob_post)`
    pairs via exact longest-common-substring alignment to extract verbatim copy spans
    `(z_t=1, i*, j*)` (`len >= 6`) with guaranteed 100% lossless target reconstruction.
  - `SuffixAutomatonGrounder`: O(N) causal Suffix Automaton over source tokens producing
    6-dim source-grounding features `phi(m_t)` with zero future leakage.
  - `PointerSpliceLoRAConfig`: configures rank-8 Query-only LoRA (`alpha=16`) targeting
    ONLY `q_proj` and `o_proj` on global attention layers (`[4, 9, 14]` on Gemma-4 E2B,
    `[14, 18, 22, 26]` on Qwen2.5-Coder-7B), keeping `k_proj` and `v_proj` 100% FROZEN
    so existing `.kvimage` SHA-256 digests never change.
  - Lazy-Torch `QueryOnlyLoRALinear`, `CopyPointerHead`, `attach_pointer_splice_lora`,
    and `compute_pointer_splice_loss`:
      * Trigger gate `p_t^copy = sigmoid(w_trig^T [h_t; phi(m_t)])`
      * Conditioned start/end pointer projections `(W_start, W_end)` scoring frozen
        Pre-RoPE `K_cached`
      * Joint loss `L_CE^novel + L_BCE^trig + L_ptr + L_margin (mu=1.5)`.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Importing this module NEVER imports `torch`, `triton`, or `transformers`. All PyTorch
  modules are constructed lazily inside factory functions.
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

POINTER_SPLICE_LORA_SCHEMA: str = "kvhawk.pointer_splice_lora/v1"

GEMMA4_E2B_GLOBAL_LAYERS: tuple[int, ...] = (4, 9, 14)
QWEN25_CODER_7B_GLOBAL_LAYERS: tuple[int, ...] = (14, 18, 22, 26)

DEFAULT_LORA_RANK: int = 8
DEFAULT_LORA_ALPHA: float = 16.0
DEFAULT_MARGIN_MU: float = 1.5
DEFAULT_MIN_COPY_SPAN: int = 6
GROUNDING_FEATURE_DIM: int = 6

_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\s+|[^\w\s]")


@dataclass(frozen=True)
class PointerSpliceLoRAConfig:
    """Configuration for Stage 2 Query-only LoRA + `<COPY>` Pointer Head."""

    model_family: str = "gemma4_e2b"
    global_layers: tuple[int, ...] = GEMMA4_E2B_GLOBAL_LAYERS
    lora_rank: int = DEFAULT_LORA_RANK
    lora_alpha: float = DEFAULT_LORA_ALPHA
    target_modules: tuple[str, ...] = ("q_proj", "o_proj")
    grounding_dim: int = GROUNDING_FEATURE_DIM
    pointer_proj_dim: int = 256
    margin_mu: float = DEFAULT_MARGIN_MU
    min_copy_span: int = DEFAULT_MIN_COPY_SPAN

    def __post_init__(self) -> None:
        forbidden = {"k_proj", "v_proj", "k_norm", "v_norm"}
        bad = set(self.target_modules) & forbidden
        if bad:
            raise ValueError(
                f"Invariant violation: Stage 2 LoRA MUST keep k_proj/v_proj 100% frozen; got {sorted(bad)}"
            )
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        if self.margin_mu < 0.0:
            raise ValueError(f"margin_mu must be >= 0, got {self.margin_mu}")

    @classmethod
    def for_gemma4_e2b(cls) -> PointerSpliceLoRAConfig:
        return cls(
            model_family="gemma4_e2b",
            global_layers=GEMMA4_E2B_GLOBAL_LAYERS,
            lora_rank=DEFAULT_LORA_RANK,
            lora_alpha=DEFAULT_LORA_ALPHA,
            target_modules=("q_proj", "o_proj"),
            pointer_proj_dim=256,
            margin_mu=DEFAULT_MARGIN_MU,
        )

    @classmethod
    def for_qwen25_coder_7b(cls) -> PointerSpliceLoRAConfig:
        return cls(
            model_family="qwen25_coder_7b",
            global_layers=QWEN25_CODER_7B_GLOBAL_LAYERS,
            lora_rank=DEFAULT_LORA_RANK,
            lora_alpha=DEFAULT_LORA_ALPHA,
            target_modules=("q_proj", "o_proj"),
            pointer_proj_dim=256,
            margin_mu=DEFAULT_MARGIN_MU,
        )

    def estimate_trainable_params(
        self,
        *,
        hidden_size: int = 1536,
        q_out_dim: int = 4096,
        k_dim: int = 512,
    ) -> dict[str, Any]:
        """Analytically compute trainable parameter count & BF16 MiB footprint."""
        r = int(self.lora_rank)
        n_layers = len(self.global_layers)
        # q_proj: (hidden -> q_out): r * (hidden + q_out)
        # o_proj: (q_out -> hidden): r * (q_out + hidden)
        lora_per_layer = 2 * r * (hidden_size + q_out_dim)
        lora_total = n_layers * lora_per_layer
        # CopyPointerHead:
        #   trigger: (hidden + grounding_dim) -> 1 (+ bias)
        #   W_start: (hidden + grounding_dim) -> k_dim
        #   W_end:   (hidden + k_dim + grounding_dim) -> k_dim
        in_trig = hidden_size + self.grounding_dim
        trig_params = in_trig + 1
        start_params = in_trig * k_dim + k_dim
        end_params = (hidden_size + k_dim + self.grounding_dim) * k_dim + k_dim
        head_total = trig_params + start_params + end_params
        total = lora_total + head_total
        return {
            "lora_params": lora_total,
            "pointer_head_params": head_total,
            "total_trainable_params": total,
            "bf16_mib": round((total * 2) / (1024.0 * 1024.0), 3),
            "kv_proj_trainable_params": 0,
        }


@dataclass(frozen=True)
class CopySpanEvent:
    """Single step in a lossless verbatim-copy + novel-token decomposition."""

    z_t: int  # 1 = verbatim copy span [src_start..src_end], 0 = novel token
    tgt_pos: int  # 0-indexed start position in target token sequence
    src_start: int = -1  # inclusive start index i* in src_tokens (when z_t == 1)
    src_end: int = -1  # inclusive end index j* in src_tokens (when z_t == 1)
    length: int = 1  # number of target tokens emitted by this event
    token: Any = None  # novel token value (when z_t == 0)


@dataclass(frozen=True)
class GitCopyExample:
    """A mined `(blob_pre, blob_post)` commit example with verified 100% lossless spans."""

    commit_sha: str
    file_path: str
    src_tokens: tuple[Any, ...]
    tgt_tokens: tuple[Any, ...]
    events: tuple[CopySpanEvent, ...]
    copy_spans: tuple[CopySpanEvent, ...]
    n_copy_tokens: int
    n_novel_tokens: int
    lossless_verified: bool

    @property
    def copy_token_fraction(self) -> float:
        total = len(self.tgt_tokens)
        return float(self.n_copy_tokens) / float(total) if total > 0 else 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "commit_sha": self.commit_sha,
            "file_path": self.file_path,
            "src_len": len(self.src_tokens),
            "tgt_len": len(self.tgt_tokens),
            "n_copy_spans": len(self.copy_spans),
            "n_copy_tokens": self.n_copy_tokens,
            "n_novel_tokens": self.n_novel_tokens,
            "copy_token_fraction": round(self.copy_token_fraction, 4),
            "lossless_verified": self.lossless_verified,
        }


def default_code_tokenize(text: str) -> list[str]:
    """Deterministic zero-dependency code tokenizer for CPU tests and fallback mining."""
    return _CODE_TOKEN_RE.findall(text)


def align_copy_spans(
    src_tokens: Sequence[Any],
    tgt_tokens: Sequence[Any],
    *,
    min_span_len: int = DEFAULT_MIN_COPY_SPAN,
    max_occ_per_ngram: int = 32,
) -> tuple[list[CopySpanEvent], bool]:
    """Align `(src_tokens, tgt_tokens)` into maximal verbatim copy spans (`len >= min_span_len`) + novel tokens.

    Guarantees 100% lossless target reconstruction:
      `reconstruct_target_from_events(src_tokens, events) == list(tgt_tokens)`.
    """
    m = max(1, int(min_span_len))
    src = list(src_tokens)
    tgt = list(tgt_tokens)
    n_src = len(src)
    n_tgt = len(tgt)

    # Index all m-grams in src_tokens
    ngram_index: dict[tuple[Any, ...], list[int]] = {}
    if n_src >= m:
        for i in range(n_src - m + 1):
            key = tuple(src[i : i + m])
            bucket = ngram_index.get(key)
            if bucket is None:
                ngram_index[key] = [i]
            elif len(bucket) < max_occ_per_ngram:
                bucket.append(i)

    events: list[CopySpanEvent] = []
    t = 0
    while t < n_tgt:
        best_i = -1
        best_len = 0
        if t + m <= n_tgt:
            key = tuple(tgt[t : t + m])
            cands = ngram_index.get(key)
            if cands:
                for i in cands:
                    # Extend exact match greedily
                    l_cur = m
                    max_l = min(n_src - i, n_tgt - t)
                    while l_cur < max_l and src[i + l_cur] == tgt[t + l_cur]:
                        l_cur += 1
                    if l_cur > best_len:
                        best_len = l_cur
                        best_i = i
        if best_len >= m:
            events.append(
                CopySpanEvent(
                    z_t=1,
                    tgt_pos=t,
                    src_start=best_i,
                    src_end=best_i + best_len - 1,
                    length=best_len,
                    token=None,
                )
            )
            t += best_len
        else:
            events.append(
                CopySpanEvent(
                    z_t=0,
                    tgt_pos=t,
                    src_start=-1,
                    src_end=-1,
                    length=1,
                    token=tgt[t],
                )
            )
            t += 1

    reconstructed = reconstruct_target_from_events(src, events)
    lossless = reconstructed == tgt
    return events, lossless


def reconstruct_target_from_events(
    src_tokens: Sequence[Any], events: Sequence[CopySpanEvent]
) -> list[Any]:
    """Deterministically reconstruct `tgt_tokens` from `(src_tokens, events)`."""
    out: list[Any] = []
    for ev in events:
        if ev.z_t == 1:
            out.extend(src_tokens[ev.src_start : ev.src_end + 1])
        else:
            out.append(ev.token)
    return out


def mine_git_copy_spans(
    repo_path: str | Path,
    *,
    max_commits: int = 200,
    max_files_per_commit: int = 8,
    min_span_len: int = DEFAULT_MIN_COPY_SPAN,
    max_file_bytes: int = 120_000,
    extensions: tuple[str, ...] = (".py", ".ts", ".tsx", ".js"),
    tokenizer: Callable[[str], Sequence[Any]] | None = None,
    target_spans: int | None = None,
) -> tuple[list[GitCopyExample], dict[str, Any]]:
    """Mine real git commit history `(blob_pre, blob_post)` pairs for verbatim `<COPY>` spans.

    Uses `git log --no-merges` and `git diff-tree` on `repo_path`. Every extracted example
    is verified for 100% lossless target reconstruction.
    """
    repo = Path(repo_path)
    tok_fn = tokenizer or default_code_tokenize

    log_proc = subprocess.run(
        ["git", "-C", str(repo), "log", "--no-merges", f"-n{int(max_commits)}", "--format=%H"],
        capture_output=True,
        text=True,
        check=True,
    )
    commits = [ln.strip() for ln in log_proc.stdout.splitlines() if ln.strip()]

    examples: list[GitCopyExample] = []
    total_spans = 0
    total_copy_tokens = 0
    total_tgt_tokens = 0
    all_lossless = True

    for sha in commits:
        if target_spans is not None and total_spans >= target_spans:
            break
        diff_proc = subprocess.run(
            ["git", "-C", str(repo), "diff-tree", "--no-commit-id", "--name-status", "-r", sha],
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_proc.returncode != 0:
            continue

        mod_files: list[str] = []
        for line in diff_proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0] == "M":
                fp = parts[1].strip()
                if any(fp.endswith(ext) for ext in extensions):
                    mod_files.append(fp)

        for fp in mod_files[:max_files_per_commit]:
            if target_spans is not None and total_spans >= target_spans:
                break
            pre_proc = subprocess.run(
                ["git", "-C", str(repo), "show", f"{sha}^:{fp}"],
                capture_output=True,
                check=False,
            )
            post_proc = subprocess.run(
                ["git", "-C", str(repo), "show", f"{sha}:{fp}"],
                capture_output=True,
                check=False,
            )
            if pre_proc.returncode != 0 or post_proc.returncode != 0:
                continue
            if (
                len(pre_proc.stdout) == 0
                or len(post_proc.stdout) == 0
                or len(pre_proc.stdout) > max_file_bytes
                or len(post_proc.stdout) > max_file_bytes
            ):
                continue
            try:
                pre_txt = pre_proc.stdout.decode("utf-8")
                post_txt = post_proc.stdout.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if pre_txt == post_txt:
                continue

            src_toks = list(tok_fn(pre_txt))
            tgt_toks = list(tok_fn(post_txt))
            if len(src_toks) < min_span_len or len(tgt_toks) < min_span_len:
                continue

            events, lossless = align_copy_spans(src_toks, tgt_toks, min_span_len=min_span_len)
            copy_spans = tuple(ev for ev in events if ev.z_t == 1)
            if not copy_spans:
                continue
            n_copy = sum(ev.length for ev in copy_spans)
            n_novel = len(tgt_toks) - n_copy
            all_lossless = all_lossless and lossless
            examples.append(
                GitCopyExample(
                    commit_sha=sha,
                    file_path=fp,
                    src_tokens=tuple(src_toks),
                    tgt_tokens=tuple(tgt_toks),
                    events=tuple(events),
                    copy_spans=copy_spans,
                    n_copy_tokens=n_copy,
                    n_novel_tokens=n_novel,
                    lossless_verified=lossless,
                )
            )
            total_spans += len(copy_spans)
            total_copy_tokens += n_copy
            total_tgt_tokens += len(tgt_toks)

    stats = {
        "schema": POINTER_SPLICE_LORA_SCHEMA,
        "repo_path": str(repo),
        "commits_scanned": len(commits),
        "n_examples": len(examples),
        "total_verbatim_spans": total_spans,
        "min_span_len": int(min_span_len),
        "total_copy_tokens": total_copy_tokens,
        "total_tgt_tokens": total_tgt_tokens,
        "copy_token_fraction": (
            round(float(total_copy_tokens) / float(total_tgt_tokens), 4)
            if total_tgt_tokens > 0
            else 0.0
        ),
        "lossless_reconstruction_pct": 100.0 if (examples and all_lossless) else 0.0,
    }
    return examples, stats


class _SAMState:
    __slots__ = ("length", "link", "first_pos", "next")

    def __init__(self, length: int = 0, link: int = -1, first_pos: int = -1) -> None:
        self.length = length
        self.link = link
        self.first_pos = first_pos
        self.next: dict[Any, int] = {}


class SuffixAutomatonGrounder:
    """O(N) Suffix Automaton over source tokens producing causal grounding features `phi(m_t)`."""

    def __init__(self, src_tokens: Sequence[Any]) -> None:
        self.src_len = len(src_tokens)
        self._states: list[_SAMState] = [_SAMState(length=0, link=-1, first_pos=-1)]
        self._last = 0
        for idx, tok in enumerate(src_tokens):
            self._extend(tok, idx)

    def _extend(self, tok: Any, pos: int) -> None:
        cur = len(self._states)
        self._states.append(_SAMState(length=self._states[self._last].length + 1, link=0, first_pos=pos))
        p = self._last
        while p != -1 and tok not in self._states[p].next:
            self._states[p].next[tok] = cur
            p = self._states[p].link
        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].next[tok]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                cl_state = _SAMState(
                    length=self._states[p].length + 1,
                    link=self._states[q].link,
                    first_pos=self._states[q].first_pos,
                )
                cl_state.next = dict(self._states[q].next)
                self._states.append(cl_state)
                while p != -1 and self._states[p].next.get(tok) == q:
                    self._states[p].next[tok] = clone
                    p = self._states[p].link
                self._states[q].link = clone
                self._states[cur].link = clone
        self._last = cur

    def compute_sequence_features(self, tgt_tokens: Sequence[Any]) -> np.ndarray:
        """Compute causal `[len(tgt_tokens), 6]` float32 feature array `phi(m_t)`.

        At step `t`, `phi(m_t)` depends ONLY on `tgt_tokens[:t]` (zero future leakage).
        """
        n_tgt = len(tgt_tokens)
        feats = np.zeros((n_tgt, GROUNDING_FEATURE_DIM), dtype=np.float32)
        state = 0
        match_len = 0
        denom = float(max(1, self.src_len))

        for t in range(n_tgt):
            # Record causal feature BEFORE consuming tgt_tokens[t]
            end_pos = self._states[state].first_pos
            rel_pos = float(end_pos + 1) / denom if end_pos >= 0 else 0.0
            feats[t, 0] = math.log1p(float(match_len)) / 4.0
            feats[t, 1] = min(float(match_len), 32.0) / 32.0
            feats[t, 2] = 1.0 if match_len >= 1 else 0.0
            feats[t, 3] = 1.0 if match_len >= 3 else 0.0
            feats[t, 4] = 1.0 if match_len >= 6 else 0.0
            feats[t, 5] = rel_pos

            # Advance SAM state using tgt_tokens[t] for future step t+1
            tok = tgt_tokens[t]
            while state != 0 and tok not in self._states[state].next:
                state = self._states[state].link
                match_len = self._states[state].length
            if tok in self._states[state].next:
                state = self._states[state].next[tok]
                match_len += 1
            else:
                state = 0
                match_len = 0

        return feats


def compute_kv_payload_sha256_bytes(arrays: Sequence[np.ndarray]) -> str:
    """Deterministic SHA-256 over Pre-RoPE KV arrays to verify `.kvimage` immutability."""
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Lazy-Torch Stage 2 Modules (imported ONLY when called on GPU/CPU with PyTorch)
# ---------------------------------------------------------------------------


def build_query_only_lora_linear(base_linear: Any, rank: int = 8, alpha: float = 16.0) -> Any:
    """Wrap a frozen `nn.Linear` (`q_proj` or `o_proj`) with rank-r LoRA (base weights 100% frozen)."""
    import torch
    import torch.nn as nn

    class QueryOnlyLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, a: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.rank = int(r)
            self.alpha = float(a)
            self.scaling = float(a) / float(r)
            self.lora_enabled = True
            in_f = int(base.in_features)
            out_f = int(base.out_features)
            dev = base.weight.device
            dt = base.weight.dtype
            self.lora_a = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=dt))
            self.lora_b = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=dt))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

        def forward(self, x: Any) -> Any:
            base_out = self.base(x)
            if not self.lora_enabled:
                return base_out
            lora_out = torch.nn.functional.linear(
                torch.nn.functional.linear(x, self.lora_a), self.lora_b
            )
            return base_out + lora_out * self.scaling

    return QueryOnlyLoRALinear(base_linear, rank, alpha)


def set_pointer_splice_lora_enabled(model: Any, enabled: bool) -> int:
    """Toggle `lora_enabled` on all attached `QueryOnlyLoRALinear` modules.

    Setting `enabled=False` runs the 100% frozen base model for `.kvimage` minting,
    guaranteeing bit-identical `.kvimage` SHA-256 digests (`0` re-mints).
    """
    count = 0
    for mod in model.modules():
        if hasattr(mod, "lora_enabled") and hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            mod.lora_enabled = bool(enabled)
            count += 1
    return count


def build_copy_pointer_head(
    hidden_size: int,
    k_dim: int,
    *,
    grounding_dim: int = GROUNDING_FEATURE_DIM,
    device: Any = None,
    dtype: Any = None,
) -> Any:
    """Build Stage 2 `<COPY>` Pointer Head (`p_t^copy` trigger gate + conditioned `W_start`/`W_end`)."""
    import torch
    import torch.nn as nn

    class CopyPointerHead(nn.Module):
        """Scores frozen Pre-RoPE `K_cached` for verbatim copy start `i*` and conditioned end `j*`."""

        def __init__(self, d_h: int, d_k: int, d_phi: int) -> None:
            super().__init__()
            self.hidden_size = int(d_h)
            self.k_dim = int(d_k)
            self.grounding_dim = int(d_phi)
            self.logit_scale = nn.Parameter(torch.tensor(12.0, dtype=torch.float32))
            self.trigger_proj = nn.Linear(d_h + d_phi, 1, bias=True)
            self.w_start = nn.Linear(d_h + d_phi, d_k, bias=True)
            self.w_end = nn.Linear(d_h + d_k + d_phi, d_k, bias=True)

        def forward(
            self,
            h_t: Any,  # [B, T, d_h] or [N, d_h]
            phi_t: Any,  # [B, T, d_phi] or [N, d_phi]
            k_cached: Any,  # [S, d_k] frozen Pre-RoPE source keys
            start_indices: Any | None = None,  # [N] ground-truth or predicted i* for conditioning W_end
            min_span_len: int = DEFAULT_MIN_COPY_SPAN,
        ) -> dict[str, Any]:
            import torch.nn.functional as F

            # Normalize to 2D [N, *]
            orig_ndim = h_t.ndim
            if orig_ndim == 3:
                b_sz, t_sz, _ = h_t.shape
                h_flat = h_t.reshape(b_sz * t_sz, self.hidden_size)
                phi_flat = phi_t.reshape(b_sz * t_sz, self.grounding_dim)
            else:
                h_flat = h_t
                phi_flat = phi_t

            feat = torch.cat([h_flat, phi_flat], dim=-1)
            trig_logits = self.trigger_proj(feat).squeeze(-1)  # [N]
            p_copy = torch.sigmoid(trig_logits)

            k_norm = F.normalize(k_cached.float(), p=2, dim=-1)  # [S, d_k]
            scale = self.logit_scale.float().clamp(1.0, 40.0)

            q_start = F.normalize(self.w_start(feat).float(), p=2, dim=-1)  # [N, d_k]
            logits_start = torch.matmul(q_start, k_norm.transpose(0, 1)) * scale

            if start_indices is None:
                cond_idx = torch.argmax(logits_start, dim=-1)
            else:
                cond_idx = start_indices.long().clamp(0, k_cached.shape[0] - 1)
            k_start = k_norm[cond_idx].to(h_flat.dtype)  # [N, d_k]

            end_in = torch.cat([h_flat, k_start, phi_flat], dim=-1)
            q_end = F.normalize(self.w_end(end_in).float(), p=2, dim=-1)  # [N, d_k]
            logits_end = torch.matmul(q_end, k_norm.transpose(0, 1)) * scale

            # Causally mask end pointer j < i* + min_span_len - 1
            s_len = k_cached.shape[0]
            j_grid = torch.arange(s_len, device=logits_end.device).unsqueeze(0)  # [1, S]
            min_end = (cond_idx + max(0, int(min_span_len) - 1)).unsqueeze(1)  # [N, 1]
            # Only mask if at least one valid end index exists
            has_valid = (min_end < s_len)
            invalid_mask = (j_grid < min_end) & has_valid
            logits_end = logits_end.masked_fill(invalid_mask, -1e4)

            return {
                "trig_logits": trig_logits,
                "p_copy": p_copy,
                "logits_start": logits_start,
                "logits_end": logits_end,
            }

    head = CopyPointerHead(hidden_size, k_dim, grounding_dim)
    if device is not None or dtype is not None:
        head = head.to(device=device, dtype=dtype)
    return head


def _find_decoder_layers(model: Any) -> Any:
    """Locate the list of transformer decoder layers across Gemma-4 / Qwen2.5 / Llama HF models."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise AttributeError("Could not locate decoder layers on model")


def attach_pointer_splice_lora(
    model: Any,
    config: PointerSpliceLoRAConfig,
    *,
    k_dim: int | None = None,
) -> dict[str, Any]:
    """Freeze entire base model (`k_proj`/`v_proj` 100% frozen!), attach rank-r LoRA ONLY to
    `q_proj`/`o_proj` on `config.global_layers`, and build `CopyPointerHead`.

    Returns dict with `pointer_head`, `attached_layers`, `trainable_params`, `kv_proj_trainable_params`.
    """
    # 1. Freeze 100% of base model parameters
    for p in model.parameters():
        p.requires_grad = False

    layers = _find_decoder_layers(model)
    n_layers = len(layers)
    attached: list[int] = []
    inferred_hidden: int | None = None
    inferred_k_dim: int | None = k_dim

    for l_idx in config.global_layers:
        if not (0 <= int(l_idx) < n_layers):
            continue
        layer = layers[int(l_idx)]
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for mod_name in config.target_modules:
            if mod_name in ("k_proj", "v_proj"):
                raise RuntimeError("Invariant breach: attempted to attach LoRA to k_proj/v_proj")
            sub = getattr(attn, mod_name, None)
            if sub is not None and hasattr(sub, "in_features") and hasattr(sub, "out_features"):
                if mod_name == "q_proj" and inferred_hidden is None:
                    inferred_hidden = int(sub.in_features)
                wrapped = build_query_only_lora_linear(
                    sub, rank=config.lora_rank, alpha=config.lora_alpha
                )
                setattr(attn, mod_name, wrapped)
        if inferred_k_dim is None:
            k_proj = getattr(attn, "k_proj", None)
            if k_proj is not None and hasattr(k_proj, "out_features"):
                inferred_k_dim = int(k_proj.out_features)
        attached.append(int(l_idx))

    if inferred_hidden is None:
        inferred_hidden = int(
            getattr(getattr(model, "config", None), "hidden_size", None)
            or getattr(getattr(getattr(model, "config", None), "text_config", None), "hidden_size", 1536)
        )
    if inferred_k_dim is None:
        inferred_k_dim = 512

    ref_param = next(model.parameters())
    pointer_head = build_copy_pointer_head(
        hidden_size=inferred_hidden,
        k_dim=inferred_k_dim,
        grounding_dim=config.grounding_dim,
        device=ref_param.device,
        dtype=ref_param.dtype,
    )

    # Hard invariant verification: 0 trainable params in any k_proj or v_proj
    kv_trainable = 0
    lora_trainable = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            if "k_proj" in name or "v_proj" in name:
                kv_trainable += p.numel()
            else:
                lora_trainable += p.numel()
    assert kv_trainable == 0, f"FATAL: k_proj/v_proj has {kv_trainable} trainable params!"

    head_trainable = sum(p.numel() for p in pointer_head.parameters() if p.requires_grad)
    total_trainable = lora_trainable + head_trainable
    return {
        "pointer_head": pointer_head,
        "attached_layers": attached,
        "lora_trainable_params": lora_trainable,
        "pointer_head_trainable_params": head_trainable,
        "total_trainable_params": total_trainable,
        "bf16_mib": round((total_trainable * 2) / (1024.0 * 1024.0), 3),
        "kv_proj_trainable_params": kv_trainable,
        "hidden_size": inferred_hidden,
        "k_dim": inferred_k_dim,
    }


def compute_pointer_splice_loss(
    *,
    trig_logits: Any,  # [N]
    logits_start: Any,  # [N, S]
    logits_end: Any,  # [N, S]
    z_targets: Any,  # [N] float/int {0, 1}
    start_targets: Any,  # [N] int64 (valid where z_targets == 1)
    end_targets: Any,  # [N] int64 (valid where z_targets == 1)
    lm_logits_novel: Any | None = None,  # [N_novel, V] optional novel-token LM logits
    novel_token_targets: Any | None = None,  # [N_novel] optional novel-token target IDs
    margin_mu: float = DEFAULT_MARGIN_MU,
) -> dict[str, Any]:
    """Compute Stage 2 joint loss: `L_CE^novel + L_BCE^trig + L_ptr + L_margin (mu=1.5)`."""
    import torch
    import torch.nn.functional as F

    z_f = z_targets.float()
    loss_bce_trig = F.binary_cross_entropy_with_logits(trig_logits.float(), z_f)

    if lm_logits_novel is not None and novel_token_targets is not None and novel_token_targets.numel() > 0:
        loss_ce_novel = F.cross_entropy(lm_logits_novel.float(), novel_token_targets.long())
    else:
        loss_ce_novel = torch.zeros((), device=trig_logits.device, dtype=torch.float32)

    copy_mask = z_targets.bool()
    if copy_mask.any():
        ls = logits_start[copy_mask].float()  # [M, S]
        le = logits_end[copy_mask].float()  # [M, S]
        st = start_targets[copy_mask].long()  # [M]
        et = end_targets[copy_mask].long()  # [M]

        loss_ptr = F.cross_entropy(ls, st) + F.cross_entropy(le, et)

        # Margin loss: relu(mu - (s_{i*} - max_{i != i*} s_i))
        def _margin_term(logits_mat: Any, tgt_idx: Any) -> Any:
            m_cnt, s_sz = logits_mat.shape
            if s_sz <= 1:
                return torch.zeros((), device=logits_mat.device, dtype=torch.float32)
            rows = torch.arange(m_cnt, device=logits_mat.device)
            pos_score = logits_mat[rows, tgt_idx]
            masked = logits_mat.clone()
            masked[rows, tgt_idx] = -1e9
            hard_neg = masked.max(dim=-1).values
            return F.relu(float(margin_mu) - (pos_score - hard_neg)).mean()

        loss_margin = _margin_term(ls, st) + _margin_term(le, et)
    else:
        loss_ptr = torch.zeros((), device=trig_logits.device, dtype=torch.float32)
        loss_margin = torch.zeros((), device=trig_logits.device, dtype=torch.float32)

    total_loss = loss_ce_novel + loss_bce_trig + loss_ptr + loss_margin
    return {
        "loss_total": total_loss,
        "loss_ce_novel": loss_ce_novel,
        "loss_bce_trig": loss_bce_trig,
        "loss_ptr": loss_ptr,
        "loss_margin": loss_margin,
    }
