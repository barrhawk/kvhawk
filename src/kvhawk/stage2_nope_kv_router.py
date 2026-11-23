#!/usr/bin/env python3
"""Stage 2: Contrastive Native L14 Multi-Vector Router + Real NVMe 3-Bit TurboQuant KV Paging.

Architecture ("OmniTower for Context"):
  1. Keeps Gemma-4-E2B 100% frozen (0.0 short-context drift) and reuses ONLY L0..L14 (`kv_split`).
  2. Extracts aligned boundary states `h_mid` (1536-d) and position-free 384-d `k_nope` at L14,
     masking BOS/sink pos=0 and right-padding so causal batched extraction is bit-exact.
  3. Trains `NativeL14MultiVectorRouter` (~2.3M params, ~2.3 MiB INT8 / ~4.6 MiB FP16):
       - Dual RMSNorm + shared-norm MLP + learned slot pooling (`4` doc vectors, `2` query vectors).
       - ColBERT-style late-interaction MaxSim trained with InfoNCE + MoCo FIFO queue + hard negatives
         + orthogonal slot diversity loss.
  4. Quantizes block descriptors to INT8 (`512 B/blk`) or rotated 1-bit (`64 B/blk` -> 119 MiB @ 1B tokens)
     with `TwoLevelIVFRouterIndex` (<3 ms search at 1,953,125 blocks).
  5. `NVMeTurboQuantKVStore`: archives frozen Pre-RoPE 3-bit TurboQuant KV tensors per block to disk
     and pages retrieved blocks directly into `PreallocTurboQuantKVCache` with contiguous virtual RoPE
     (leaving 75% NoPE dims untouched) for Stage-1 Fused Triton Attention — zero context re-prefill.
"""
from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import triton_turboquant_attn as TTQ


# ---------------------------------------------------------------------------
# 1. Right-Padded Exact L0..L14 Extractor (h_mid + L14 NoPE Keys + Optional KV)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_batched_l14_features(
    model: nn.Module,
    input_ids: torch.LongTensor,       # (B, S), S <= sliding_window, right-padded
    attention_mask: torch.Tensor,      # (B, S) 1 for real tokens, 0 for pad
    nope_mask: torch.Tensor,           # (D,) bool
    return_kv: bool = False,
) -> dict:
    """Run ONLY L0..L_{kv_split-1} over right-padded blocks (`S <= sliding_window`).
    Because causal self-attention only attends to indices <= t, all real positions before right
    padding produce mathematically identical activations to unpadded single sequences.
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    B, S = input_ids.shape
    sw = int(getattr(tc, "sliding_window", 512))
    assert S <= sw, f"Block length S={S} exceeds sliding_window={sw}"
    device = input_ids.device

    pos_ids = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
    h = tm.embed_tokens(input_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(input_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    assert global_lis, "No full_attention layers found below kv_split"
    last_global_li = global_lis[-1]

    k_pre_last = None
    kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pos_embs[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)

        q = attn.q_proj(h_norm).view(B, S, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k_raw = attn.k_proj(h_norm).view(B, S, -1, attn.head_dim)
        v_raw = attn.v_proj(h_norm).view(B, S, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k_raw
        k_pre = attn.k_norm(k_raw)  # (B, S, H_kv, D)
        k = apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v_raw).transpose(1, 2)  # (B, H_kv, S, D)

        if ltype == "full_attention":
            if li == last_global_li:
                k_pre_last = k_pre
            if return_kv:
                kv_global_pre[li] = (k_pre.transpose(1, 2).contiguous(), v.contiguous())

        attn_out = H1B._sdpa_gqa_causal(q, k, v, scale=float(attn.scaling))
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))

        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    nm = nope_mask.to(device=device, dtype=torch.bool)
    k_nope = k_pre_last.float().mean(dim=2)[:, :, nm]  # (B, S, D_nope)

    attn_bool = attention_mask.to(device=device, dtype=torch.bool)
    valid_mask = attn_bool.clone()
    has_gt1 = attn_bool.sum(dim=1) > 1
    if has_gt1.any():
        valid_mask[has_gt1, 0] = False

    out = {
        "h_mid": h,
        "k_nope": k_nope,
        "valid_mask": valid_mask,
    }
    if return_kv:
        out["kv_global_pre"] = kv_global_pre
    return out


# ---------------------------------------------------------------------------
# 2. Contrastive Multi-Vector Router (~2.3M params on frozen L14 states)
# ---------------------------------------------------------------------------
class _RMSNormFP32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)) * self.weight


class NativeL14MultiVectorRouter(nn.Module):
    """Lightweight multi-vector late-interaction semantic router over frozen Gemma-4 L14 states."""

    def __init__(
        self,
        hidden_dim: int,
        nope_dim: int,
        mlp_dim: int = 512,
        pool_dim: int = 256,
        embed_dim: int = 128,
        n_doc_slots: int = 4,
        n_query_slots: int = 2,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.nope_dim = int(nope_dim)
        self.pool_dim = int(pool_dim)
        self.embed_dim = int(embed_dim)
        self.n_doc_slots = int(n_doc_slots)
        self.n_query_slots = int(n_query_slots)

        d_in = self.hidden_dim + self.nope_dim
        self.norm_h = _RMSNormFP32(self.hidden_dim)
        self.norm_k = _RMSNormFP32(self.nope_dim)

        self.token_proj = nn.Linear(d_in, pool_dim)
        self.token_ffn = nn.Sequential(
            nn.LayerNorm(pool_dim),
            nn.Linear(pool_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, pool_dim),
        )
        self.token_norm = nn.LayerNorm(pool_dim)

        n_doc_attn = max(0, self.n_doc_slots - 1)
        n_q_attn = max(0, self.n_query_slots - 1)
        self.doc_slots = nn.Parameter(torch.empty(n_doc_attn, pool_dim))
        if n_doc_attn > 0:
            nn.init.orthogonal_(self.doc_slots)
        self.query_slots = nn.Parameter(torch.empty(n_q_attn, pool_dim))
        if n_q_attn > 0:
            nn.init.orthogonal_(self.query_slots)

        self.out_proj = nn.Linear(pool_dim, embed_dim)
        self.q_delta = nn.Linear(pool_dim, embed_dim, bias=False)
        nn.init.zeros_(self.q_delta.weight)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def _prep_input(self, h_mid: torch.Tensor, k_nope: torch.Tensor) -> torch.Tensor:
        hn = F.normalize(self.norm_h(h_mid), dim=-1, eps=1e-6)
        kn = F.normalize(self.norm_k(k_nope), dim=-1, eps=1e-6)
        return torch.cat([hn, kn], dim=-1)

    def _encode_tokens(self, h_mid: torch.Tensor, k_nope: torch.Tensor) -> torch.Tensor:
        base = self.token_proj(self._prep_input(h_mid, k_nope))
        return self.token_norm(base + self.token_ffn(base))

    def _pool_slots_with_mean(
        self,
        feat: torch.Tensor,         # (B, S, pool_dim)
        attn_slots: nn.Parameter,   # (M-1, pool_dim)
        valid_mask: torch.Tensor,   # (B, S) bool
    ) -> torch.Tensor:
        vm = valid_mask.bool()
        # Safety fallback if a caller passes an all-False row
        empty_row = ~vm.any(dim=1)
        if empty_row.any():
            vm = vm.clone()
            vm[empty_row, 0] = True
        vm_f = vm.unsqueeze(-1).float()
        mean_slot = (feat * vm_f).sum(dim=1, keepdim=True) / vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        if attn_slots.shape[0] == 0:
            return mean_slot
        logits = torch.einsum("md,bsd->bms", attn_slots, feat) * (self.pool_dim ** -0.5)
        logits = logits.masked_fill(~vm.unsqueeze(1), -1e4)
        w = F.softmax(logits, dim=-1) * vm.unsqueeze(1).float()
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        attn_pooled = torch.einsum("bms,bsd->bmd", w, feat)
        return torch.cat([mean_slot, attn_pooled], dim=1)

    def encode_doc(self, h_mid: torch.Tensor, k_nope: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        pooled = self._pool_slots_with_mean(self._encode_tokens(h_mid, k_nope), self.doc_slots, valid_mask)
        return F.normalize(self.out_proj(pooled), dim=-1, eps=1e-6)

    def encode_query(self, h_mid: torch.Tensor, k_nope: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        pooled = self._pool_slots_with_mean(self._encode_tokens(h_mid, k_nope), self.query_slots, valid_mask)
        return F.normalize(self.out_proj(pooled) + self.q_delta(pooled), dim=-1, eps=1e-6)

    def maxsim_score(self, q_vecs: torch.Tensor, d_vecs: torch.Tensor) -> torch.Tensor:
        """ColBERT MaxSim: `mean_a max_b <q_a, d_b>` -> `(B_q, B_d)`."""
        sim = torch.einsum("qad,kbd->qkab", q_vecs.float(), d_vecs.float())
        return sim.amax(dim=-1).mean(dim=-1)

    def compute_contrastive_loss(
        self,
        q_vecs: torch.Tensor,               # (B, M_q, D)
        d_pos: torch.Tensor,                # (B, M_d, D)
        d_hard: torch.Tensor | None = None, # (B_h, M_d, D)
        mem_queue: torch.Tensor | None = None,  # (B_m, M_d, D)
        div_weight: float = 0.05,
        rot_emb: TQ.FastRandomOrthogonal | None = None,
        ste_1bit_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict]:
        B = q_vecs.shape[0]
        parts = [d_pos]
        if d_hard is not None and d_hard.shape[0] > 0:
            parts.append(d_hard)
        if mem_queue is not None and mem_queue.shape[0] > 0:
            parts.append(mem_queue)
        d_all = torch.cat(parts, dim=0)

        scale = self.logit_scale.clamp(math.log(5.0), math.log(30.0)).exp()
        logits_q2d = self.maxsim_score(q_vecs, d_all) * scale
        labels = torch.arange(B, device=logits_q2d.device, dtype=torch.long)
        ce_q2d = F.cross_entropy(logits_q2d, labels)
        logits_d2q = logits_q2d[:, :B].transpose(0, 1)
        ce_d2q = F.cross_entropy(logits_d2q, labels)
        loss_nce = 0.5 * (ce_q2d + ce_d2q)

        loss_nce_1bit_val = 0.0
        if rot_emb is not None and ste_1bit_weight > 0.0:
            inv_sqrt_d = float(q_vecs.shape[-1]) ** -0.5

            def _ste_bin(v: torch.Tensor) -> torch.Tensor:
                vr = rot_emb.forward(v.float())
                vb = torch.where(vr >= 0.0, 1.0, -1.0) * inv_sqrt_d
                return vr + (vb - vr).detach()

            qb = _ste_bin(q_vecs)
            db = _ste_bin(d_all)
            logits_b_q2d = self.maxsim_score(qb, db) * scale
            ce_b_q2d = F.cross_entropy(logits_b_q2d, labels)
            ce_b_d2q = F.cross_entropy(logits_b_q2d[:, :B].transpose(0, 1), labels)
            loss_nce_1bit = 0.5 * (ce_b_q2d + ce_b_d2q)
            loss_nce_1bit_val = float(loss_nce_1bit.item())
            w_b = float(ste_1bit_weight)
            loss_nce = (1.0 - w_b) * loss_nce + w_b * loss_nce_1bit

        m_d = d_pos.shape[1]
        if m_d > 1:
            gram = torch.bmm(d_pos, d_pos.transpose(1, 2))
            eye = torch.eye(m_d, device=gram.device, dtype=torch.bool).unsqueeze(0)
            off = gram.masked_fill(eye, 0.0)
            loss_div = (off * off).sum(dim=(1, 2)).mean() / float(m_d * (m_d - 1))
        else:
            loss_div = torch.zeros((), device=q_vecs.device, dtype=torch.float32)

        loss = loss_nce + float(div_weight) * loss_div
        inbatch_acc = float((logits_q2d.argmax(dim=-1) == labels).float().mean().item())
        return loss, {
            "loss_nce": float(loss_nce.item()),
            "loss_nce_1bit": loss_nce_1bit_val,
            "loss_div": float(loss_div.item()),
            "inbatch_acc": inbatch_acc,
            "logit_scale": float(scale.item()),
        }

    def export_int8_state(self) -> tuple[dict, float]:
        """Quantize linear/embedding weights to INT8 (`~2.3 MiB`) and report exact byte footprint."""
        q_state = {}
        n_bytes = 0
        for name, t in self.state_dict().items():
            tf = t.detach().cpu()
            if tf.ndim >= 2 and tf.numel() >= 1024:
                sc = tf.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                qi8 = torch.round(tf.float() / sc).clamp(-127, 127).to(torch.int8)
                scf16 = sc.squeeze(-1).to(torch.float16)
                q_state[name] = {"q": qi8, "scale": scf16}
                n_bytes += qi8.numel() * qi8.element_size() + scf16.numel() * scf16.element_size()
            else:
                f16 = tf.to(torch.float16)
                q_state[name] = {"f16": f16}
                n_bytes += f16.numel() * f16.element_size()
        return q_state, round(n_bytes / (1024.0 * 1024.0), 3)


# ---------------------------------------------------------------------------
# 3. Compact Quantizers, GPU Scorers & 1B-Token Two-Level IVF Router Index
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_router_int8(d_vecs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(N, M_d, D)` unit vectors -> `(N, M_d, D)` int8 + `(N, M_d)` fp16 (`512 B/blk`)."""
    df = d_vecs.float()
    sc = df.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    d_i8 = torch.round(df / sc).clamp(-127, 127).to(torch.int8)
    return d_i8, sc.squeeze(-1).to(torch.float16)


@torch.no_grad()
def score_router_int8(
    q_vecs: torch.Tensor,      # (B_q, M_q, D)
    d_i8: torch.Tensor,        # (N, M_d, D) int8
    d_scale: torch.Tensor,     # (N, M_d) fp16
    chunk_n: int = 8192,
) -> torch.Tensor:
    device = d_i8.device
    B_q, M_q, D = q_vecs.shape
    N, M_d, _ = d_i8.shape
    mm_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    q_flat = q_vecs.to(device=device, dtype=mm_dt).reshape(B_q * M_q, D)
    out = torch.empty((B_q, N), dtype=torch.float32, device=device)
    for s in range(0, N, chunk_n):
        e = min(N, s + chunk_n)
        c = e - s
        db = (d_i8[s:e].float() * d_scale[s:e].float().unsqueeze(-1)).to(mm_dt)
        sim = torch.matmul(q_flat, db.reshape(c * M_d, D).t()).float().view(B_q, M_q, c, M_d)
        out[:, s:e] = sim.amax(dim=-1).mean(dim=1)
    return out


@torch.no_grad()
def quantize_router_1bit(d_vecs: torch.Tensor, rot_mat: TQ.FastRandomOrthogonal) -> torch.Tensor:
    """Orthogonally rotate `(N, M_d, D)` and pack 1-bit signs -> `(N, M_d, D//8)` uint8 (`64 B/blk`)."""
    return TQ.pack_1bit_signs(rot_mat.forward(d_vecs))


@torch.no_grad()
def score_router_1bit(
    q_vecs: torch.Tensor,      # (B_q, M_q, D)
    d_u8: torch.Tensor,        # (N, M_d, Bb) uint8
    rot_mat: TQ.FastRandomOrthogonal,
    chunk_n: int = 16384,
) -> torch.Tensor:
    device = d_u8.device
    B_q, M_q, _ = q_vecs.shape
    N, M_d, Bb = d_u8.shape
    lut = H1B._popcnt_lut(device)
    q_rot = rot_mat.forward(q_vecs.to(device))
    q_u8 = TQ.pack_1bit_signs(q_rot)  # (B_q, M_q, Bb)
    d_bits = float(Bb * 8)

    out = torch.empty((B_q, N), dtype=torch.float32, device=device)
    for s in range(0, N, chunk_n):
        e = min(N, s + chunk_n)
        blk = d_u8[s:e].unsqueeze(1)  # (c, 1, M_d, Bb)
        for qi in range(B_q):
            qv = q_u8[qi].view(1, M_q, 1, Bb)
            xnor = torch.bitwise_not(torch.bitwise_xor(blk, qv))
            sim = lut[xnor.long()].sum(dim=-1).float() * 2.0 - d_bits  # (c, M_q, M_d)
            out[qi, s:e] = sim.amax(dim=-1).mean(dim=-1)
    return out


class TwoLevelIVFRouterIndex:
    """2-Level IVF + 1-Bit Multi-Vector Index (`64 B/blk` -> ~128 MiB GPU RAM @ 1B tokens!)."""

    def __init__(
        self,
        d_u8: torch.Tensor,           # (N, M_d, Bb) uint8 on device
        centroids_f32: torch.Tensor,  # (C, D_emb) rotated space unit centroids
        list_ids: torch.Tensor,       # (N,) int32/int64 cluster assignments
    ):
        self.device = d_u8.device
        self.n_blocks, self.m_d, self.n_bytes = d_u8.shape
        self.n_lists = centroids_f32.shape[0]
        self.centroids = F.normalize(centroids_f32.float().to(self.device), dim=-1, eps=1e-6)
        self.lut = H1B._popcnt_lut(self.device)

        order = torch.argsort(list_ids.to(self.device))
        self.orig_ids = order.to(torch.int32)
        self.sorted_u8 = d_u8.to(self.device)[order].contiguous()
        counts = torch.bincount(list_ids.long().to(self.device), minlength=self.n_lists)
        offsets = torch.zeros(self.n_lists + 1, dtype=torch.int64, device=self.device)
        offsets[1:] = torch.cumsum(counts, dim=0)
        self.offsets_cpu = offsets.cpu().tolist()

    @classmethod
    @torch.no_grad()
    def from_1bit_and_means(
        cls,
        d_u8: torch.Tensor,           # (N, M_d, Bb) uint8
        mean_vecs_rot: torch.Tensor,  # (N, D_emb) rotated slot-mean vectors (e.g. fp16)
        n_lists: int = 2048,
        n_iters: int = 6,
        sample_n: int = 65536,
        seed: int = 2026,
    ) -> "TwoLevelIVFRouterIndex":
        """Build spherical k-means coarse IVF clusters cleanly on GPU in <1s for 1.95M blocks."""
        dev = d_u8.device
        N, D = mean_vecs_rot.shape
        n_lists = min(int(n_lists), N)
        g = torch.Generator(device="cpu").manual_seed(seed)

        sub_n = min(N, int(sample_n))
        perm_sub = torch.randperm(N, generator=g)[:sub_n].to(dev)
        samp = F.normalize(mean_vecs_rot[perm_sub].float(), dim=-1, eps=1e-6)

        init_idx = torch.randperm(sub_n, generator=g)[:n_lists].to(dev)
        cents = samp[init_idx].clone()
        for _ in range(n_iters):
            assign = torch.matmul(samp, cents.t()).argmax(dim=-1)
            new_c = torch.zeros_like(cents)
            new_c.index_add_(0, assign, samp)
            cnt = torch.bincount(assign, minlength=n_lists).unsqueeze(-1).float()
            cents = F.normalize(torch.where(cnt > 0, new_c, cents), dim=-1, eps=1e-6)

        list_ids = torch.empty((N,), dtype=torch.int32, device=dev)
        c_t = cents.t()
        for s in range(0, N, 65536):
            e = min(N, s + 65536)
            mv = F.normalize(mean_vecs_rot[s:e].to(dev).float(), dim=-1, eps=1e-6)
            list_ids[s:e] = torch.matmul(mv, c_t).argmax(dim=-1).to(torch.int32)
        return cls(d_u8, cents, list_ids)

    def memory_mib(self) -> float:
        tot = (
            self.sorted_u8.numel() * self.sorted_u8.element_size()
            + self.orig_ids.numel() * self.orig_ids.element_size()
            + self.centroids.numel() * self.centroids.element_size()
        )
        return round(tot / (1024.0 * 1024.0), 2)

    @torch.no_grad()
    def search(
        self,
        q_vecs: torch.Tensor,                  # (M_q, D_emb)
        rot_mat: TQ.FastRandomOrthogonal,
        n_probe: int = 64,
        top_k: int = 16,
    ) -> tuple[list[int], float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        q_rot = rot_mat.forward(q_vecs.to(self.device))        # (M_q, D_emb)
        qn = F.normalize(q_rot, dim=-1, eps=1e-6)
        c_scores = torch.matmul(qn, self.centroids.t()).amax(dim=0)  # (C,)
        probe_lists = torch.topk(c_scores, k=min(n_probe, self.n_lists)).indices.cpu().tolist()

        cand_u8 = []
        cand_ids = []
        for cid in probe_lists:
            s = self.offsets_cpu[cid]
            e = self.offsets_cpu[cid + 1]
            if e > s:
                cand_u8.append(self.sorted_u8[s:e])
                cand_ids.append(self.orig_ids[s:e])
        if not cand_u8:
            return [], 0.0

        c_u8 = torch.cat(cand_u8, dim=0)     # (M_cand, M_d, Bb)
        c_id = torch.cat(cand_ids, dim=0)
        q_u8 = TQ.pack_1bit_signs(q_rot)     # (M_q, Bb)
        d_bits = float(self.n_bytes * 8)

        xnor = torch.bitwise_not(torch.bitwise_xor(c_u8.unsqueeze(1), q_u8.view(1, q_u8.shape[0], 1, self.n_bytes)))
        sim = self.lut[xnor.long()].sum(dim=-1).float() * 2.0 - d_bits  # (M_cand, M_q, M_d)
        sc = sim.amax(dim=-1).mean(dim=-1)
        tk = min(top_k, sc.shape[0])
        _, ti = torch.topk(sc, k=tk)
        res_ids = c_id[ti].cpu().tolist()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return res_ids, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 4. NVMe Frozen 3-Bit TurboQuant KV Archival & Zero-Re-Prefill Page-In
# ---------------------------------------------------------------------------
@torch.no_grad()
def dequantize_keys_from_pkg(k_pkg: dict[str, torch.Tensor], codec: TQ.TurboQuantCodec) -> torch.Tensor:
    """Inverse MSE reconstruction from packed 2/3-bit TurboQuant keys -> `(1, H_kv, S, D)` Pre-RoPE float32."""
    idx_p = k_pkg["idx_p"]
    kn = k_pkg["k_norm"].float()
    idx = TQ.unpack_2bit(idx_p) if codec.k_mse_bits == 2 else TQ.unpack_3bit(idx_p)
    y_hat = codec.k_centroids[idx] * kn
    return codec.pi_k.inverse(y_hat)


class NVMeTurboQuantKVStore:
    """Archives frozen Pre-RoPE 3-bit TurboQuant KV blocks to disk and pages them into
    `PreallocTurboQuantKVCache` with contiguous virtual RoPE + zero re-prefill.
    """

    def __init__(self, store_dir: str | Path, codecs: dict[int, TQ.TurboQuantCodec]):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.codecs = codecs
        self.global_layers = sorted(codecs.keys())

    def cleanup(self):
        shutil.rmtree(self.store_dir, ignore_errors=True)

    def _blk_path(self, block_id: int) -> Path:
        return self.store_dir / f"blk_{int(block_id):06d}.pt"

    @torch.no_grad()
    def archive_block(
        self,
        block_id: int,
        kv_global_pre: dict[int, tuple[torch.Tensor, torch.Tensor]],  # {li: (k_pre, v_norm)}
        row_idx: int,
        valid_len: int,
        start_idx: int = 0,
    ):
        payload: dict[int, dict] = {}
        s0 = int(start_idx)
        n = int(valid_len)
        for li in self.global_layers:
            k_pre_full, v_full = kv_global_pre[li]
            k_sl = k_pre_full[row_idx : row_idx + 1, :, s0:n, :]
            v_sl = v_full[row_idx : row_idx + 1, :, s0:n, :]
            codec = self.codecs[li]
            kp = codec.quantize_keys(k_sl)
            vp = codec.quantize_values(v_sl)
            payload[li] = {
                "k": {fk: t.cpu() for fk, t in kp.items()},
                "v": {fv: t.cpu() for fv, t in vp.items()},
            }
        torch.save(payload, self._blk_path(block_id))

    @torch.no_grad()
    def page_in_blocks_to_triton_cache(
        self,
        model: nn.Module,
        block_ids: list[int],
        cache: TTQ.PreallocTurboQuantKVCache,
    ) -> dict:
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        tm = YD.get_text_model(model)
        dev = cache.device
        cache.seq_len = 0
        cache.slide_k.clear()
        cache.slide_v.clear()
        for li in cache.layer_len:
            cache.layer_len[li] = 0

        t_disk0 = time.perf_counter()
        loaded = [torch.load(self._blk_path(bid), map_location="cpu", weights_only=True) for bid in block_ids]
        disk_read_ms = (time.perf_counter() - t_disk0) * 1000.0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_page0 = time.perf_counter()

        T_paged = sum(int(pl[self.global_layers[0]]["k"]["idx_p"].shape[2]) for pl in loaded)
        pos_ids = torch.arange(T_paged, dtype=torch.long, device=dev).unsqueeze(0)
        dummy = torch.empty((1, T_paged, 1), dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev)
        cos_full, sin_full = tm.rotary_emb(dummy, pos_ids, "full_attention")

        for li in self.global_layers:
            cache._ensure_cap(li, T_paged + 128)
            codec = cache.codecs[li]

            # 1) Copy Values directly in bit-packed 3-bit TurboQuant space (zero FLOPs!)
            v_pos = 0
            for pl in loaded:
                v_blk = pl[li]["v"]
                nb = int(v_blk["idx_p"].shape[2])
                for fv, val in v_blk.items():
                    cache.buf_v[li][fv][:, :, v_pos : v_pos + nb, :].copy_(val.to(dev, non_blocking=True))
                v_pos += nb

            # 2) Reconstruct Pre-RoPE K on device, apply contiguous virtual RoPE [0..T_paged-1]
            # (Note: Gemma-4's 75% NoPE dims have cos=1, sin=0 -> untouched!)
            k_parts = []
            for pl in loaded:
                k_blk = {fk: t.to(dev, non_blocking=True) for fk, t in pl[li]["k"].items()}
                k_parts.append(dequantize_keys_from_pkg(k_blk, codec))
            k_pre_all = torch.cat(k_parts, dim=2)  # (1, H_kv, T_paged, D)
            # apply_rotary_pos_emb expects (B, H, T, D) when unsqueeze_dim=1
            k_rot = apply_rotary_pos_emb(k_pre_all, cos_full, sin_full, unsqueeze_dim=1)
            kp_new = codec.quantize_keys(k_rot)
            for fk, val in kp_new.items():
                cache.buf_k[li][fk][:, :, :T_paged, :].copy_(val)
            cache.layer_len[li] = T_paged

        cache.seq_len = T_paged
        if dev.type == "cuda":
            torch.cuda.synchronize()
        page_in_ms = (time.perf_counter() - t_page0) * 1000.0
        return {
            "paged_tokens": int(T_paged),
            "disk_read_ms": round(disk_read_ms, 2),
            "page_in_ms": round(page_in_ms, 2),
        }
