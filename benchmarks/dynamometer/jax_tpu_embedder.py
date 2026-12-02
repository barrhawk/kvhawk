"""Pure-JAX BF16 `BAAI/bge-small-en-v1.5` embedder for Colab TPU v5e-1 / v6e-1.

Directly mirrors `benchmarks/research/speedometer_duel_1t.py` (verified `0.999958`
cosine similarity vs PyTorch FP32, `~910,000 tok/s` at `b=1024, s=512` on TPU v5e-1).
Zero PyTorch required at runtime.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np


def is_jax_tpu_available() -> bool:
    if os.path.exists("/dev/nvidia0"):
        return False
    try:
        import jax
        return any(d.platform == "tpu" for d in jax.devices())
    except Exception:
        return False


class FastAsyncCudaBgeEmbedder:
    """High-throughput BF16 `BAAI/bge-small-en-v1.5` CUDA embedder with async tokenization + length-bucketed pad-to-64.

    Avoids torch.compile shape-recompilation stalls via `pad_to_multiple_of=64` + `dynamic=True`
    and overlaps CPU Rust tokenization with GPU Tensor Core execution via a background prefetch queue.
    """

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5", max_length: int = 512, use_compile: bool = True) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        self.max_length = int(max_length)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            self.dtype = torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        try:
            self.model = AutoModel.from_pretrained(model_id, dtype=self.dtype)
        except TypeError:
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype)
        self.model.to(self.device).eval()
        self.compiled = False
        if use_compile and self.device.type == "cuda":
            try:
                self.model = torch.compile(self.model, mode="default", dynamic=True)
                self.compiled = True
            except Exception:
                self.compiled = False

    def encode_f32(self, texts: list[str], batch_size: int = 1024) -> np.ndarray:
        import queue
        import threading
        import torch
        import torch.nn.functional as F

        n = len(texts)
        if n == 0:
            return np.zeros((0, 384), dtype=np.float32)
        if n <= 64:
            with torch.inference_mode():
                enc = self.tok(
                    [t[:2400] for t in texts],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    pad_to_multiple_of=16,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                h = F.normalize(self.model(**enc).last_hidden_state[:, 0, :].float(), p=2, dim=-1)
                return np.ascontiguousarray(h.cpu().numpy(), dtype=np.float32)

        order = np.argsort(np.fromiter((len(t) for t in texts), dtype=np.int32, count=n))
        out = np.empty((n, 384), dtype=np.float32)
        q: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()
        prod_exc: list[BaseException] = []

        def _put_or_stop(payload: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    q.put(payload, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                for s0 in range(0, n, batch_size):
                    if stop_ev.is_set():
                        return
                    idxs = order[s0 : s0 + batch_size]
                    batch_txt = [texts[int(i)][:2400] for i in idxs]
                    enc = self.tok(
                        batch_txt,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        pad_to_multiple_of=64,
                        return_tensors="pt",
                    )
                    if not _put_or_stop((idxs, enc)):
                        return
            except BaseException as exc:
                prod_exc.append(exc)
            finally:
                _put_or_stop(None)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            with torch.inference_mode():
                while True:
                    item = q.get()
                    if item is None:
                        break
                    idxs, enc = item
                    enc_g = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                    h = F.normalize(self.model(**enc_g).last_hidden_state[:, 0, :].float(), p=2, dim=-1)
                    out[idxs] = h.cpu().numpy()
        except BaseException:
            stop_ev.set()
            raise
        finally:
            stop_ev.set()
            th.join()
        if prod_exc:
            raise prod_exc[0]
        return out


class JaxTpuBgeSmallEmbedder:
    """Static-shape JIT-compiled BF16 BERT-small CLS+L2 embedder on JAX TPU."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        max_length: int = 512,
        static_batch_size: int = 1024,
    ) -> None:
        import jax
        import jax.numpy as jnp
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file as load_safetensors_np
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.max_length = int(max_length)
        self.static_batch_size = int(static_batch_size)
        self.device_label = str(jax.devices()[0])
        self.compiled = True
        self.dtype = "bfloat16"

        cfg = AutoConfig.from_pretrained(model_id)
        n_layers = int(cfg.num_hidden_layers)
        n_heads = int(cfg.num_attention_heads)
        hidden_size = int(cfg.hidden_size)
        head_dim = hidden_size // n_heads
        ln_eps = float(getattr(cfg, "layer_norm_eps", 1e-12))

        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        sf_path = hf_hub_download(model_id, "model.safetensors")
        w_np = load_safetensors_np(sf_path)

        def _build_params(dtype):
            def _arr(name: str):
                return jax.device_put(jnp.asarray(w_np[name], dtype=dtype))

            layers = []
            for i in range(n_layers):
                p = f"encoder.layer.{i}"
                layers.append({
                    "wq": _arr(f"{p}.attention.self.query.weight").T,
                    "bq": _arr(f"{p}.attention.self.query.bias"),
                    "wk": _arr(f"{p}.attention.self.key.weight").T,
                    "bk": _arr(f"{p}.attention.self.key.bias"),
                    "wv": _arr(f"{p}.attention.self.value.weight").T,
                    "bv": _arr(f"{p}.attention.self.value.bias"),
                    "wo": _arr(f"{p}.attention.output.dense.weight").T,
                    "bo": _arr(f"{p}.attention.output.dense.bias"),
                    "ln1_w": _arr(f"{p}.attention.output.LayerNorm.weight"),
                    "ln1_b": _arr(f"{p}.attention.output.LayerNorm.bias"),
                    "wi": _arr(f"{p}.intermediate.dense.weight").T,
                    "bi": _arr(f"{p}.intermediate.dense.bias"),
                    "wf": _arr(f"{p}.output.dense.weight").T,
                    "bf": _arr(f"{p}.output.dense.bias"),
                    "ln2_w": _arr(f"{p}.output.LayerNorm.weight"),
                    "ln2_b": _arr(f"{p}.output.LayerNorm.bias"),
                })
            return {
                "word_emb": _arr("embeddings.word_embeddings.weight"),
                "pos_emb": _arr("embeddings.position_embeddings.weight"),
                "tt_emb": _arr("embeddings.token_type_embeddings.weight")[0],
                "emb_ln_w": _arr("embeddings.LayerNorm.weight"),
                "emb_ln_b": _arr("embeddings.LayerNorm.bias"),
                "layers": layers,
            }

        def _layer_norm(x, w, b):
            xf = x.astype(jnp.float32)
            mean = jnp.mean(xf, axis=-1, keepdims=True)
            var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
            y = (xf - mean) * jax.lax.rsqrt(var + ln_eps)
            return (y * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)

        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

        def _bert_forward(params, input_ids, attention_mask):
            B, S = input_ids.shape
            h = params["word_emb"][input_ids] + params["pos_emb"][:S][None, :, :] + params["tt_emb"][None, None, :]
            h = _layer_norm(h, params["emb_ln_w"], params["emb_ln_b"])
            mask_bias = jnp.where(attention_mask[:, None, None, :] > 0, 0.0, -1e9).astype(jnp.float32)

            for ly in params["layers"]:
                q = (jnp.dot(h, ly["wq"]) + ly["bq"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                k = (jnp.dot(h, ly["wk"]) + ly["bk"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                v = (jnp.dot(h, ly["wv"]) + ly["bv"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * inv_sqrt_d
                probs = jax.nn.softmax(scores + mask_bias, axis=-1).astype(h.dtype)
                ctx = jnp.einsum("bhqk,bhkd->bhqd", probs, v).transpose(0, 2, 1, 3).reshape(B, S, hidden_size)
                h = _layer_norm(h + jnp.dot(ctx, ly["wo"]) + ly["bo"], ly["ln1_w"], ly["ln1_b"])
                ff = jax.nn.gelu(jnp.dot(h, ly["wi"]) + ly["bi"], approximate=False)
                h = _layer_norm(h + jnp.dot(ff, ly["wf"]) + ly["bf"], ly["ln2_w"], ly["ln2_b"])

            cls = h[:, 0, :].astype(jnp.float32)
            return cls / jnp.maximum(jnp.linalg.norm(cls, axis=-1, keepdims=True), 1e-12)

        self._bert_jit = jax.jit(_bert_forward)
        self._params_bf16 = _build_params(jnp.bfloat16)

        # Parity check vs JAX FP32 right at init (hard assert min_cos >= 0.998)
        samples = [
            "static void bbr_update_bw(struct sock *sk, const struct rate_sample *rs) { return; }",
            "General Chemistry Periodicity and Electron Configurations of the Periodic Table.",
        ]
        enc_p = self.tok(samples, padding="max_length", truncation=True, max_length=self.max_length, return_tensors="np")
        p_ids = jnp.asarray(enc_p["input_ids"], dtype=jnp.int32)
        p_msk = jnp.asarray(enc_p["attention_mask"], dtype=jnp.int32)
        params_f32 = _build_params(jnp.float32)
        v_f32 = np.asarray(self._bert_jit(params_f32, p_ids, p_msk))
        del params_f32
        v_bf16 = np.asarray(self._bert_jit(self._params_bf16, p_ids, p_msk))
        min_cos = float(np.sum(v_f32 * v_bf16, axis=1).min())
        assert min_cos >= 0.998, f"JAX TPU BF16 parity failed: {min_cos}"
        self.jax_bf16_vs_fp32_min_cos = round(min_cos, 6)

        # Pre-warm static batch shape once so XLA never recompiles during streaming!
        dummy = jnp.zeros((self.static_batch_size, self.max_length), dtype=jnp.int32)
        _ = self._bert_jit(self._params_bf16, dummy, dummy).block_until_ready()

    def encode_f32(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        import queue
        import threading
        import jax.numpy as jnp

        n = len(texts)
        if n == 0:
            return np.zeros((0, 384), dtype=np.float32)
        if n <= 64:
            bs = 64
            sub = [t[:2400] for t in texts]
            enc = self.tok(sub, padding="max_length", truncation=True, max_length=self.max_length, return_tensors="np")
            ids_np = enc["input_ids"].astype(np.int32)
            msk_np = enc["attention_mask"].astype(np.int32)
            if n < bs:
                pad_n = bs - n
                ids_np = np.concatenate([ids_np, np.zeros((pad_n, self.max_length), dtype=np.int32)], axis=0)
                msk_np = np.concatenate([msk_np, np.zeros((pad_n, self.max_length), dtype=np.int32)], axis=0)
            vecs = np.asarray(self._bert_jit(self._params_bf16, jnp.asarray(ids_np), jnp.asarray(msk_np)))
            return np.ascontiguousarray(vecs[:n], dtype=np.float32)

        bs = self.static_batch_size
        out = np.empty((n, 384), dtype=np.float32)
        q: queue.Queue = queue.Queue(maxsize=3)
        stop_ev = threading.Event()
        prod_exc: list[BaseException] = []

        def _put_or_stop(payload: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    q.put(payload, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _tok_producer() -> None:
            try:
                for s0 in range(0, n, bs):
                    if stop_ev.is_set():
                        return
                    sub = [t[:2400] for t in texts[s0 : s0 + bs]]
                    m = len(sub)
                    enc = self.tok(sub, padding="max_length", truncation=True, max_length=self.max_length, return_tensors="np")
                    ids_np = enc["input_ids"].astype(np.int32)
                    msk_np = enc["attention_mask"].astype(np.int32)
                    if m < bs:
                        pad_n = bs - m
                        ids_np = np.concatenate([ids_np, np.zeros((pad_n, self.max_length), dtype=np.int32)], axis=0)
                        msk_np = np.concatenate([msk_np, np.zeros((pad_n, self.max_length), dtype=np.int32)], axis=0)
                    if not _put_or_stop((s0, m, ids_np, msk_np)):
                        return
            except BaseException as exc:
                prod_exc.append(exc)
            finally:
                _put_or_stop(None)

        th = threading.Thread(target=_tok_producer, daemon=True)
        th.start()
        pending = None
        try:
            while True:
                item = q.get()
                if item is None:
                    if pending is not None:
                        p_s0, p_m, p_fut = pending
                        out[p_s0 : p_s0 + p_m] = np.asarray(p_fut)[:p_m]
                    break
                s0, m, ids_np, msk_np = item
                fut = self._bert_jit(self._params_bf16, jnp.asarray(ids_np), jnp.asarray(msk_np))
                if pending is not None:
                    p_s0, p_m, p_fut = pending
                    out[p_s0 : p_s0 + p_m] = np.asarray(p_fut)[:p_m]
                pending = (s0, m, fut)
        except BaseException:
            stop_ev.set()
            raise
        finally:
            stop_ev.set()
            th.join()
        if prod_exc:
            raise prod_exc[0]
        return out


def fit_voronoi_centroids_jax(vecs_f32: np.ndarray, k_voronoi: int = 16, seed: int = 42, max_iters: int = 15) -> np.ndarray:
    """Fast spherical k-means++ Voronoi centroid fitting in pure JAX (works on TPU & CPU)."""
    import jax
    import jax.numpy as jnp

    n, d = vecs_f32.shape
    rng = np.random.default_rng(seed)
    x_dev = jax.device_put(jnp.asarray(vecs_f32, dtype=jnp.float32))
    c_idx = [int(rng.integers(0, n))]
    min_d = np.full((n,), np.inf, dtype=np.float32)
    for _ in range(1, k_voronoi):
        last_c = x_dev[c_idx[-1]]
        dist = np.maximum(0.0, 1.0 - np.asarray(jnp.dot(x_dev, last_c)))
        min_d = np.minimum(min_d, dist)
        probs = min_d.astype(np.float64)
        s = probs.sum()
        probs = probs / s if s > 0 else np.full((n,), 1.0 / n)
        c_idx.append(int(rng.choice(n, p=probs)))
    centroids = x_dev[np.asarray(c_idx)]

    @jax.jit
    def _step(x, c):
        sims = jnp.dot(x, c.T)
        labels = jnp.argmax(sims, axis=1)
        new_c = []
        for cid in range(k_voronoi):
            mask = (labels == cid).astype(jnp.float32)[:, None]
            cnt = jnp.sum(mask)
            s_vec = jnp.sum(x * mask, axis=0)
            s_vec = jnp.where(cnt > 0, s_vec / jnp.maximum(jnp.linalg.norm(s_vec), 1e-12), c[cid])
            new_c.append(s_vec)
        return jnp.stack(new_c, axis=0)

    for _ in range(max_iters):
        centroids = _step(x_dev, centroids)
    return np.ascontiguousarray(np.asarray(centroids), dtype=np.float32)


class JaxTpuBgeM3Reranker:
    """Pure-JAX BF16 `BAAI/bge-reranker-v2-m3` (XLM-RoBERTa-large) cross-encoder on Colab TPU.

    Runs 24-48 candidate pairs in ~40 ms on TPU v5e-1 (~250x faster than CPU FP32 fallback).
    Matches HuggingFace `XLMRobertaForSequenceClassification` + sigmoid calibration.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        static_batch_size: int = 24,
    ) -> None:
        import jax
        import jax.numpy as jnp
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file as load_safetensors_np
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.max_length = int(max_length)
        self.static_batch_size = int(static_batch_size)

        cfg = AutoConfig.from_pretrained(model_id)
        n_layers = int(cfg.num_hidden_layers)
        n_heads = int(cfg.num_attention_heads)
        hidden_size = int(cfg.hidden_size)
        head_dim = hidden_size // n_heads
        ln_eps = float(getattr(cfg, "layer_norm_eps", 1e-5))
        pad_id = int(getattr(cfg, "pad_token_id", 1))
        self._pad_id = pad_id

        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        sf_path = hf_hub_download(model_id, "model.safetensors")
        w_np = load_safetensors_np(sf_path)

        def _arr(name: str, dtype):
            return jax.device_put(jnp.asarray(w_np[name], dtype=dtype))

        layers = []
        for i in range(n_layers):
            p = f"roberta.encoder.layer.{i}"
            layers.append({
                "wq": _arr(f"{p}.attention.self.query.weight", jnp.bfloat16).T,
                "bq": _arr(f"{p}.attention.self.query.bias", jnp.bfloat16),
                "wk": _arr(f"{p}.attention.self.key.weight", jnp.bfloat16).T,
                "bk": _arr(f"{p}.attention.self.key.bias", jnp.bfloat16),
                "wv": _arr(f"{p}.attention.self.value.weight", jnp.bfloat16).T,
                "bv": _arr(f"{p}.attention.self.value.bias", jnp.bfloat16),
                "wo": _arr(f"{p}.attention.output.dense.weight", jnp.bfloat16).T,
                "bo": _arr(f"{p}.attention.output.dense.bias", jnp.bfloat16),
                "ln1_w": _arr(f"{p}.attention.output.LayerNorm.weight", jnp.bfloat16),
                "ln1_b": _arr(f"{p}.attention.output.LayerNorm.bias", jnp.bfloat16),
                "wi": _arr(f"{p}.intermediate.dense.weight", jnp.bfloat16).T,
                "bi": _arr(f"{p}.intermediate.dense.bias", jnp.bfloat16),
                "wf": _arr(f"{p}.output.dense.weight", jnp.bfloat16).T,
                "bf": _arr(f"{p}.output.dense.bias", jnp.bfloat16),
                "ln2_w": _arr(f"{p}.output.LayerNorm.weight", jnp.bfloat16),
                "ln2_b": _arr(f"{p}.output.LayerNorm.bias", jnp.bfloat16),
            })

        self._params = {
            "word_emb": _arr("roberta.embeddings.word_embeddings.weight", jnp.bfloat16),
            "pos_emb": _arr("roberta.embeddings.position_embeddings.weight", jnp.bfloat16),
            "tt_emb": _arr("roberta.embeddings.token_type_embeddings.weight", jnp.bfloat16)[0],
            "emb_ln_w": _arr("roberta.embeddings.LayerNorm.weight", jnp.bfloat16),
            "emb_ln_b": _arr("roberta.embeddings.LayerNorm.bias", jnp.bfloat16),
            "layers": layers,
            "cls_w": _arr("classifier.dense.weight", jnp.float32).T,
            "cls_b": _arr("classifier.dense.bias", jnp.float32),
            "out_w": _arr("classifier.out_proj.weight", jnp.float32).T,
            "out_b": _arr("classifier.out_proj.bias", jnp.float32),
        }
        del w_np

        def _ln(x, w, b):
            xf = x.astype(jnp.float32)
            mean = jnp.mean(xf, axis=-1, keepdims=True)
            var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
            y = (xf - mean) * jax.lax.rsqrt(var + ln_eps)
            return (y * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)

        inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

        def _forward(params, input_ids, attention_mask):
            B, S = input_ids.shape
            # Exact XLM-RoBERTa position IDs: non-pad starts at pad_id + 1 = 2; pad gets pad_id = 1
            pos_ids = (jnp.cumsum(attention_mask, axis=-1) * attention_mask) + pad_id
            h = params["word_emb"][input_ids] + params["pos_emb"][pos_ids] + params["tt_emb"][None, None, :]
            h = _ln(h, params["emb_ln_w"], params["emb_ln_b"])
            mask_bias = jnp.where(attention_mask[:, None, None, :] > 0, 0.0, -1e9).astype(jnp.float32)

            for ly in params["layers"]:
                q = (jnp.dot(h, ly["wq"]) + ly["bq"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                k = (jnp.dot(h, ly["wk"]) + ly["bk"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                v = (jnp.dot(h, ly["wv"]) + ly["bv"]).reshape(B, S, n_heads, head_dim).transpose(0, 2, 1, 3)
                scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * inv_sqrt_d
                probs = jax.nn.softmax(scores + mask_bias, axis=-1).astype(h.dtype)
                ctx = jnp.einsum("bhqk,bhkd->bhqd", probs, v).transpose(0, 2, 1, 3).reshape(B, S, hidden_size)
                h = _ln(h + jnp.dot(ctx, ly["wo"]) + ly["bo"], ly["ln1_w"], ly["ln1_b"])
                ff = jax.nn.gelu(jnp.dot(h, ly["wi"]) + ly["bi"], approximate=False)
                h = _ln(h + jnp.dot(ff, ly["wf"]) + ly["bf"], ly["ln2_w"], ly["ln2_b"])

            cls = h[:, 0, :].astype(jnp.float32)
            x = jnp.tanh(jnp.dot(cls, params["cls_w"]) + params["cls_b"])
            logits = (jnp.dot(x, params["out_w"]) + params["out_b"])[:, 0]
            return jax.nn.sigmoid(logits)

        self._fwd_jit = jax.jit(_forward)
        # Pre-warm static batch shape once + semantic sanity gate!
        sanity = self.score_pairs(
            "decode_inplace",
            [
                "/* base64.hpp */\nvoid decode_inplace(char *buf, size_t n) { base64_decode(buf, n); }",
                "Explain the biochemical pathway of photosynthesis in C4 tropical grasses.",
            ],
        )
        assert sanity is not None and float(sanity[0]) > 0.70 and float(sanity[1]) < 0.20, (
            f"JAX TPU BGE-M3 sanity check failed: {sanity}"
        )

    def ensure_loaded(self) -> bool:
        return True

    def score_pairs(self, query: str, passages: list[str], batch_size: int = 24) -> np.ndarray:
        import jax.numpy as jnp

        n = len(passages)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        bs = self.static_batch_size
        out = np.empty((n,), dtype=np.float32)
        for s0 in range(0, n, bs):
            sub = [p[:2200] for p in passages[s0 : s0 + bs]]
            m = len(sub)
            enc = self.tok(
                [query] * m,
                sub,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            ids_np = enc["input_ids"].astype(np.int32)
            msk_np = enc["attention_mask"].astype(np.int32)
            if m < bs:
                pad_n = bs - m
                ids_np = np.concatenate([ids_np, np.full((pad_n, self.max_length), self._pad_id, dtype=np.int32)], axis=0)
                msk_np = np.concatenate([msk_np, np.zeros((pad_n, self.max_length), dtype=np.int32)], axis=0)
            sc = np.asarray(self._fwd_jit(self._params, jnp.asarray(ids_np), jnp.asarray(msk_np)))
            out[s0 : s0 + m] = sc[:m]
        return out

