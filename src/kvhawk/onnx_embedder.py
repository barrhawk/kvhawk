"""Zero-PyTorch ONNX Runtime INT8 CPU Embedder and Dense INT8 Vector Store."""
from __future__ import annotations

import json
import os
import platform
import re
import threading
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_ONNX_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUANT_DTYPE_INT8 = "int8_sym_f16scale"

ONNX_MODEL_PRESETS: dict[str, tuple[str, int]] = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 128),
    "arctic-xs": ("Snowflake/snowflake-arctic-embed-xs", 512),
    "arctic-s": ("Snowflake/snowflake-arctic-embed-s", 512),
    "bge-small": ("Xenova/bge-small-en-v1.5", 512),
}


def resolve_onnx_model_spec(model_id: str | None, max_tokens: int | None = None) -> tuple[str, int]:
    raw = str(model_id or DEFAULT_ONNX_MODEL).strip()
    key = raw.lower()
    if key in ONNX_MODEL_PRESETS:
        repo_id, default_max = ONNX_MODEL_PRESETS[key]
        return repo_id, int(max_tokens) if max_tokens is not None else default_max
    return raw, int(max_tokens) if max_tokens is not None else 128


def _physical_cpu_cores() -> int:
    """Detect physical core count cleanly on Linux & Apple Silicon without halving ARM P-cores."""
    if platform.system() == "Darwin":
        import subprocess

        for sysctl_key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                proc = subprocess.run(
                    ["sysctl", "-n", sysctl_key],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                val = int(proc.stdout.strip())
                if val > 0:
                    return val
            except Exception:
                pass
        return max(1, os.cpu_count() or 4)
    try:
        raw = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        pairs: set[tuple[str, str]] = set()
        phys_id = "0"
        for line in raw.splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                pairs.add((phys_id, line.split(":", 1)[1].strip()))
        if pairs:
            return max(1, len(pairs))
    except OSError:
        pass
    return max(1, (os.cpu_count() or 4) // 2)


def _cpu_flags() -> set[str]:
    try:
        raw = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            if line.lower().startswith("flags") or line.lower().startswith("features"):
                return set(line.split(":", 1)[1].strip().lower().split())
    except OSError:
        pass
    return set()


def _select_onnx_candidates() -> list[str]:
    """Choose best pre-quantized ONNX INT8 model artifact for the host CPU ISA."""
    arch = platform.machine().lower()
    flags = _cpu_flags()
    if arch in ("aarch64", "arm64"):
        return ["onnx/model_qint8_arm64.onnx", "onnx/model_quantized.onnx", "onnx/model_int8.onnx", "onnx/model.onnx"]
    cands: list[str] = []
    if "avx512_vnni" in flags:
        cands.extend(["onnx/model_qint8_avx512_vnni.onnx", "onnx/model_qint8_avx512.onnx"])
    elif "avx512f" in flags:
        cands.append("onnx/model_qint8_avx512.onnx")
    if "avx2" in flags:
        cands.append("onnx/model_quint8_avx2.onnx")
    cands.extend([
        "onnx/model_quantized.onnx",
        "onnx/model_int8.onnx",
        "onnx/model_quint8_avx2.onnx",
        "onnx/model.onnx",
        "model.onnx",
    ])
    seen: set[str] = set()
    return [c for c in cands if not (c in seen or seen.add(c))]


class OnnxInt8Embedder:
    """Zero-PyTorch CPU embedder backed by ONNX Runtime INT8 + Rust `tokenizers`."""

    def __init__(
        self,
        model_id: str | None = None,
        max_tokens: int | None = None,
        num_threads: int | None = None,
        use_coreml: bool = False,
    ):
        resolved_id, resolved_max = resolve_onnx_model_spec(model_id, max_tokens)
        self.model_id = resolved_id
        self.is_hash_test = self.model_id == "hash_int8_test"
        self.max_tokens = max(16, int(resolved_max))
        self.num_threads = int(num_threads) if num_threads is not None else _physical_cpu_cores()
        self.use_coreml = bool(use_coreml)
        self.quant_dtype = QUANT_DTYPE_INT8
        self.vector_dim = 128 if self.is_hash_test else 384
        self.onnx_variant = "hash_int8_test" if self.is_hash_test else "unloaded"
        low_id = self.model_id.lower()
        self.pooling_mode = "cls" if ("bge" in low_id or "arctic" in low_id) else "mean"
        self._lock = threading.Lock()
        self._tok = None
        self._sess = None
        self._input_names: set[str] = set()
        self._active_provider = "CPUExecutionProvider"

    def ensure_loaded(self):
        """Lazily initialize ONNX Runtime INT8 session + Rust tokenizer without torch or transformers."""
        if self.is_hash_test or self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer

            local_root = Path(self.model_id)
            tok_path: Path | None = None
            onnx_path: Path | None = None
            cfg_path: Path | None = None
            selected_name = "local"

            if local_root.is_dir():
                for cand in _select_onnx_candidates():
                    if (local_root / cand).is_file():
                        onnx_path = local_root / cand
                        selected_name = cand
                        break
                if (local_root / "tokenizer.json").is_file():
                    tok_path = local_root / "tokenizer.json"
                if (local_root / "config.json").is_file():
                    cfg_path = local_root / "config.json"
            else:
                from huggingface_hub import hf_hub_download

                tok_path = Path(hf_hub_download(self.model_id, "tokenizer.json"))
                try:
                    cfg_path = Path(hf_hub_download(self.model_id, "config.json"))
                except Exception:
                    cfg_path = None
                for cand in _select_onnx_candidates():
                    try:
                        onnx_path = Path(hf_hub_download(self.model_id, cand))
                        selected_name = cand
                        break
                    except Exception:
                        continue

            if tok_path is None or not tok_path.is_file():
                raise FileNotFoundError(f"Could not resolve tokenizer.json for ONNX model {self.model_id!r}")
            if onnx_path is None or not onnx_path.is_file():
                raise FileNotFoundError(f"Could not resolve ONNX model weights for {self.model_id!r}")

            if cfg_path is not None and cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(cfg.get("hidden_size"), int):
                        self.vector_dim = int(cfg["hidden_size"])
                except Exception:
                    pass

            # Quantize unquantized FP32 ONNX artifacts once locally with zero PyTorch
            if selected_name.endswith("model.onnx"):
                cache_qdir = Path(os.environ.get("KVHAWK_ONNX_CACHE", Path.home() / ".cache" / "kvhawk_onnx_int8"))
                cache_qdir.mkdir(parents=True, exist_ok=True)
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", self.model_id)
                q_out = cache_qdir / f"{safe_name}_quint8.onnx"
                if not q_out.is_file():
                    try:
                        from onnxruntime.quantization import QuantType, quantize_dynamic

                        quantize_dynamic(str(onnx_path), str(q_out), weight_type=QuantType.QUInt8)
                    except Exception:
                        q_out = onnx_path
                if q_out.is_file() and q_out != onnx_path:
                    onnx_path = q_out
                    selected_name = f"{selected_name}->dynamic_quint8"

            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=self.max_tokens)
            pad_id = tok.token_to_id("[PAD]")
            tok.enable_padding(pad_id=int(pad_id) if pad_id is not None else 0, pad_token="[PAD]")

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = max(1, self.num_threads)
            so.inter_op_num_threads = 1
            avail_eps = set(ort.get_available_providers())
            if self.use_coreml and "CoreMLExecutionProvider" in avail_eps:
                providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                self._active_provider = "CoreMLExecutionProvider"
            else:
                providers = ["CPUExecutionProvider"]
                self._active_provider = "CPUExecutionProvider"
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)

            self._tok = tok
            self._sess = sess
            self._input_names = {inp.name for inp in sess.get_inputs()}
            outs = sess.get_outputs()
            if outs and len(outs[0].shape) >= 2 and isinstance(outs[0].shape[-1], int):
                self.vector_dim = int(outs[0].shape[-1])
            self.onnx_variant = selected_name

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.vector_dim), dtype=np.float32)
        for ri, txt in enumerate(texts):
            words = re.findall(r"[a-z0-9_]{2,}", txt.lower())
            grams = list(words)
            for w in words:
                if len(w) >= 4:
                    grams.extend(w[j : j + 3] for j in range(len(w) - 2))
            for g in grams:
                h = zlib.crc32(g.encode("utf-8"))
                idx = h % self.vector_dim
                sign = 1.0 if ((h >> 16) & 1) else -1.0
                mat[ri, idx] += sign
            norm = float(np.linalg.norm(mat[ri]))
            if norm > 0.0:
                mat[ri] /= norm
        return mat

    def encode_texts(self, texts: list[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.vector_dim), dtype=np.float32)
        if self.is_hash_test:
            return self._hash_encode(texts)

        self.ensure_loaded()
        assert self._tok is not None and self._sess is not None

        low_id = self.model_id.lower()
        if is_query and ("bge" in low_id or "arctic" in low_id):
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]

        # Encode with dynamic length-sorted batches (or bucketed shapes when CoreML EP is active)
        self._tok.no_padding()
        raw_encs = self._tok.encode_batch(texts)
        n = len(raw_encs)
        order = sorted(range(n), key=lambda i: len(raw_encs[i].ids)) if n > batch_size else list(range(n))

        pad_id = self._tok.token_to_id("[PAD]")
        pad_val = int(pad_id) if pad_id is not None else 0
        out_mat = np.empty((n, self.vector_dim), dtype=np.float32)

        for s0 in range(0, n, batch_size):
            b_idx = order[s0 : s0 + batch_size]
            b_encs = [raw_encs[i] for i in b_idx]
            max_l = max(1, max(len(e.ids) for e in b_encs))
            if self._active_provider == "CoreMLExecutionProvider":
                for bkt in (32, 64, 128, 256, 512):
                    if max_l <= bkt:
                        max_l = min(self.max_tokens, bkt)
                        break
            bs = len(b_encs)
            ids = np.full((bs, max_l), pad_val, dtype=np.int64)
            mask = np.zeros((bs, max_l), dtype=np.int64)
            tids = np.zeros((bs, max_l), dtype=np.int64) if "token_type_ids" in self._input_names else None
            for r_i, enc in enumerate(b_encs):
                ln = len(enc.ids)
                if ln:
                    ids[r_i, :ln] = enc.ids
                    mask[r_i, :ln] = enc.attention_mask
                    if tids is not None and getattr(enc, "type_ids", None):
                        tids[r_i, :ln] = enc.type_ids
            feed = {"input_ids": ids, "attention_mask": mask}
            if tids is not None:
                feed["token_type_ids"] = tids

            hidden = self._sess.run(None, feed)[0]  # (B, L, D) or already pooled (B, D)
            if hidden.ndim == 2:
                pooled = hidden.astype(np.float32, copy=False)
            elif self.pooling_mode == "cls":
                pooled = hidden[:, 0, :].astype(np.float32, copy=False)
            else:
                m_f = mask[:, :, None].astype(np.float32)
                denom = np.maximum(m_f.sum(axis=1), 1e-6)
                pooled = (hidden.astype(np.float32, copy=False) * m_f).sum(axis=1) / denom

            norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            pooled = pooled / norms
            for r_i, orig_i in enumerate(b_idx):
                out_mat[orig_i] = pooled[r_i]

        return out_mat

    @staticmethod
    def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if vecs.shape[0] == 0:
            return np.zeros((0, vecs.shape[1]), dtype=np.int8), np.zeros((0,), dtype=np.float16)
        max_abs = np.maximum(np.max(np.abs(vecs), axis=1), 1e-6)
        sc = (max_abs / 127.0).astype(np.float16)
        i8 = np.clip(np.round(vecs / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        return i8, sc

    def encode_int8(self, texts: list[str], is_query: bool = False, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        vecs = self.encode_texts(texts, is_query=is_query, batch_size=batch_size)
        return self.quantize_int8(vecs)


class CpuDenseInt8Store:
    """Stores read-only mmap'd base INT8 vectors alongside mutable overlay/patch INT8 vectors."""

    def __init__(self, embedder: OnnxInt8Embedder):
        self.embedder = embedder
        self.dim = int(embedder.vector_dim)
        # Base mmap arrays (read-only zero-copy!)
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8: np.ndarray = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc: np.ndarray = np.zeros((0,), dtype=np.float16)
        # Dynamic overlay / layer / patch rows
        self.ov_bids: list[int] = []
        self.ov_bid_to_row: dict[int, int] = {}
        self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.ov_sc = np.zeros((0,), dtype=np.float16)

    def clear(self):
        self.base_bids = np.zeros((0,), dtype=np.int64)
        self.base_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.base_sc = np.zeros((0,), dtype=np.float16)
        self.ov_bids.clear()
        self.ov_bid_to_row.clear()
        self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.ov_sc = np.zeros((0,), dtype=np.float16)

    def attach_mmap(self, base_bids: np.ndarray, base_i8: np.ndarray, base_sc: np.ndarray):
        self.base_bids = base_bids
        self.base_i8 = base_i8
        self.base_sc = base_sc
        if base_i8.ndim == 2 and base_i8.shape[1] != self.dim:
            self.dim = int(base_i8.shape[1])
            self.embedder.vector_dim = self.dim
            self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)

    def remove_bids(self, bids: Iterable[int]):
        drop = {int(b) for b in bids if int(b) in self.ov_bid_to_row}
        if not drop:
            return
        keep_rows = [i for i, b in enumerate(self.ov_bids) if b not in drop]
        self.ov_bids = [self.ov_bids[i] for i in keep_rows]
        self.ov_bid_to_row = {b: idx for idx, b in enumerate(self.ov_bids)}
        if keep_rows:
            self.ov_i8 = self.ov_i8[keep_rows]
            self.ov_sc = self.ov_sc[keep_rows]
        else:
            self.ov_i8 = np.zeros((0, self.dim), dtype=np.int8)
            self.ov_sc = np.zeros((0,), dtype=np.float16)

    def add_vectors(self, bids: list[int], i8: np.ndarray, sc: np.ndarray, is_base: bool = False):
        if not bids:
            return
        if is_base and len(self.base_bids) == 0:
            self.dim = int(i8.shape[1])
            self.base_bids = np.asarray(bids, dtype=np.int64)
            self.base_i8 = np.ascontiguousarray(i8, dtype=np.int8)
            self.base_sc = np.ascontiguousarray(sc, dtype=np.float16)
            return
        self.remove_bids(bids)
        if i8.shape[1] != self.dim:
            self.dim = int(i8.shape[1])
        start_idx = len(self.ov_bids)
        for off, bid in enumerate(bids):
            self.ov_bid_to_row[int(bid)] = start_idx + off
            self.ov_bids.append(int(bid))
        if self.ov_i8.shape[0] == 0:
            self.ov_i8 = np.ascontiguousarray(i8, dtype=np.int8)
            self.ov_sc = np.ascontiguousarray(sc, dtype=np.float16)
        else:
            self.ov_i8 = np.concatenate([self.ov_i8, i8], axis=0)
            self.ov_sc = np.concatenate([self.ov_sc, sc], axis=0)

    def add_texts(self, bids: list[int], texts: list[str], is_base: bool = False):
        if not bids:
            return
        i8, sc = self.embedder.encode_int8(texts, is_query=False)
        self.add_vectors(bids, i8, sc, is_base=is_base)

    def _score_matrix(
        self,
        qv: np.ndarray,
        bids_arr: np.ndarray | list[int],
        i8_mat: np.ndarray,
        sc_arr: np.ndarray,
        tombstones: set[int],
        allowed_bids: set[int] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = int(i8_mat.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        sims = np.empty((n,), dtype=np.float32)
        chunk = 4096
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            sims[s0:e0] = (i8_mat[s0:e0].astype(np.float32) @ qv) * sc_arr[s0:e0].astype(np.float32)
        bids_np = np.asarray(bids_arr, dtype=np.int64)
        for i, bid in enumerate(bids_np.tolist()):
            if bid in tombstones or (allowed_bids is not None and bid not in allowed_bids):
                sims[i] = -1e9
        return sims, bids_np

    def score(
        self,
        query: str,
        tombstones: set[int],
        top_k: int = 64,
        allowed_bids: set[int] | None = None,
    ) -> list[tuple[float, int]]:
        if len(self.base_bids) == 0 and len(self.ov_bids) == 0:
            return []
        qv = self.embedder.encode_texts([query], is_query=True)[0]
        all_sims: list[np.ndarray] = []
        all_bids: list[np.ndarray] = []
        if len(self.base_bids) > 0:
            s_b, b_b = self._score_matrix(qv, self.base_bids, self.base_i8, self.base_sc, tombstones, allowed_bids)
            all_sims.append(s_b)
            all_bids.append(b_b)
        if len(self.ov_bids) > 0:
            s_o, b_o = self._score_matrix(qv, self.ov_bids, self.ov_i8, self.ov_sc, tombstones, allowed_bids)
            all_sims.append(s_o)
            all_bids.append(b_o)
        sims = all_sims[0] if len(all_sims) == 1 else np.concatenate(all_sims)
        bids = all_bids[0] if len(all_bids) == 1 else np.concatenate(all_bids)
        if sims.size == 0:
            return []
        k = min(max(1, int(top_k)), int(sims.size))
        idx = np.argpartition(sims, -k)[-k:]
        out = [(float(sims[i]), int(bids[i])) for i in idx if sims[i] > -1e8]
        out.sort(key=lambda x: x[0], reverse=True)
        return out
