"""KVHawk System-1 Workspace Controller (Local CPU Lexical / GPU 3-Bit KV + Triton)."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layers import KVLAYER_SCHEMA, LayerRecord, compute_layer_digest, layer_base_bid

BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".pdf", ".bin", ".o", ".a", ".so",
    ".xz", ".gz", ".bz2", ".zip", ".ttf", ".woff", ".woff2", ".pyc", ".bmp", ".ppm",
    ".pbm", ".pgm", ".webp", ".tiff", ".tif", ".exe", ".dll", ".dylib", ".tar",
    ".pt", ".pth", ".safetensors", ".npy", ".npz", ".gguf", ".onnx", ".sqlite", ".db",
}

SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    "node_modules", ".venv", "venv", "dist", "build", ".egg-info",
}

_TOKEN_RE = re.compile(r"0x[0-9a-fA-F]+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]")


class _RegexVocabTokenizer:
    """Fast dependency-free deterministic code tokenizer mapped into Gemma-4's 262K vocab space."""

    bos_token_id = 1
    pad_token_id = 0
    eos_token_id = 2
    vocab_size = 262144

    @staticmethod
    def encode_with_pieces(text: str) -> list[int]:
        ids: list[int] = []
        for m in _TOKEN_RE.finditer(text):
            tok_s = m.group(0)
            # Hash identically across processes via CRC32; split snake/camel subtokens too for strong recall
            ids.append((zlib.crc32(tok_s.encode("utf-8")) % 262130) + 10)
            if "_" in tok_s:
                for sub in tok_s.split("_"):
                    if len(sub) >= 2:
                        ids.append((zlib.crc32(sub.lower().encode("utf-8")) % 262130) + 10)
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.encode_with_pieces(text)


def _has_supported_cuda() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(0)
        return (major, minor) >= (7, 5)
    except Exception:
        return False


def _iter_repo_files(root: Path, max_file_bytes: int = 2 * 1024 * 1024) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    if root.is_file():
        return [(root, root.name)]
    for cur_root, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not d.endswith(".egg-info") and not (Path(cur_root) / d).is_symlink()
        )
        for fn in sorted(filenames):
            p = Path(cur_root) / fn
            if p.is_symlink() or p.suffix.lower() in BINARY_EXTS:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz <= 0 or sz > max_file_bytes:
                continue
            try:
                head = p.read_bytes()[:4096]
            except OSError:
                continue
            if b"\x00" in head:
                continue
            out.append((p, p.relative_to(root).as_posix()))
    return out


def _sanitize_rel_path(rel_path: str) -> str:
    raw = str(rel_path).replace("\\", "/").strip()
    if not raw or raw.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = [p for p in raw.split("/") if p and p != "."]
    if not parts or ":" in parts[0] or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe path traversal: {rel_path!r}")
    return "/".join(parts)


def collect_text_files(
    root: str | Path,
    max_files: int = 3000,
    max_total_bytes: int = 32 * 1024 * 1024,
) -> dict[str, str]:
    """Collect normalized relative-path UTF-8 text files under `root` within size bounds."""
    root_p = Path(root).resolve()
    if not root_p.exists():
        raise FileNotFoundError(f"Directory not found: {root_p}")
    out: dict[str, str] = {}
    total_b = 0
    for fp, rel in _iter_repo_files(root_p):
        if len(out) >= max_files:
            break
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        b_len = len(txt.encode("utf-8", errors="replace"))
        if out and total_b + b_len > max_total_bytes:
            break
        out[rel] = txt
        total_b += b_len
    return out


def _materialize_inline_files(dest_dir: Path, files: dict[str, str]) -> Path:
    shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_raw, content in files.items():
        rel = _sanitize_rel_path(rel_raw)
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(str(content), encoding="utf-8")
    return dest_dir


@dataclass
class BlockMeta:
    block_id: int
    rel_path: str
    line_start: int
    line_end: int
    text: str
    token_ids: list[int]
    tok_set: set[int]
    source: str = "base"


def _chunk_file_lines(
    rel_path: str,
    content: str,
    tok,
    block_size: int,
) -> list[tuple[int, int, str, list[int]]]:
    lines = content.splitlines(keepends=True)
    if not lines:
        return []
    blocks: list[tuple[int, int, str, list[int]]] = []
    cur_lines: list[str] = []
    cur_toks: list[int] = []
    start_ln = 1

    def _emit(l_start: int, l_end: int, raw_lines: list[str], body_t: list[int]):
        raw_txt = "".join(raw_lines)
        hdr = f"/* === FILE: {rel_path}:{l_start}-{l_end} === */\n"
        hdr_t = tok.encode(hdr, add_special_tokens=False)[: max(4, block_size // 4)]
        pay_cap = max(8, block_size - len(hdr_t))
        seq = (hdr_t + body_t[:pay_cap])[:block_size]
        blocks.append((l_start, l_end, f"{hdr}{raw_txt}", seq))

    cur_ln = 1
    for ln in lines:
        lt = tok.encode(ln, add_special_tokens=False)
        if not lt:
            lt = tok.encode(ln.strip() or " ", add_special_tokens=False)
        if len(lt) > block_size - 8:
            # Long single line: flush accumulated block then slice long line safely
            if cur_lines:
                _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
                cur_lines = []
                cur_toks = []
            step = max(8, block_size - 16)
            for s0 in range(0, len(lt), step):
                sub_t = lt[s0 : s0 + step]
                _emit(cur_ln, cur_ln, [ln[:4000]], sub_t)
            start_ln = cur_ln + 1
            cur_ln += 1
            continue

        if cur_lines and (len(cur_toks) + len(lt) > (block_size - max(8, block_size // 5))):
            _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
            cur_lines = [ln]
            cur_toks = list(lt)
            start_ln = cur_ln
        else:
            cur_lines.append(ln)
            cur_toks.extend(lt)
        cur_ln += 1

    if cur_lines:
        _emit(start_ln, cur_ln - 1, cur_lines, cur_toks)
    return blocks


def _format_context_packet(query: str, hits: list[dict], brief_text: str | None = None) -> str:
    parts = [f"<kvhawk_context query={query!r} n_hits={len(hits)}>"]
    if brief_text:
        parts.append(f"<system1_synthesis>\n{brief_text.strip()}\n</system1_synthesis>")
    for h in hits:
        parts.append(
            f"<span rank={h['rank']} block_id={h['block_id']} file={h['rel_path']!r} "
            f"lines='{h['line_start']}-{h['line_end']}' score={h['score']}>\n"
            f"{h['text'].rstrip()}\n</span>"
        )
    parts.append("</kvhawk_context>")
    return "\n".join(parts)


def _format_selector_packet(
    query: str,
    hits: list[dict],
    candidate_pool: int,
    deps: list[str] | None = None,
) -> str:
    """Format JSON-selected verbatim spans with sanitized dependency pointers and zero System-1 prose."""
    parts = [f"<kvhawk_selected_context query={query!r} candidate_pool={candidate_pool} n_selected={len(hits)}>"]
    if deps:
        parts.append("<dependency_pointers>")
        parts.extend(deps)
        parts.append("</dependency_pointers>")
    for h in hits:
        parts.append(
            f"<span rank={h['rank']} block_id={h['block_id']} file={h['rel_path']!r} "
            f"lines='{h['line_start']}-{h['line_end']}' score={h['score']}>\n"
            f"{h['text'].rstrip()}\n</span>"
        )
    parts.append("</kvhawk_selected_context>")
    return "\n".join(parts)


class _CpuDenseInt8Index:
    """CPU-only INT8 quantized dense encoder (zero GPU calls) for hybrid RRF retrieval."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = str(model_name or "BAAI/bge-small-en-v1.5")
        self._is_hash_test = self.model_name == "hash_int8_test"
        self._tok = None
        self._model = None
        self.dim = 128 if self._is_hash_test else 384
        self.bids: list[int] = []
        self.bid_to_row: dict[int, int] = {}
        self.d_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.d_sc = np.zeros((0,), dtype=np.float16)

    def clear(self):
        self.bids.clear()
        self.bid_to_row.clear()
        self.d_i8 = np.zeros((0, self.dim), dtype=np.int8)
        self.d_sc = np.zeros((0,), dtype=np.float16)

    def ensure_loaded(self):
        if self._is_hash_test or self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(torch.device("cpu")).eval()
        for param in self._model.parameters():
            param.requires_grad_(False)
        self.dim = int(getattr(self._model.config, "hidden_size", self.dim))
        if self.d_i8.shape[0] == 0 and self.d_i8.shape[1] != self.dim:
            self.d_i8 = np.zeros((0, self.dim), dtype=np.int8)

    def _encode_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._is_hash_test:
            mat = np.zeros((len(texts), self.dim), dtype=np.float32)
            for ri, txt in enumerate(texts):
                words = re.findall(r"[a-z0-9_]{2,}", txt.lower())
                grams = list(words)
                for w in words:
                    if len(w) >= 4:
                        grams.extend(w[j : j + 3] for j in range(len(w) - 2))
                for g in grams:
                    h = zlib.crc32(g.encode("utf-8"))
                    idx = h % self.dim
                    sign = 1.0 if ((h >> 16) & 1) else -1.0
                    mat[ri, idx] += sign
                norm = float(np.linalg.norm(mat[ri]))
                if norm > 0.0:
                    mat[ri] /= norm
            return mat

        import torch

        self.ensure_loaded()
        assert self._tok is not None and self._model is not None
        if is_query and "bge" in self.model_name.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        outs = []
        bs = 32
        with torch.no_grad():
            for s0 in range(0, len(texts), bs):
                batch = texts[s0 : s0 + bs]
                enc = self._tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
                res = self._model(**enc)
                if "bge" in self.model_name.lower():
                    pooled = res.last_hidden_state[:, 0, :]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).to(res.last_hidden_state.dtype)
                    pooled = (res.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                outs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def remove_bids(self, bids: list[int]):
        drop = {int(b) for b in bids if int(b) in self.bid_to_row}
        if not drop:
            return
        keep_rows = [i for i, b in enumerate(self.bids) if b not in drop]
        self.bids = [self.bids[i] for i in keep_rows]
        self.bid_to_row = {b: idx for idx, b in enumerate(self.bids)}
        if keep_rows:
            self.d_i8 = self.d_i8[keep_rows]
            self.d_sc = self.d_sc[keep_rows]
        else:
            self.d_i8 = np.zeros((0, self.dim), dtype=np.int8)
            self.d_sc = np.zeros((0,), dtype=np.float16)

    def add_blocks(self, blocks: list[BlockMeta]):
        if not blocks:
            return
        self.remove_bids([bm.block_id for bm in blocks])
        vecs = self._encode_texts([bm.text for bm in blocks], is_query=False)
        max_abs = np.maximum(np.max(np.abs(vecs), axis=1), 1e-6)
        sc = (max_abs / 127.0).astype(np.float16)
        i8 = np.clip(np.round(vecs / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        start_idx = len(self.bids)
        for off, bm in enumerate(blocks):
            self.bid_to_row[int(bm.block_id)] = start_idx + off
            self.bids.append(int(bm.block_id))
        if self.d_i8.shape[0] == 0:
            self.d_i8 = i8
            self.d_sc = sc
        else:
            self.d_i8 = np.concatenate([self.d_i8, i8], axis=0)
            self.d_sc = np.concatenate([self.d_sc, sc], axis=0)

    def score(self, query: str, tombstones: set[int], top_k: int = 64) -> list[tuple[float, int]]:
        if not self.bids:
            return []
        qv = self._encode_texts([query], is_query=True)[0]
        sims = (self.d_i8.astype(np.float32) * self.d_sc.astype(np.float32)[:, None]) @ qv
        for i, bid in enumerate(self.bids):
            if bid in tombstones:
                sims[i] = -1e9
        k = min(max(1, int(top_k)), len(self.bids))
        idx = np.argpartition(sims, -k)[-k:]
        out = [(float(sims[i]), int(self.bids[i])) for i in idx if sims[i] > -1e8]
        out.sort(key=lambda x: x[0], reverse=True)
        return out


class KVHawkWorkspace:
    """Thread-safe local System-1 workspace supporting CPU lexical/hybrid_cpu and full 3-bit KV + Triton GPU modes."""

    def __init__(
        self,
        repo_path: str | Path | None = None,
        mode: str = "auto",
        model_dir: str | Path | None = None,
        router_ckpt: str | Path | None = None,
        shard_dir: str | Path | None = None,
        max_blocks: int = 50000,
        dense_model: str | None = None,
    ):
        self._lock = threading.RLock()
        req_mode = (mode or "auto").lower()
        if req_mode == "auto":
            self.mode = "gpu" if (_has_supported_cuda() and model_dir is not None) else "lexical"
        elif req_mode in ("lexical", "hybrid_cpu", "gpu", "mock_triton"):
            self.mode = req_mode
        else:
            raise ValueError(f"Unsupported mode={mode!r}; expected auto, lexical, hybrid_cpu, gpu, or mock_triton.")

        self.model_dir = str(model_dir) if model_dir else None
        self.router_ckpt = str(router_ckpt) if router_ckpt else None
        self.dense_model = dense_model or ("BAAI/bge-small-en-v1.5" if self.mode == "hybrid_cpu" else None)
        self._owns_shard_dir = shard_dir is None
        self._shard_root = Path(shard_dir) if shard_dir else Path(tempfile.mkdtemp(prefix="kvhawk_ws_"))
        self._temp_dirs: list[Path] = []

        self.repo_path: Path | None = None
        self.device_str = "cpu"
        self.tok = _RegexVocabTokenizer()
        self.block_size = 511

        self.blocks: dict[int, BlockMeta] = {}
        self.file_to_bids: dict[str, list[int]] = {}
        self.tombstones: set[int] = set()
        self.n_base_blocks = 0
        self.next_bid = 0

        # Lexical / CPU hybrid index structures
        self._lex_tlb = None
        self._lex_overlay: dict[int, BlockMeta] = {}
        self._lex_mounts: dict[str, list[int]] = {}
        self._layer_stack: list[LayerRecord] = []
        self._max_idf_fallback = 12.0
        self._cpu_dense: _CpuDenseInt8Index | None = (
            _CpuDenseInt8Index(self.dense_model or "BAAI/bge-small-en-v1.5") if self.mode == "hybrid_cpu" else None
        )

        # GPU / mock_triton mode runtime handles (lazy-loaded only when needed)
        self._rt_loaded = False
        self._model = None
        self._bos_id = 1
        self._eos_ids: set[int] = {1}
        self._nope_mask = None
        self._router = None
        self._rot_emb = None
        self._store = None
        self._cache = None
        self._overlay = None
        self._hdr_ids: list[int] = [1]
        self._c_post = "\n"

        if repo_path is not None:
            self.index_repo(repo_path, max_blocks=max_blocks)

    def _ensure_kv_runtime(self):
        if self._rt_loaded:
            return
        import torch
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig

        import gemma4_turboquant_paging_pt as TQ
        import hawk1b_engine as H1B
        import stage2_nope_kv_router as S2
        import triton_turboquant_attn as TTQ

        if self.mode == "mock_triton":
            self.device_str = "cpu"
            cfg = Gemma4TextConfig(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=10,
                num_kv_shared_layers=5,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_global_key_value_heads=1,
                head_dim=32,
                global_head_dim=64,
                hidden_size_per_layer_input=32,
                sliding_window=64,
                max_position_embeddings=1024,
                layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
                attention_k_eq_v=True,
            )
            self._model = Gemma4ForCausalLM(cfg).eval()

            class _ByteTok:
                bos_token_id = 1
                pad_token_id = 0
                vocab_size = 256

                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return [min(255, b + 16) for b in text.encode("utf-8", errors="replace")]

                def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                    bs = bytearray(max(0, min(255, int(t) - 16)) for t in ids if int(t) >= 16)
                    return bs.decode("utf-8", errors="replace")

            self.tok = _ByteTok()
            self._bos_id = 1
            self._eos_ids = {1}
            self.block_size = 48
            self._nope_mask = H1B.get_global_nope_mask(self._model)
            self._router = S2.NativeL14MultiVectorRouter(
                hidden_dim=128, nope_dim=int(self._nope_mask.sum().item()),
                mlp_dim=64, pool_dim=32, embed_dim=16, n_doc_slots=4, n_query_slots=2,
            ).eval()
            self._rot_emb = TQ.FastRandomOrthogonal(self._router.embed_dim, seed=2026, device=torch.device("cpu"))
            self._cache = TTQ.PreallocTurboQuantKVCache(self._model, k_mse_bits=2, v_mse_bits=3, max_seq_len=512)
            self._cache.max_seq_len = 512
        else:
            dev = torch.device("cuda:0" if _has_supported_cuda() else "cpu")
            self.device_str = str(dev)
            if self.model_dir:
                os.environ["E2B_MODEL_DIR"] = self.model_dir
            import worker_stage2_nope_router as W

            self._model, self.tok, self._bos_id, self._eos_ids, self._nope_mask = W.load_frozen_e2b(dev)
            self.block_size = 511
            ckpt_p = Path(self.router_ckpt) if self.router_ckpt else (
                Path(__file__).resolve().parents[2] / "checkpoints" / "stage2_v4_code_router_e2b.pt"
            )
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            rcfg = ckpt["config"]
            self._router = S2.NativeL14MultiVectorRouter(
                hidden_dim=int(rcfg["hidden_dim"]),
                nope_dim=int(rcfg["nope_dim"]),
                mlp_dim=int(rcfg.get("mlp_dim", 512)),
                pool_dim=int(rcfg["pool_dim"]),
                embed_dim=int(rcfg["embed_dim"]),
                n_doc_slots=int(rcfg["n_doc_slots"]),
                n_query_slots=int(rcfg["n_query_slots"]),
            ).to(dev).eval()
            self._router.load_state_dict(ckpt["state_dict_fp32"], strict=True)
            self._rot_emb = TQ.FastRandomOrthogonal(self._router.embed_dim, seed=2026, device=dev)
            self._cache = TTQ.PreallocTurboQuantKVCache(self._model, k_mse_bits=2, v_mse_bits=3, max_seq_len=36864)
            self._cache.max_seq_len = 36864

        self._rt_loaded = True

    @property
    def _is_cpu_mode(self) -> bool:
        return self.mode in ("lexical", "hybrid_cpu")

    def _reset_store(self):
        if self._store is not None:
            self._store.close()
            self._store = None
        if self._shard_root.exists():
            shutil.rmtree(self._shard_root, ignore_errors=True)
        self._shard_root.mkdir(parents=True, exist_ok=True)
        for td in self._temp_dirs:
            shutil.rmtree(td, ignore_errors=True)
        self._temp_dirs.clear()
        self.blocks.clear()
        self.file_to_bids.clear()
        self.tombstones.clear()
        self._lex_tlb = None
        self._lex_overlay.clear()
        self._lex_mounts.clear()
        self._layer_stack.clear()
        if self._cpu_dense is not None:
            self._cpu_dense.clear()
        self._overlay = None
        self.n_base_blocks = 0
        self.next_bid = 0

    def warmup(self) -> dict:
        with self._lock:
            if not self._is_cpu_mode:
                self._ensure_kv_runtime()
            elif self._cpu_dense is not None:
                self._cpu_dense.ensure_loaded()
            return self.stats()

    def index_files(self, files: dict[str, str], repo_label: str = "<remote>", max_blocks: int = 50000) -> dict:
        if not isinstance(files, dict):
            raise ValueError("index_files requires a mapping of relative paths to text content.")
        stage_dir = Path(tempfile.mkdtemp(prefix="kvhawk_remote_repo_"))
        try:
            _materialize_inline_files(stage_dir, files)
            with self._lock:
                st = self.index_repo(stage_dir, max_blocks=max_blocks)
                self._temp_dirs.append(stage_dir)
                st["repo_label"] = str(repo_label)
                return st
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    def index_repo(self, repo_path: str | Path, max_blocks: int = 50000) -> dict:
        with self._lock:
            t0 = time.perf_counter()
            root = Path(repo_path).resolve()
            if not root.exists():
                raise FileNotFoundError(f"Repository path not found: {root}")
            self._reset_store()
            self.repo_path = root

            if self.mode in ("gpu", "mock_triton"):
                self._ensure_kv_runtime()

            raw_blocks: list[BlockMeta] = []
            files = _iter_repo_files(root)
            for fp, rel in files:
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for ls, le, btxt, btoks in _chunk_file_lines(rel, txt, self.tok, self.block_size):
                    bid = len(raw_blocks)
                    bm = BlockMeta(
                        block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks), source="base",
                    )
                    raw_blocks.append(bm)
                    self.blocks[bid] = bm
                    self.file_to_bids.setdefault(rel, []).append(bid)
                    if len(raw_blocks) >= max_blocks:
                        break
                if len(raw_blocks) >= max_blocks:
                    break

            self.n_base_blocks = len(raw_blocks)
            self.next_bid = self.n_base_blocks

            if self._is_cpu_mode:
                import hawk1b_engine as H1B

                n_rows = max(1, self.n_base_blocks)
                arr = np.zeros((n_rows, self.block_size), dtype=np.uint32)
                for i, bm in enumerate(raw_blocks):
                    t_slice = bm.token_ids[: self.block_size]
                    if t_slice:
                        arr[i, : len(t_slice)] = np.asarray(t_slice, dtype=np.uint32)
                self._lex_tlb = H1B.NativeGemmaTokenTLB(arr, vocab_size=262144, top_rare_per_block=64)
                self._max_idf_fallback = float(max(8.0, math.log((n_rows + 0.5) / 1.5 + 1.0)))
                if self._cpu_dense is not None:
                    self._cpu_dense.add_blocks(raw_blocks)
            else:
                self._build_kv_index(raw_blocks)

            el_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st = self.stats()
            st["index_ms"] = el_ms
            return st

    def _build_kv_index(self, raw_blocks: list[BlockMeta]):
        import torch

        import hawk1b_engine as H1B
        import stage2_nope_kv_router as S2
        import stage25_flat_nvme_kv as S25

        dev = torch.device(self.device_str)
        model = self._model
        assert model is not None and self._cache is not None and self._router is not None

        self._store = S25.FlatNVMeKVShardStore(self._shard_root, self._cache.codecs, k_archive_bits=3)

        # Archive prompt header slot -1
        hdr_body = "Answer concisely using the code archive below.\n--- ARCHIVE ---\n"
        if hasattr(self.tok, "apply_chat_template"):
            try:
                close_txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": "Q_HERE"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                close_txt = self.tok.apply_chat_template(
                    [{"role": "user", "content": "Q_HERE"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            c_pre, self._c_post = close_txt.split("Q_HERE", 1)
            hdr_txt = f"{c_pre}{hdr_body}"
        else:
            hdr_txt = hdr_body
            self._c_post = "\nAnswer:\n"
        hdr_ids = self.tok.encode(hdr_txt, add_special_tokens=False)[: max(4, self.block_size - 4)]
        if not hdr_ids or hdr_ids[0] != self._bos_id:
            hdr_ids = [self._bos_id] + hdr_ids
        self._hdr_ids = hdr_ids
        h_tens = torch.tensor([hdr_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            hf = S2.extract_batched_l14_features(model, h_tens, torch.ones_like(h_tens), self._nope_mask, return_kv=True)
        self._store.archive_single(-1, hf["kv_global_pre"], row_idx=0, valid_len=len(hdr_ids), start_idx=0)

        N = len(raw_blocks)
        pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
        bs = 16 if dev.type == "cuda" else 8
        d_vecs_list: list[torch.Tensor] = []
        tok_arr = np.zeros((max(1, N), self.block_size), dtype=np.uint32)

        with torch.no_grad():
            for s0 in range(0, N, bs):
                e0 = min(N, s0 + bs)
                chunk = raw_blocks[s0:e0]
                seqs = [[self._bos_id] + bm.token_ids[: self.block_size] for bm in chunk]
                lens = [len(sq) for sq in seqs]
                s_max = max(lens)
                b_ids = torch.full((len(chunk), s_max), pad_id, dtype=torch.long, device=dev)
                b_mask = torch.zeros((len(chunk), s_max), dtype=torch.long, device=dev)
                for r_i, (bm, sq, lx) in enumerate(zip(chunk, seqs, lens)):
                    b_ids[r_i, :lx] = torch.tensor(sq, dtype=torch.long, device=dev)
                    b_mask[r_i, :lx] = 1
                    tok_arr[bm.block_id, : len(bm.token_ids[: self.block_size])] = np.asarray(
                        bm.token_ids[: self.block_size], dtype=np.uint32
                    )
                feats = S2.extract_batched_l14_features(model, b_ids, b_mask, self._nope_mask, return_kv=True)
                dv = self._router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
                d_vecs_list.append(dv)
                self._store.archive_batch(
                    [bm.block_id for bm in chunk], feats["kv_global_pre"], lens,
                    start_indices=[1 if l > 1 else 0 for l in lens],
                )

        if d_vecs_list:
            d_vecs = torch.cat(d_vecs_list, dim=0)
        else:
            d_vecs = torch.zeros((1, self._router.n_doc_slots, self._router.embed_dim), device=dev)
        d_u8 = S2.quantize_router_1bit(d_vecs, self._rot_emb)
        d_i8, d_sc = S2.quantize_router_int8(d_vecs)
        d_means = self._rot_emb.forward(d_vecs).mean(dim=1).to(torch.float16)
        if N > 32768:
            n_lists = min(64, max(1, N // 4))
            ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, d_means, n_lists=n_lists, n_iters=4, sample_n=N)
            n_probe = min(16, n_lists)
        else:
            ivf = None
            n_probe = 1
        tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=int(getattr(self.tok, "vocab_size", 262144)), top_rare_per_block=64)
        cascade = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, self._rot_emb, bm25_tlb=tlb, ivf_index=ivf, n_probe=n_probe)
        self._overlay = S25.DynamicKVRepoOverlay(cascade, self._store, next_block_id=max(N, 1))
        if N == 0:
            self._overlay.tombstone([0])

    def _hit_dict(self, rank: int, bid: int, score: float) -> dict:
        bm = self.blocks[int(bid)]
        return {
            "rank": rank,
            "block_id": int(bid),
            "rel_path": bm.rel_path,
            "line_start": bm.line_start,
            "line_end": bm.line_end,
            "score": round(float(score), 4),
            "source": bm.source,
            "text": bm.text,
        }

    def locate(self, query: str, top_k: int = 8) -> dict:
        with self._lock:
            t_req0 = time.perf_counter()
            if not self.blocks:
                return {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": 0.0,
                    "server_total_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "hits": [],
                    "tombstoned_skipped": len(self.tombstones),
                }
            tk = max(1, int(top_k))
            if self._is_cpu_mode:
                t0 = time.perf_counter()
                q_ids = self.tok.encode(query, add_special_tokens=False)
                q_set = set(int(x) for x in q_ids)
                candidates: list[tuple[float, int]] = []
                if self._lex_tlb is not None and self.n_base_blocks > 0:
                    scores, _ = self._lex_tlb.score_query_ids(q_ids)
                    for tb in self.tombstones:
                        if 0 <= tb < self.n_base_blocks:
                            scores[tb] = -1e9
                    pool_k = min(max(64, tk * 8) if self.mode == "hybrid_cpu" else tk, self.n_base_blocks)
                    idx_b = np.argpartition(scores, -pool_k)[-pool_k:]
                    for bi in idx_b:
                        if scores[bi] > -1e8:
                            candidates.append((float(scores[bi]), int(bi)))

                if self._lex_overlay:
                    q_idfs = []
                    for tid in q_set:
                        if (
                            self._lex_tlb is not None
                            and 0 <= tid < self._lex_tlb.vocab_size
                            and self._lex_tlb.offsets[tid + 1] > self._lex_tlb.offsets[tid]
                        ):
                            q_idfs.append((tid, float(self._lex_tlb.idf[tid])))
                        else:
                            q_idfs.append((tid, self._max_idf_fallback))
                    for bid, bm in self._lex_overlay.items():
                        if bid in self.tombstones:
                            continue
                        sc = sum(idf_v for tid, idf_v in q_idfs if tid in bm.tok_set)
                        candidates.append((float(sc), int(bid)))

                candidates.sort(key=lambda x: x[0], reverse=True)
                if self.mode == "hybrid_cpu" and self._cpu_dense is not None:
                    pool_n = max(64, tk * 8)
                    lex_pos = [(sc, bid) for sc, bid in candidates if sc > 0.0][:pool_n]
                    dense_ranked = self._cpu_dense.score(query, self.tombstones, top_k=pool_n)
                    rrf_scores: dict[int, float] = {}
                    top_lex = lex_pos[0][0] if lex_pos else 0.0
                    w_lex = 1.0 if top_lex >= 8.0 else 0.35
                    for r_i, (_, bid) in enumerate(lex_pos):
                        rrf_scores[bid] = rrf_scores.get(bid, 0.0) + w_lex / (60.0 + float(r_i))
                    for r_i, (d_sc, bid) in enumerate(dense_ranked):
                        rrf_scores[bid] = rrf_scores.get(bid, 0.0) + 1.0 / (60.0 + float(r_i)) + 1e-5 * float(d_sc)
                    fused = sorted(((sc, bid) for bid, sc in rrf_scores.items() if bid not in self.tombstones), reverse=True)
                    top = fused[:tk]
                else:
                    top = candidates[:tk]

                search_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hits = [self._hit_dict(i + 1, bid, sc) for i, (sc, bid) in enumerate(top)]
                srv_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
                return {
                    "query": query,
                    "mode": self.mode,
                    "search_ms": search_ms,
                    "server_total_ms": srv_ms,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "tombstoned_skipped": len(self.tombstones),
                    "hits": hits,
                }

            import torch
            import stage2_nope_kv_router as S2

            assert self._overlay is not None
            dev = torch.device(self.device_str)
            q_toks = self.tok.encode(query, add_special_tokens=False)[:63]
            q_ids = torch.tensor([[self._bos_id] + q_toks], dtype=torch.long, device=dev)
            with torch.no_grad():
                qf = S2.extract_batched_l14_features(self._model, q_ids, torch.ones_like(q_ids), self._nope_mask, return_kv=False)
                qv = self._router.encode_query(qf["h_mid"], qf["k_nope"], qf["valid_mask"])[0]
            bids, st = self._overlay.search(qv, q_tok_ids=q_toks, k_coarse=max(512, tk * 16), top_k=tk, use_rrf=True)
            valid_bids = [b for b in bids if b in self.blocks and b not in self.tombstones]
            hits = [self._hit_dict(i + 1, bid, 1.0 / (1.0 + i)) for i, bid in enumerate(valid_bids)]
            return {
                "query": query,
                "mode": self.mode,
                "search_ms": st["total_ms"],
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "gpu_ttft_ms": 0.0,
                "gpu_decode_ms": 0.0,
                "tombstoned_skipped": len(self.tombstones),
                "hits": hits,
            }

    def brief(self, query: str, page_blocks: int = 8, max_new_tokens: int = 128) -> dict:
        with self._lock:
            t_req0 = time.perf_counter()
            loc = self.locate(query, top_k=page_blocks)
            hits = loc["hits"]
            if self._is_cpu_mode or not hits:
                pkt = _format_context_packet(query, hits)
                return {
                    "query": query,
                    "mode": self.mode,
                    "synthesis_mode": "verbatim_extract_cpu",
                    "search_ms": loc["search_ms"],
                    "disk_read_ms": 0.0,
                    "page_in_ms": 0.0,
                    "gen_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "paged_tokens": sum(len(self.blocks[h["block_id"]].token_ids) for h in hits),
                    "brief": "",
                    "hits": hits,
                    "context_packet": pkt,
                }

            import torch
            import triton_turboquant_attn as TTQ

            assert self._store is not None and self._cache is not None
            dev = torch.device(self.device_str)
            hit_bids = [int(h["block_id"]) for h in hits]
            p_info = self._store.page_in_blocks_to_triton_cache(self._model, [-1] + hit_bids, self._cache)
            q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {query}\nConcise grounded answer:{self._c_post}"
            q_toks = self.tok.encode(q_suf, add_special_tokens=False)
            max_pos = int(getattr(self._model.config.get_text_config(), "max_position_embeddings", 32768))
            avail = max(8, max_pos - int(self._cache.seq_len) - int(max_new_tokens) - 4)
            q_suf_ids = torch.tensor([q_toks[:avail]], dtype=torch.long, device=dev)

            tg0 = time.perf_counter()
            res = TTQ.generate_from_cache_triton(
                self._model, self._cache, q_suf_ids,
                max_new_tokens=max(1, int(max_new_tokens)),
                eos_ids=self._eos_ids,
                chunk_size=512,
                use_bf16_dot=(dev.type == "cuda"),
            )
            gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
            disk_read_ms = round(float(p_info["disk_read_ms"]), 3)
            page_in_ms = round(float(p_info["page_in_ms"]), 2)
            q_pref_ms = float(res.get("query_prefill_s", 0.0)) * 1000.0
            first_upper_ms = float(res.get("first_tok_upper_ms", 0.0))
            gpu_ttft_ms = round(float(loc["search_ms"]) + disk_read_ms + page_in_ms + q_pref_ms + first_upper_ms, 2)
            gpu_decode_ms = round(float(res.get("decode_s", 0.0)) * 1000.0, 2)
            brief_txt = self.tok.decode(res["generated_ids"], skip_special_tokens=True).strip()
            pkt = _format_context_packet(query, hits, brief_text=brief_txt)
            return {
                "query": query,
                "mode": self.mode,
                "synthesis_mode": "3bit_pre_rope_triton_kv",
                "search_ms": loc["search_ms"],
                "disk_read_ms": disk_read_ms,
                "page_in_ms": page_in_ms,
                "gen_ms": gen_ms,
                "gpu_ttft_ms": gpu_ttft_ms,
                "gpu_decode_ms": gpu_decode_ms,
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "paged_tokens": int(p_info["paged_tokens"]),
                "brief": brief_txt,
                "hits": hits,
                "context_packet": pkt,
            }

    def select_blocks(
        self,
        query: str,
        candidate_blocks: int = 48,
        max_selected: int = 6,
        max_new_tokens: int = 48,
    ) -> dict:
        """Page candidate windows into 3-bit Pre-RoPE KV memory and run JSON index tournament -> verbatim spans."""
        with self._lock:
            t_req0 = time.perf_counter()
            max_tok = max(1, min(48, int(max_new_tokens)))
            max_sel = max(1, int(max_selected))
            cand_k = max(max_sel, int(candidate_blocks))
            loc = self.locate(query, top_k=cand_k)
            cand_all = loc["hits"]

            if self._is_cpu_mode or not cand_all:
                sel_hits = [
                    self._hit_dict(i + 1, int(h["block_id"]), float(h["score"]))
                    for i, h in enumerate(cand_all[:max_sel])
                ]
                pkt = _format_selector_packet(query, sel_hits, len(cand_all), deps=[])
                return {
                    "query": query,
                    "mode": self.mode,
                    "synthesis_mode": "verbatim_select_cpu",
                    "max_new_tokens": max_tok,
                    "candidate_blocks": len(cand_all),
                    "selected_blocks": len(sel_hits),
                    "selector_parsed_bids": [],
                    "dependencies": [],
                    "search_ms": loc["search_ms"],
                    "disk_read_ms": 0.0,
                    "page_in_ms": 0.0,
                    "gpu_ttft_ms": 0.0,
                    "gpu_decode_ms": 0.0,
                    "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "paged_tokens": sum(len(self.blocks[int(h["block_id"])].token_ids) for h in sel_hits),
                    "hits": sel_hits,
                    "context_packet": pkt,
                }

            import torch
            import triton_turboquant_attn as TTQ

            assert self._store is not None and self._cache is not None
            dev = torch.device(self.device_str)
            cap_vals = list(getattr(self._cache, "cap", {}).values())
            cache_cap = int(min(cap_vals)) if cap_vals else int(getattr(self._cache, "max_seq_len", 512))
            max_pos = int(getattr(self._model.config.get_text_config(), "max_position_embeddings", cache_cap))
            seq_budget = min(cache_cap, max_pos)

            cand_hits = list(cand_all[:cand_k])
            cand_bids = [int(h["block_id"]) for h in cand_hits]
            cand_rel_paths = {h["rel_path"] for h in cand_hits}
            valid_dep_names = cand_rel_paths | {Path(rp).name for rp in cand_rel_paths}

            sel_eos = set(self._eos_ids)
            for brace_s in ("}", "]}", '"}', '"]}', "}\n"):
                b_ids = self.tok.encode(brace_s, add_special_tokens=False)
                if len(b_ids) == 1:
                    sel_eos.add(int(b_ids[0]))

            windows: list[list[dict]] = []
            cur_w: list[dict] = []
            cur_tok = len(self._hdr_ids)
            for h in cand_hits:
                blen = len(self.blocks[int(h["block_id"])].token_ids)
                est_tail = (len(cur_w) + 1) * 9 + 160
                if cur_w and (len(cur_w) >= 12 or cur_tok + blen + est_tail > seq_budget - 16):
                    windows.append(cur_w)
                    cur_w = []
                    cur_tok = len(self._hdr_ids)
                cur_w.append(h)
                cur_tok += blen
            if cur_w:
                windows.append(cur_w)

            rem_tok = max_tok
            total_disk_read_ms = 0.0
            total_page_in_ms = 0.0
            total_q_pref_ms = 0.0
            total_first_upper_ms = 0.0
            total_decode_ms = 0.0
            total_paged_tokens = 0
            parsed_bids: list[int] = []
            raw_deps: list[Any] = []

            for wi, win_hits in enumerate(windows):
                if rem_tok <= 0:
                    break
                left_after = len(windows) - 1 - wi
                win_cap = max(1, min(20, rem_tok - left_after * 3))
                win_bids = [int(h["block_id"]) for h in win_hits]
                p_info = self._store.page_in_blocks_to_triton_cache(self._model, [-1] + win_bids, self._cache)

                wmap = "\n".join(f"{i}:{Path(h['rel_path']).name}" for i, h in enumerate(win_hits))
                sel_suf = (
                    f"\n--- END ARCHIVE ---\n"
                    f"Archive files (id:name):\n{wmap}\n\n"
                    f"Task: {query}\n"
                    f"List up to 2 ids above whose code directly defines the requested symbol, value, or dependency chain (use [] if none match), plus optional name->name edges.\n"
                    f"Reply ONLY JSON: {{\"i\":[0],\"d\":[\"a->b\"]}}{self._c_post}"
                    f"{{\"i\":["
                )
                q_toks = self.tok.encode(sel_suf, add_special_tokens=False)
                avail = max(8, seq_budget - int(self._cache.seq_len) - win_cap - 4)
                q_suf_ids = torch.tensor([q_toks[-avail:]], dtype=torch.long, device=dev)

                res = TTQ.generate_from_cache_triton(
                    self._model, self._cache, q_suf_ids,
                    max_new_tokens=win_cap,
                    eos_ids=sel_eos,
                    chunk_size=512,
                    use_bf16_dot=(dev.type == "cuda"),
                )
                rem_tok -= len(res["generated_ids"])
                total_disk_read_ms += float(p_info["disk_read_ms"])
                total_page_in_ms += float(p_info["page_in_ms"])
                total_q_pref_ms += float(res.get("query_prefill_s", 0.0)) * 1000.0
                total_first_upper_ms += float(res.get("first_tok_upper_ms", 0.0))
                total_decode_ms += float(res.get("decode_s", 0.0)) * 1000.0
                total_paged_tokens += int(p_info["paged_tokens"])

                raw_gen = self.tok.decode(res["generated_ids"], skip_special_tokens=True)
                raw_json = '{"i":[' + raw_gen
                win_idxs: list[int] = []
                try:
                    obj, _ = json.JSONDecoder().raw_decode(raw_json)
                    if isinstance(obj, dict):
                        for x in obj.get("i", []):
                            if isinstance(x, int) and 0 <= x < len(win_hits) and x not in win_idxs:
                                win_idxs.append(int(x))
                        if isinstance(obj.get("d"), list):
                            raw_deps.extend(obj.get("d", []))
                except json.JSONDecodeError:
                    idx_region = raw_json.split('"d"')[0].split("}")[0]
                    for m_str in re.findall(r"\d+", idx_region):
                        val = int(m_str)
                        if 0 <= val < len(win_hits) and val not in win_idxs:
                            win_idxs.append(val)

                win_limit = 3 if wi == 0 else 2
                for idx_i in win_idxs[:win_limit]:
                    bid = int(win_hits[idx_i]["block_id"])
                    if bid not in parsed_bids:
                        parsed_bids.append(bid)

            selector_parsed = list(parsed_bids[:max_sel])
            selected_bids = list(selector_parsed)
            if not selected_bids:
                selected_bids = cand_bids[: min(max_sel, len(cand_bids))]

            clean_deps: list[str] = []
            for d_item in raw_deps[:4]:
                if not isinstance(d_item, str) or "->" not in d_item or len(d_item) > 128:
                    continue
                if "0x" in d_item.lower():
                    continue
                lhs, rhs = (part.strip() for part in d_item.split("->", 1))
                if lhs in valid_dep_names and rhs in valid_dep_names and lhs != rhs:
                    ptr = f"{lhs} -> {rhs}"
                    if ptr not in clean_deps:
                        clean_deps.append(ptr)

            score_by_bid = {int(h["block_id"]): float(h["score"]) for h in cand_hits}
            sel_hits = [
                self._hit_dict(i + 1, bid, score_by_bid.get(bid, 1.0 / (1.0 + i)))
                for i, bid in enumerate(selected_bids)
            ]
            pkt = _format_selector_packet(query, sel_hits, len(cand_hits), deps=clean_deps)

            disk_read_ms = round(total_disk_read_ms, 3)
            page_in_ms = round(total_page_in_ms, 2)
            gpu_ttft_ms = round(float(loc["search_ms"]) + total_disk_read_ms + total_page_in_ms + total_q_pref_ms + total_first_upper_ms, 2)
            gpu_decode_ms = round(total_decode_ms, 2)

            return {
                "query": query,
                "mode": self.mode,
                "synthesis_mode": "3bit_kv_selector",
                "max_new_tokens": max_tok,
                "candidate_blocks": len(cand_hits),
                "selected_blocks": len(sel_hits),
                "selector_parsed_bids": selector_parsed,
                "dependencies": clean_deps,
                "search_ms": loc["search_ms"],
                "disk_read_ms": disk_read_ms,
                "page_in_ms": page_in_ms,
                "gpu_ttft_ms": gpu_ttft_ms,
                "gpu_decode_ms": gpu_decode_ms,
                "server_total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "paged_tokens": int(total_paged_tokens),
                "hits": sel_hits,
                "context_packet": pkt,
            }

    def _tombstone_bids(self, bids: list[int]) -> float:
        t0 = time.perf_counter()
        clean = [int(b) for b in bids]
        for ob in clean:
            self.tombstones.add(ob)
        if self._overlay is not None and clean:
            return self._overlay.tombstone(clean)
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def _untombstone_bids(self, bids: list[int]) -> float:
        t0 = time.perf_counter()
        clean = [int(b) for b in bids]
        for ob in clean:
            self.tombstones.discard(ob)
        if self._overlay is not None and clean:
            return self._overlay.untombstone(clean)
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def _encode_kv_chunks(self, tok_lists: list[list[int]]):
        import torch
        import torch.nn.functional as F
        import stage2_nope_kv_router as S2

        dev = torch.device(self.device_str)
        pad_id = int(getattr(self.tok, "pad_token_id", 0) or 0)
        bs = 16 if dev.type == "cuda" else 8
        seqs = [[self._bos_id] + list(tl[: self.block_size]) for tl in tok_lists]
        lens = [len(sq) for sq in seqs]
        start_indices = [1 if lx > 1 else 0 for lx in lens]
        global_s_max = max(lens)

        d_vecs_list: list[torch.Tensor] = []
        kv_batches: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        te0 = time.perf_counter()
        with torch.no_grad():
            for s0 in range(0, len(seqs), bs):
                e0 = min(len(seqs), s0 + bs)
                b_seqs = seqs[s0:e0]
                b_lens = lens[s0:e0]
                s_max = max(b_lens)
                b_ids = torch.full((len(b_seqs), s_max), pad_id, dtype=torch.long, device=dev)
                b_mask = torch.zeros((len(b_seqs), s_max), dtype=torch.long, device=dev)
                for ri, (sq, lx) in enumerate(zip(b_seqs, b_lens)):
                    b_ids[ri, :lx] = torch.tensor(sq, dtype=torch.long, device=dev)
                    b_mask[ri, :lx] = 1
                fv = S2.extract_batched_l14_features(self._model, b_ids, b_mask, self._nope_mask, return_kv=True)
                dv = self._router.encode_doc(fv["h_mid"], fv["k_nope"], fv["valid_mask"])
                d_vecs_list.append(dv)
                for li, (kt, vt) in fv["kv_global_pre"].items():
                    pad_s = global_s_max - int(kt.shape[2])
                    if pad_s > 0:
                        kt = F.pad(kt, (0, 0, 0, pad_s))
                        vt = F.pad(vt, (0, 0, 0, pad_s))
                    kv_batches.setdefault(li, []).append((kt, vt))
        encode_ms = round((time.perf_counter() - te0) * 1000.0, 2)
        d_vecs = torch.cat(d_vecs_list, dim=0)
        kv_global_pre = {
            li: (
                torch.cat([p[0] for p in pairs], dim=0),
                torch.cat([p[1] for p in pairs], dim=0),
            )
            for li, pairs in kv_batches.items()
        }
        return kv_global_pre, d_vecs, lens, start_indices, encode_ms

    def patch_content(self, rel_path: str, content: str | None) -> dict:
        with self._lock:
            if self.repo_path is None:
                raise RuntimeError("No repository indexed; call index_repo() first.")
            rel = _sanitize_rel_path(rel_path)
            target = self.repo_path / rel
            if content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(content), encoding="utf-8")
            return self.patch_file(rel)

    def patch_file(self, path: str | Path) -> dict:
        with self._lock:
            if self.repo_path is None:
                raise RuntimeError("No repository indexed; call index_repo() first.")
            t0 = time.perf_counter()
            p = Path(path)
            if not p.is_absolute():
                p = self.repo_path / p
            p = p.resolve()
            try:
                rel = p.relative_to(self.repo_path).as_posix()
            except ValueError:
                rel = p.name

            old_bids = [b for b in self.file_to_bids.get(rel, []) if b not in self.tombstones]
            tomb_ms = self._tombstone_bids(old_bids)
            if self._cpu_dense is not None and old_bids:
                self._cpu_dense.remove_bids(old_bids)

            new_bids: list[int] = []
            new_bms: list[BlockMeta] = []
            encode_ms = 0.0
            append_ms = 0.0
            if p.exists() and p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")
                chunks = _chunk_file_lines(rel, txt, self.tok, self.block_size)
                if chunks:
                    if self._is_cpu_mode:
                        ta0 = time.perf_counter()
                        for ls, le, btxt, btoks in chunks:
                            bid = self.next_bid
                            self.next_bid += 1
                            bm = BlockMeta(
                                block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                                text=btxt, token_ids=btoks, tok_set=set(btoks), source=f"patch:{rel}",
                            )
                            self.blocks[bid] = bm
                            self._lex_overlay[bid] = bm
                            new_bids.append(bid)
                            new_bms.append(bm)
                        if self._cpu_dense is not None:
                            self._cpu_dense.add_blocks(new_bms)
                        append_ms = round((time.perf_counter() - ta0) * 1000.0, 3)
                    else:
                        assert self._overlay is not None
                        tok_slices = [ch[3][: self.block_size] for ch in chunks]
                        kv_global_pre, d_vecs, lens, start_indices, encode_ms = self._encode_kv_chunks(tok_slices)
                        new_bids, append_ms = self._overlay.append_blocks(
                            f"patch:{rel}", kv_global_pre, d_vecs, lens, tok_slices,
                            start_indices=start_indices,
                        )
                        self.next_bid = self._overlay.next_bid
                        for bid, (ls, le, btxt, btoks) in zip(new_bids, chunks):
                            self.blocks[bid] = BlockMeta(
                                block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                                text=btxt, token_ids=btoks, tok_set=set(btoks), source=f"patch:{rel}",
                            )

            self.file_to_bids[rel] = list(new_bids)
            return {
                "rel_path": rel,
                "tombstoned_bids": old_bids,
                "new_bids": new_bids,
                "tombstone_ms": tomb_ms,
                "encode_ms": encode_ms,
                "append_ms": append_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def mount_cartridge(self, name: str, path: str | Path) -> dict:
        with self._lock:
            t0 = time.perf_counter()
            cpath = Path(path).resolve()
            if not cpath.exists():
                raise FileNotFoundError(f"Cartridge or directory not found: {cpath}")
            if not self._is_cpu_mode and (cpath / "cartridge_meta.json").exists():
                assert self._overlay is not None
                bids, m_ms = self._overlay.mount_cartridge(name, cpath)
                self.next_bid = self._overlay.next_bid
                texts_p = cpath / "block_texts.json"
                texts_map = {} if not texts_p.exists() else json.loads(texts_p.read_text())
                cart = self._overlay.cartridges[name]
                for bid, tl in zip(bids, cart["tok_lists"]):
                    tstr = texts_map.get(str(bid), f"[cartridge:{name} block={bid}]")
                    self.blocks[bid] = BlockMeta(
                        block_id=bid, rel_path=f"{name}#{bid}", line_start=1, line_end=1,
                        text=tstr, token_ids=tl, tok_set=set(tl), source=f"cartridge:{name}",
                    )
                return {"name": name, "mounted_blocks": len(bids), "block_ids": bids, "mount_ms": m_ms}

            # Lexical / CPU hybrid (or directory mount in CPU mode)
            if name in self._lex_mounts:
                self.unmount_cartridge(name)
            bids: list[int] = []
            mounted_bms: list[BlockMeta] = []
            for fp, rel in _iter_repo_files(cpath):
                txt = fp.read_text(encoding="utf-8", errors="replace")
                for ls, le, btxt, btoks in _chunk_file_lines(f"{name}/{rel}", txt, self.tok, self.block_size):
                    bid = self.next_bid
                    self.next_bid += 1
                    bm = BlockMeta(
                        block_id=bid, rel_path=f"{name}/{rel}", line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks), source=f"cartridge:{name}",
                    )
                    self.blocks[bid] = bm
                    self._lex_overlay[bid] = bm
                    bids.append(bid)
                    mounted_bms.append(bm)
            if self._cpu_dense is not None and mounted_bms:
                self._cpu_dense.add_blocks(mounted_bms)
            self._lex_mounts[name] = bids
            return {"name": name, "mounted_blocks": len(bids), "block_ids": bids, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def unmount_cartridge(self, name: str) -> dict:
        with self._lock:
            if not self._is_cpu_mode and self._overlay is not None and name in self._overlay.cartridges:
                bids_rem = list(self._overlay.cartridges[name]["bids"])
                n_rem, u_ms = self._overlay.unmount_cartridge(name)
                for b in bids_rem:
                    self.blocks.pop(b, None)
                    self.tombstones.discard(b)
                return {"name": name, "unmounted_blocks": n_rem, "unmount_ms": u_ms}
            t0 = time.perf_counter()
            bids = self._lex_mounts.pop(name, [])
            if self._cpu_dense is not None and bids:
                self._cpu_dense.remove_bids(bids)
            for b in bids:
                self._lex_overlay.pop(b, None)
                self.blocks.pop(b, None)
                self.tombstones.discard(b)
            return {"name": name, "unmounted_blocks": len(bids), "unmount_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def _allocate_layer_base_bid(self, name: str) -> int:
        used = {layer.base_bid for layer in self._layer_stack}
        used.update((int(b) // 100_000_000) * 100_000_000 for b in self.blocks if int(b) >= 100_000_000)
        return layer_base_bid(name, used)

    def _find_active_bids_for_paths(self, rel_paths: list[str]) -> list[int]:
        targets = [str(p).strip().strip("/").replace("\\", "/") for p in rel_paths if str(p).strip()]
        if not targets:
            return []
        exact = set(targets)
        prefixes = tuple(f"{t}/" for t in targets)
        return sorted(
            bid
            for bid, bm in self.blocks.items()
            if bid not in self.tombstones and (bm.rel_path in exact or bm.rel_path.startswith(prefixes))
        )

    def _register_layer_file_bids(self, rel_to_bids: dict[str, list[int]]):
        for rel, bids in rel_to_bids.items():
            lst = self.file_to_bids.setdefault(rel, [])
            lst.extend(bids)

    def list_layers(self) -> list[dict]:
        with self._lock:
            return [rec.to_dict() for rec in self._layer_stack]

    def commit_layer(
        self,
        name: str,
        source_dir: str | Path | None = None,
        whiteout_paths: list[str] | None = None,
        layer_dir: str | Path | None = None,
        max_blocks: int = 20000,
        files: dict[str, str] | None = None,
    ) -> dict:
        """Build, mount, and optionally persist a stacked delta `.kvlayer` with file overrides and whiteouts."""
        if files is not None and source_dir is not None:
            raise ValueError("Pass either source_dir or files, not both.")
        tmp_stage: Path | None = None
        if files is not None:
            if not isinstance(files, dict):
                raise ValueError("files must be a mapping of relative paths to UTF-8 text.")
            tmp_stage = Path(tempfile.mkdtemp(prefix="kvhawk_layer_src_"))
            _materialize_inline_files(tmp_stage, files)
            source_dir = tmp_stage
        try:
            return self._commit_layer_impl(
                name=name,
                source_dir=source_dir,
                whiteout_paths=whiteout_paths,
                layer_dir=layer_dir,
                max_blocks=max_blocks,
            )
        finally:
            if tmp_stage is not None:
                shutil.rmtree(tmp_stage, ignore_errors=True)

    def _commit_layer_impl(
        self,
        name: str,
        source_dir: str | Path | None = None,
        whiteout_paths: list[str] | None = None,
        layer_dir: str | Path | None = None,
        max_blocks: int = 20000,
    ) -> dict:
        with self._lock:
            t0 = time.perf_counter()
            clean_name = str(name).strip()
            if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
                raise ValueError(f"Invalid layer name: {name!r}")
            if any(layer.name == clean_name for layer in self._layer_stack):
                raise ValueError(f"Layer {clean_name!r} is already mounted.")

            norm_whiteouts = sorted({
                str(p).strip().strip("/").replace("\\", "/")
                for p in (whiteout_paths or [])
                if str(p).strip()
            })

            src_root: Path | None = None
            if source_dir is not None:
                src_root = Path(source_dir).resolve()
                if not src_root.exists() or not src_root.is_dir():
                    raise FileNotFoundError(f"Layer source directory not found: {src_root}")
            if src_root is None and not norm_whiteouts:
                raise ValueError("commit_layer requires source_dir and/or whiteout_paths.")

            raw_chunks: list[tuple[str, int, int, str, list[int]]] = []
            if src_root is not None:
                for fp, rel in _iter_repo_files(src_root):
                    try:
                        txt = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    for ls, le, btxt, btoks in _chunk_file_lines(rel, txt, self.tok, self.block_size):
                        raw_chunks.append((rel, ls, le, btxt, btoks))
                        if len(raw_chunks) >= max_blocks:
                            break
                    if len(raw_chunks) >= max_blocks:
                        break

            added_files = sorted({ch[0] for ch in raw_chunks})
            shadow_targets = sorted(set(added_files) | set(norm_whiteouts))
            shadowed_bids = self._find_active_bids_for_paths(shadow_targets)
            parent_name = self._layer_stack[-1].name if self._layer_stack else None
            base_bid = self._allocate_layer_base_bid(clean_name)

            dest_dir = Path(layer_dir).resolve() if layer_dir is not None else (self._shard_root / "layers" / clean_name)
            shutil.rmtree(dest_dir, ignore_errors=True)
            dest_dir.mkdir(parents=True, exist_ok=True)

            added_bids: list[int] = []
            block_metas: list[dict] = []
            rel_to_bids: dict[str, list[int]] = {}
            encode_ms = 0.0

            if not self._is_cpu_mode and raw_chunks:
                import stage25_flat_nvme_kv as S25

                if self._overlay is None or self._cache is None:
                    raise RuntimeError("No base workspace indexed; call index_repo() first.")
                tok_slices = [ch[4][: self.block_size] for ch in raw_chunks]
                kv_global_pre, d_vecs, valid_lens, start_indices, encode_ms = self._encode_kv_chunks(tok_slices)
                added_bids = S25.DynamicKVRepoOverlay.save_standalone_cartridge(
                    dest_dir,
                    self._cache.codecs,
                    kv_global_pre,
                    d_vecs,
                    valid_lens,
                    tok_slices,
                    base_bid=base_bid,
                    start_indices=start_indices,
                )
                texts_map = {str(bid): ch[3] for bid, ch in zip(added_bids, raw_chunks)}
                (dest_dir / "block_texts.json").write_text(json.dumps(texts_map), encoding="utf-8")

                cart_key = f"layer:{clean_name}"
                mounted_bids, _ = self._overlay.mount_cartridge(cart_key, dest_dir)
                if list(mounted_bids) != list(added_bids):
                    raise RuntimeError(f"Mounted layer block IDs mismatch for {clean_name!r}.")
                self.next_bid = self._overlay.next_bid
                for bid, (rel, ls, le, btxt, btoks) in zip(added_bids, raw_chunks):
                    bm = BlockMeta(
                        block_id=int(bid), rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks), source=cart_key,
                    )
                    self.blocks[int(bid)] = bm
                    rel_to_bids.setdefault(rel, []).append(int(bid))
                    block_metas.append({"block_id": int(bid), "rel_path": rel, "line_start": ls, "line_end": le, "text": btxt})
                layer_mode = "3bit_kv"
            else:
                cart_key = f"layer:{clean_name}"
                layer_bms: list[BlockMeta] = []
                for idx, (rel, ls, le, btxt, btoks) in enumerate(raw_chunks):
                    bid = base_bid + idx
                    bm = BlockMeta(
                        block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks), source=cart_key,
                    )
                    self.blocks[bid] = bm
                    self._lex_overlay[bid] = bm
                    layer_bms.append(bm)
                    added_bids.append(bid)
                    rel_to_bids.setdefault(rel, []).append(bid)
                    block_metas.append({"block_id": bid, "rel_path": rel, "line_start": ls, "line_end": le, "text": btxt})
                if self._cpu_dense is not None and layer_bms:
                    self._cpu_dense.add_blocks(layer_bms)
                if added_bids:
                    self._lex_mounts[cart_key] = list(added_bids)
                layer_mode = (self.mode if raw_chunks else "whiteout")

            self._register_layer_file_bids(rel_to_bids)
            tomb_ms = self._tombstone_bids(shadowed_bids)

            manifest_core = {
                "schema": KVLAYER_SCHEMA,
                "name": clean_name,
                "parent": parent_name,
                "mode": layer_mode,
                "base_bid": int(base_bid),
                "added_bids": [int(b) for b in added_bids],
                "added_files": added_files,
                "whiteout_paths": norm_whiteouts,
                "block_metas": block_metas,
            }
            digest = compute_layer_digest(manifest_core, dest_dir)
            manifest_full = {**manifest_core, "content_sha256": digest}
            (dest_dir / "layer_manifest.json").write_text(json.dumps(manifest_full, indent=2), encoding="utf-8")

            rec = LayerRecord(
                name=clean_name,
                parent=parent_name,
                mode=layer_mode,
                base_bid=int(base_bid),
                added_bids=added_bids,
                added_files=added_files,
                shadowed_bids=shadowed_bids,
                whiteout_paths=norm_whiteouts,
                layer_dir=str(dest_dir),
                content_sha256=digest,
            )
            self._layer_stack.append(rec)
            out = rec.to_dict()
            out["encode_ms"] = encode_ms
            out["tombstone_ms"] = tomb_ms
            out["commit_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return out

    def load_layer(self, layer_dir: str | Path, verify: bool = True) -> dict:
        """Verify and stack a saved `.kvlayer` bundle onto this workspace without re-encoding 3-bit KV shards."""
        with self._lock:
            t0 = time.perf_counter()
            lpath = Path(layer_dir).resolve()
            manifest_p = lpath / "layer_manifest.json"
            if not manifest_p.is_file():
                raise FileNotFoundError(f"Missing layer_manifest.json in {lpath}")

            raw = json.loads(manifest_p.read_text(encoding="utf-8"))
            if raw.get("schema") != KVLAYER_SCHEMA:
                raise ValueError(f"Unsupported .kvlayer schema {raw.get('schema')!r}; expected {KVLAYER_SCHEMA!r}.")

            expected_sha = str(raw.get("content_sha256", ""))
            manifest_core = {k: v for k, v in raw.items() if k != "content_sha256"}
            actual_sha = compute_layer_digest(manifest_core, lpath)
            if verify and (not expected_sha or actual_sha != expected_sha):
                raise ValueError(f"Layer checksum mismatch for {lpath}: expected {expected_sha}, got {actual_sha}")

            clean_name = str(raw["name"]).strip()
            if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
                raise ValueError(f"Invalid layer name in manifest: {raw.get('name')!r}")
            if any(layer.name == clean_name for layer in self._layer_stack):
                raise ValueError(f"Layer {clean_name!r} is already mounted.")

            block_metas = list(raw.get("block_metas", []))
            added_files = sorted({str(p) for p in raw.get("added_files", [])})
            norm_whiteouts = sorted({
                str(p).strip().strip("/").replace("\\", "/")
                for p in raw.get("whiteout_paths", [])
                if str(p).strip()
            })
            manifest_bids = [int(b) for b in raw.get("added_bids", [])]
            if any(b in self.blocks for b in manifest_bids):
                raise ValueError(f"Block ID collision while loading layer {clean_name!r}.")

            shadow_targets = sorted(set(added_files) | set(norm_whiteouts))
            shadowed_bids = self._find_active_bids_for_paths(shadow_targets)
            parent_name = self._layer_stack[-1].name if self._layer_stack else raw.get("parent")
            cart_key = f"layer:{clean_name}"
            rel_to_bids: dict[str, list[int]] = {}
            added_bids: list[int] = []

            if not self._is_cpu_mode and block_metas:
                if not (lpath / "cartridge_meta.json").exists():
                    raise ValueError(
                        f"Cannot load lexical-only layer {clean_name!r} with blocks into {self.mode} workspace; "
                        "missing 3-bit KV shards (cartridge_meta.json)."
                    )
                if self._overlay is None:
                    raise RuntimeError("No base workspace indexed; call index_repo() first.")
                meta_by_bid = {int(m["block_id"]): m for m in block_metas}
                mounted_bids, _ = self._overlay.mount_cartridge(cart_key, lpath)
                self.next_bid = self._overlay.next_bid
                cart = self._overlay.cartridges[cart_key]
                for bid, tl in zip(mounted_bids, cart["tok_lists"]):
                    meta = meta_by_bid.get(int(bid), {})
                    rel = str(meta.get("rel_path", f"{clean_name}#{bid}"))
                    ls = int(meta.get("line_start", 1))
                    le = int(meta.get("line_end", 1))
                    btxt = str(meta.get("text", f"[{cart_key} block={bid}]"))
                    self.blocks[int(bid)] = BlockMeta(
                        block_id=int(bid), rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=tl, tok_set=set(tl), source=cart_key,
                    )
                    rel_to_bids.setdefault(rel, []).append(int(bid))
                    added_bids.append(int(bid))
                active_mode = "3bit_kv"
            else:
                loaded_bms: list[BlockMeta] = []
                for meta in block_metas:
                    bid = int(meta["block_id"])
                    rel = str(meta["rel_path"])
                    ls = int(meta.get("line_start", 1))
                    le = int(meta.get("line_end", 1))
                    btxt = str(meta.get("text", ""))
                    btoks = self.tok.encode(btxt, add_special_tokens=False)[: self.block_size]
                    bm = BlockMeta(
                        block_id=bid, rel_path=rel, line_start=ls, line_end=le,
                        text=btxt, token_ids=btoks, tok_set=set(btoks), source=cart_key,
                    )
                    self.blocks[bid] = bm
                    self._lex_overlay[bid] = bm
                    loaded_bms.append(bm)
                    rel_to_bids.setdefault(rel, []).append(bid)
                    added_bids.append(bid)
                if self._cpu_dense is not None and loaded_bms:
                    self._cpu_dense.add_blocks(loaded_bms)
                if added_bids:
                    self._lex_mounts[cart_key] = list(added_bids)
                active_mode = raw.get("mode", self.mode if added_bids else "whiteout")

            self._register_layer_file_bids(rel_to_bids)
            tomb_ms = self._tombstone_bids(shadowed_bids)

            rec = LayerRecord(
                name=clean_name,
                parent=parent_name,
                mode=str(active_mode),
                base_bid=int(raw.get("base_bid", added_bids[0] if added_bids else 0)),
                added_bids=added_bids,
                added_files=added_files,
                shadowed_bids=shadowed_bids,
                whiteout_paths=norm_whiteouts,
                layer_dir=str(lpath),
                content_sha256=actual_sha,
            )
            self._layer_stack.append(rec)
            out = rec.to_dict()
            out["verified"] = bool(verify)
            out["tombstone_ms"] = tomb_ms
            out["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return out

    def pop_layer(self, name: str | None = None) -> dict:
        """Rollback the top overlay layer (LIFO), unmounting its blocks and restoring shadowed paths."""
        with self._lock:
            t0 = time.perf_counter()
            if not self._layer_stack:
                raise RuntimeError("Layer stack is empty; nothing to pop.")
            top = self._layer_stack[-1]
            if name is not None and str(name).strip() != top.name:
                raise ValueError(f"LIFO rollback required: requested {name!r}, top layer is {top.name!r}.")

            rec = self._layer_stack.pop()
            cart_key = f"layer:{rec.name}"
            if not self._is_cpu_mode and self._overlay is not None and cart_key in self._overlay.cartridges:
                self._overlay.unmount_cartridge(cart_key)
            self._lex_mounts.pop(cart_key, None)

            added_set = {int(b) for b in rec.added_bids}
            if self._cpu_dense is not None and added_set:
                self._cpu_dense.remove_bids(list(added_set))
            for bid in added_set:
                self._lex_overlay.pop(bid, None)
                self.blocks.pop(bid, None)
                self.tombstones.discard(bid)
            for rel in rec.added_files:
                rem = [b for b in self.file_to_bids.get(rel, []) if b not in added_set]
                if rem:
                    self.file_to_bids[rel] = rem
                else:
                    self.file_to_bids.pop(rel, None)

            untomb_ms = self._untombstone_bids(rec.shadowed_bids)
            return {
                "popped_layer": rec.name,
                "unmounted_blocks": len(rec.added_bids),
                "restored_blocks": len(rec.shadowed_bids),
                "untombstone_ms": untomb_ms,
                "remaining_layers": [layer.name for layer in self._layer_stack],
                "pop_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def stats(self) -> dict:
        with self._lock:
            carts = sorted(set(self._lex_mounts.keys()) | (set(self._overlay.cartridges.keys()) if self._overlay else set()))
            return {
                "mode": self.mode,
                "device": self.device_str,
                "repo_path": str(self.repo_path) if self.repo_path else None,
                "n_files": len([f for f, bs in self.file_to_bids.items() if any(b not in self.tombstones for b in bs)]),
                "n_blocks": len(self.blocks),
                "active_blocks": len([b for b in self.blocks if b not in self.tombstones]),
                "tombstoned_blocks": len(self.tombstones),
                "mounted_cartridges": carts,
                "layers": self.list_layers(),
                "store_stats": self._store.stats() if self._store is not None else None,
            }

    def close(self):
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            for td in self._temp_dirs:
                shutil.rmtree(td, ignore_errors=True)
            self._temp_dirs.clear()
            if self._owns_shard_dir:
                shutil.rmtree(self._shard_root, ignore_errors=True)
