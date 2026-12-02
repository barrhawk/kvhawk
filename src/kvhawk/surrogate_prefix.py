"""KVHawk v0.8.3 — Deterministic Surrogate Prefix Mint-and-Drop (`KVH-116` Step 1).

Implements Step 1 of ReasoningPIC (arXiv:2611.41720v1 §4.2):
  Standalone chunk compilation after `<bos>` or a short system prompt leaves
  78–96% of cross-context key/value displacement unresolved and induces
  opening attention sinks that amplify "Wait" verification loops by 1.7–6.4x.

  During offline `.kvimage` minting (and incremental `.kvlayer` re-mints):
    1. Prefill `[P, W_surr, C_m]` where `W_surr` is a fixed, deterministic
       `~2,200`-token generic encyclopedic/technical surrogate buffer.
    2. Extract Pre-RoPE KV states strictly for slice `C_m` and DISCARD all
       KV rows belonging to `W_surr` (0 extra disk, 0 online latency).
    3. Stamp `surrogate_sha256` into the cartridge manifest for bit-exact
       reproducibility and auditability.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Pure Python stdlib + NumPy ONLY. NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

SURROGATE_PREFIX_SCHEMA: str = "kvhawk.surrogate_prefix/v1"
DEFAULT_SURROGATE_TOKENS: int = 2200
SURROGATE_MINT_MODE: str = "surrogate_mint_and_drop"

# Deterministic, self-contained, domain-neutral encyclopedic/technical text block.
# Sized (~12,500 chars / ~1,850 words) so standard BPE and SentencePiece tokenizers
# (Gemma-4, Qwen2.5, DeepSeek-V2, Llama-3) yield >= 2,200 tokens before exact slicing.
_SURROGATE_SECTIONS: tuple[str, ...] = (
    (
        "Section 1: Foundations of Virtual Memory and Paged Address Translation. "
        "Modern operating systems decouple logical program address spaces from physical "
        "random-access memory through hierarchical page tables and translation lookaside "
        "buffers. Each process observes a contiguous linear address space partitioned into "
        "fixed-size pages, commonly four kilobytes or two megabytes in extent. When a "
        "processor executes a load or store instruction, the memory management unit inspects "
        "the translation lookaside buffer for a cached virtual-to-physical frame mapping. "
        "On a miss, a hardware page-table walker traverses multi-level radix directories "
        "anchored by a control register, verifying read, write, execute, and user-mode "
        "permission bits at every level before installing the resulting entry. Copy-on-write "
        "semantics allow forked processes to share read-only physical frames until a mutation "
        "triggers a protection fault, at which point the kernel allocates a private page, "
        "duplicates the payload, and updates the page table entry atomically. Demand paging "
        "extends this abstraction to non-volatile storage by marking unmapped pages as "
        "not-present and servicing page faults asynchronously from block devices or "
        "memory-mapped files while maintaining strict coherence across symmetric "
        "multiprocessor cores via inter-processor translation shootdowns."
    ),
    (
        "Section 2: Numerical Linear Algebra and Quantized Matrix Representations. "
        "High-throughput numerical kernels rely on cache-oblivious blocking and register "
        "tiling to saturate fused multiply-add pipelines while minimizing off-chip memory "
        "traffic. Given a dense matrix product between an activation tile and a weight or "
        "key-value block, arithmetic intensity scales with the inner tile dimension. "
        "When operands are stored in low-bitwidth formats such as three-bit Lloyd-Max "
        "scalar codebooks or two-bit residual sign projections, dequantization must be "
        "fused directly into static random-access memory registers rather than materialized "
        "in high-bandwidth memory. Orthogonal preconditioning transforms, including "
        "normalized Walsh-Hadamard rotations and randomized diagonal sign flips, distribute "
        "outlier energy uniformly across coordinates so that per-vector scalar quantizers "
        "achieve near-optimal mean squared error without channel-wise scaling tables. "
        "Online softmax algorithms maintain a running row maximum and normalization "
        "denominator across streaming key tiles, rescaling partial value accumulators "
        "whenever a tile introduces a larger logit, thereby avoiding quadratic intermediate "
        "activation storage while preserving floating-point stability."
    ),
    (
        "Section 3: Distributed Consensus, Log-Structured Storage, and Fault Tolerance. "
        "Replicated state machines guarantee linearizable reads and writes across unreliable "
        "networks by ordering client operations in an append-only write-ahead log. Leader "
        "election protocols assign monotonically increasing term numbers to prevent split-brain "
        "commits after network partitions heal. Once a quorum of replicas persists a log entry "
        "to durable storage, the leader advances the commit index and applies the transition "
        "deterministically to its local state machine. Storage engines built on log-structured "
        "merge-trees buffer incoming mutations in sorted in-memory tables, flush immutable "
        "sorted string tables to disk sequentially, and run background leveled compaction to "
        "reclaim overwritten or tombstoned records. Bloom filters and fence pointers attached "
        "to each immutable table allow point lookups to skip non-matching files in constant "
        "time, while cryptographic hash trees verify end-to-end block integrity against silent "
        "storage corruption or unauthorized tampering during peer-to-peer replication."
    ),
    (
        "Section 4: Compiler Intermediate Representations and Static Program Analysis. "
        "Optimizing compilers translate high-level source syntax into static single-assignment "
        "intermediate representations where every virtual register is defined at exactly one "
        "program point and control-flow merges are mediated by explicit phi nodes. Dominance "
        "frontiers computed over the control-flow graph enable linear-time placement of phi "
        "functions and support sparse conditional constant propagation, dead-code elimination, "
        "loop-invariant code motion, and global value numbering. Abstract syntax trees retain "
        "lexical boundaries, scope nesting, and identifier resolution metadata required for "
        "semantic chunking and cross-file symbol graph construction. Register allocators map "
        "arbitrarily many virtual temporaries onto a finite physical register file via graph "
        "coloring or linear-scan interval splitting, inserting spill and reload instructions "
        "around high-pressure call sites and vector loop bodies while respecting calling "
        "conventions and instruction scheduling latencies."
    ),
    (
        "Section 5: Signal Processing, Spectral Transforms, and Positional Encoding. "
        "Discrete Fourier and rotary phase transforms decompose sequential signals into "
        "orthogonal frequency bands whose inner products depend solely on relative lag between "
        "sample indices. In rotary positional embeddings, consecutive pairs of feature "
        "dimensions undergo a planar two-dimensional rotation parameterized by geometrically "
        "spaced angular frequencies. Because rotation matrices form a special orthogonal group, "
        "the inner product between a query vector at position p and a key vector at position j "
        "is invariant to simultaneous phase shifts and depends exclusively on the relative "
        "displacement p minus j. Proportional rotary schemes restrict phase rotation to a "
        "leading fraction of head dimensions while leaving trailing dimensions position-free, "
        "allowing global semantic matching and local recency bias to coexist within the same "
        "attention head. Canonicalization at a sequence boundary applies the inverse boundary "
        "rotation so that key vectors from disparate context lengths share a common reference "
        "coordinate frame."
    ),
    (
        "Section 6: Statistical Estimation, Ridge Regularization, and Calibration. "
        "When estimating linear predictors from high-dimensional feature representations with "
        "limited labeled samples, ordinary least squares suffers from variance inflation along "
        "weakly excited singular directions. Adding an isotropic quadratic penalty shrinks "
        "coefficient norms smoothly and yields a closed-form dual solution in the sample Gram "
        "matrix whose dimension equals the sample count rather than the ambient feature width. "
        "Stratified cross-validation selects the regularization strength that maximizes area "
        "under the receiver operating characteristic curve without leaking validation fold "
        "statistics. Post-hoc temperature scaling calibrates raw decision margins into reliable "
        "posterior probabilities while preserving exact rank order, enabling downstream routing "
        "policies to trade off precision, recall, and compute latency under strict operational "
        "budgets."
    ),
    (
        "Section 7: Classical Thermodynamics, Heat Transfer, and Silicon Thermal Limits. "
        "Integrated circuits convert electrical switching energy into thermal power governed "
        "by dynamic capacitance, supply voltage squared, and clock frequency, alongside static "
        "subthreshold leakage currents that rise exponentially with junction temperature. "
        "Steady-state thermal resistance networks model heat conduction from silicon dies "
        "through thermal interface materials, vapor chambers, and finned heat sinks to ambient "
        "air or liquid coolant loops. Dynamic voltage and frequency scaling monitors on-die "
        "thermal diodes at millisecond intervals to maintain junction temperatures below reliability "
        "ceilings while maximizing sustained throughput per watt. Memory bandwidth bound "
        "workloads often exhibit lower core utilization and cooler die temperatures than dense "
        "compute bound matrix multiplications, shifting the optimization frontier toward "
        "compression ratios and reduced off-chip byte transfers."
    ),
    (
        "Section 8: Graph Theory, Shortest Paths, and Sparse Matrix Factorizations. "
        "Large-scale dependency networks, citation graphs, and software call graphs are "
        "naturally represented in compressed sparse row format using index pointer, column "
        "index, and edge weight arrays. Breadth-first traversal and Dijkstra priority-queue "
        "relaxation compute single-source shortest paths efficiently when edge weights are "
        "non-negative, while strongly connected components decompose directed graphs into "
        "acyclic condensation lattices in linear time. Spectral partitioning approximates "
        "minimum balanced cuts via the Fiedler eigenvector of the normalized graph Laplacian. "
        "In retrieval-augmented reasoning pipelines, one-hop and two-hop neighborhood expansion "
        "over symbol and entity graphs surfaces indirect definitions, type declarations, and "
        "cross-document corroborating evidence that lexical similarity search alone omits."
    ),
    (
        "Section 9: Information Theory, Entropy Coding, and Rate-Distortion Bounds. "
        "Shannon source coding establishes that the minimum expected codeword length for a "
        "discrete memoryless source is bounded below by its symbol entropy. Arithmetic coding "
        "and asymmetric numeral systems approach this limit within fractions of a bit per "
        "symbol by mapping entire message sequences into subintervals of the unit line. For "
        "continuous sources under squared-error distortion, Lloyd-Max iterative optimization "
        "places quantization centroids at conditional expectations and decision thresholds at "
        "midpoints between adjacent centroids. When combined with high-dimensional spherical "
        "preconditioning, scalar quantization closely tracks the Gaussian rate-distortion "
        "function, retaining over ninety-nine percent of inner-product cosine similarity at "
        "three bits per coordinate while cutting memory footprint by more than fivefold."
    ),
    (
        "Section 10: Experimental Methodology, Reproducibility, and Paired Hypothesis Testing. "
        "Rigorous empirical evaluation requires frozen benchmark manifests, cryptographic "
        "checksums over ground-truth inputs, deterministic decoding parameters, and paired "
        "statistical comparisons on identical item sets. Exact McNemar tests evaluate whether "
        "discordant win-loss flips between two systems reflect a systematic capability change "
        "rather than sampling noise, while non-parametric bootstrap resampling quantifies "
        "confidence intervals around accuracy and latency percentiles without normality "
        "assumptions. Separating offline preprocessing cost from online time-to-first-token "
        "and tracking peak memory consumption alongside end-to-end wall-clock runtime prevents "
        "misleading speedups and ensures that reported Pareto frontiers reflect real deployment "
        "constraints."
    ),
    (
        "Section 11: Operating System Scheduling, Concurrency, and Lock-Free Data Structures. "
        "Preemptive multitasking schedulers balance throughput, interactive tail latency, and "
        "fairness across runnable threads by tracking virtual runtime weighted by priority "
        "classes. Non-uniform memory access topologies require affinity-aware placement so that "
        "worker threads allocate working sets on local memory controllers rather than traversing "
        "inter-socket interconnects. Lock-free ring buffers and read-copy-update reclamation "
        "schemes allow concurrent readers to traverse immutable pointer snapshots with zero "
        "atomic contention while writers prepare updated generations out of band and publish "
        "them with a single release-store instruction. Deterministic pointer swaps eliminate "
        "data copies on the critical path and allow instantaneous rollback when speculative "
        "validation rejects a candidate state transition."
    ),
    (
        "Section 12: Cryptography, Authenticated Integrity, and Zero-Trust Verification. "
        "Authenticated encryption and cryptographic message authentication codes bind payload "
        "confidentiality to tamper detection so that any single-bit modification in transit or "
        "at rest fails verification prior to execution. Merkle hash trees aggregate block-level "
        "digests into a compact root commitment, allowing logarithmic-size inclusion proofs "
        "for individual cached pages without scanning an entire archive. Strict boundary "
        "validation on serialized binary headers—checking magic bytes, format versions, "
        "dimension bounds, cyclic redundancy checksums, and canonical path normalization—defends "
        "against malformed inputs, buffer overreads, and path-traversal attacks in multi-tenant "
        "serving environments."
    ),
)

SURROGATE_PREFIX_TEXT: str = "\n\n".join(_SURROGATE_SECTIONS) + "\n\n"


def get_surrogate_prefix_text() -> str:
    """Return the canonical deterministic surrogate prefix text (`W_surr`)."""
    return SURROGATE_PREFIX_TEXT


def compute_surrogate_sha256(text: str | None = None) -> str:
    """Compute the deterministic SHA-256 hex digest of the surrogate prefix text."""
    payload = SURROGATE_PREFIX_TEXT if text is None else str(text)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SURROGATE_PREFIX_SHA256: str = compute_surrogate_sha256(SURROGATE_PREFIX_TEXT)


@dataclass(frozen=True)
class SurrogatePrefixStamp:
    """Manifest stamp recording exact surrogate mint-and-drop provenance."""

    schema: str = SURROGATE_PREFIX_SCHEMA
    mint_mode: str = SURROGATE_MINT_MODE
    surrogate_sha256: str = SURROGATE_PREFIX_SHA256
    target_tokens: int = DEFAULT_SURROGATE_TOKENS
    actual_tokens: int = DEFAULT_SURROGATE_TOKENS
    char_len: int = len(SURROGATE_PREFIX_TEXT)
    discarded_offline: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_surrogate_prefix_ids(
    tokenizer: Any,
    *,
    target_tokens: int = DEFAULT_SURROGATE_TOKENS,
    text: str | None = None,
) -> list[int]:
    """Tokenize `W_surr` deterministically to exact length `target_tokens`.

    If the tokenizer produces fewer than `target_tokens` tokens (e.g., an unusually
    large vocabulary), deterministically tiles `W_surr` before truncating to exact
    `target_tokens` so the mint-and-drop shock absorber always has exact length.
    """
    n_target = int(target_tokens)
    if n_target <= 0:
        return []
    src = SURROGATE_PREFIX_TEXT if text is None else str(text)
    if not src:
        raise ValueError("Surrogate prefix text must be non-empty")

    def _encode_no_special(s: str) -> list[int]:
        try:
            ids = tokenizer.encode(s, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(s)
        return [int(x) for x in ids]

    ids = _encode_no_special(src)
    if not ids:
        raise ValueError("Tokenizer produced 0 tokens for surrogate prefix text")
    if len(ids) >= n_target:
        return ids[:n_target]

    # Deterministic repeat if vocab compression yields < target_tokens
    reps = (n_target + len(ids) - 1) // len(ids)
    tiled = (ids * reps)[:n_target]
    return tiled


def build_surrogate_mint_input_ids(
    prefix_ids: Sequence[int],
    surrogate_ids: Sequence[int],
    chunk_ids: Sequence[int],
) -> tuple[list[int], int, int]:
    """Construct `[P, W_surr, C_m]` and return `(combined_ids, chunk_start, chunk_end)`."""
    p = [int(x) for x in prefix_ids]
    s = [int(x) for x in surrogate_ids]
    c = [int(x) for x in chunk_ids]
    start = len(p) + len(s)
    end = start + len(c)
    return p + s + c, start, end


def slice_post_surrogate_kv(
    kv_tensor: Any,
    *,
    prefix_len: int,
    surrogate_len: int,
    chunk_len: int,
    seq_axis: int = -2,
) -> Any:
    """Slice strictly `C_m` from a KV array/tensor minted on `[P, W_surr, C_m]`, discarding `W_surr`.

    Duck-typed across `np.ndarray` and `torch.Tensor` without importing `torch`.
    """
    start = int(prefix_len) + int(surrogate_len)
    end = start + int(chunk_len)
    if start < 0 or chunk_len < 0:
        raise ValueError(f"Invalid slice bounds: prefix_len={prefix_len}, surrogate_len={surrogate_len}, chunk_len={chunk_len}")
    ndim = len(kv_tensor.shape)
    ax = seq_axis if seq_axis >= 0 else ndim + seq_axis
    if not (0 <= ax < ndim):
        raise ValueError(f"seq_axis={seq_axis} out of bounds for ndim={ndim}")
    seq_total = int(kv_tensor.shape[ax])
    if end > seq_total:
        raise ValueError(f"Requested slice [{start}:{end}] exceeds tensor seq_len={seq_total}")
    slices = [slice(None)] * ndim
    slices[ax] = slice(start, end)
    out = kv_tensor[tuple(slices)]
    if isinstance(out, np.ndarray):
        return np.ascontiguousarray(out)
    if hasattr(out, "contiguous"):
        return out.contiguous()
    return out


def stamp_manifest_with_surrogate(
    manifest: Mapping[str, Any],
    *,
    target_tokens: int = DEFAULT_SURROGATE_TOKENS,
    actual_tokens: int | None = None,
    text: str | None = None,
) -> dict[str, Any]:
    """Return a copy of `manifest` stamped with deterministic `surrogate_sha256` provenance."""
    src = SURROGATE_PREFIX_TEXT if text is None else str(text)
    sha = compute_surrogate_sha256(src)
    stamp = SurrogatePrefixStamp(
        surrogate_sha256=sha,
        target_tokens=int(target_tokens),
        actual_tokens=int(target_tokens if actual_tokens is None else actual_tokens),
        char_len=len(src),
        discarded_offline=True,
    )
    out = dict(manifest)
    out["surrogate_sha256"] = sha
    out["surrogate_prefix"] = stamp.to_dict()
    return out


def verify_surrogate_stamp(
    manifest: Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
) -> bool:
    """Verify that `manifest` carries a valid, matching `surrogate_sha256` stamp."""
    expected = SURROGATE_PREFIX_SHA256 if expected_sha256 is None else str(expected_sha256)
    top_sha = manifest.get("surrogate_sha256")
    if top_sha != expected:
        return False
    sub = manifest.get("surrogate_prefix")
    if isinstance(sub, Mapping):
        if sub.get("surrogate_sha256") != expected:
            return False
        if sub.get("schema") != SURROGATE_PREFIX_SCHEMA:
            return False
        if not bool(sub.get("discarded_offline", False)):
            return False
    return True


__all__ = [
    "DEFAULT_SURROGATE_TOKENS",
    "SURROGATE_MINT_MODE",
    "SURROGATE_PREFIX_SCHEMA",
    "SURROGATE_PREFIX_SHA256",
    "SURROGATE_PREFIX_TEXT",
    "SurrogatePrefixStamp",
    "build_surrogate_mint_input_ids",
    "compute_surrogate_sha256",
    "get_surrogate_prefix_ids",
    "get_surrogate_prefix_text",
    "slice_post_surrogate_kv",
    "stamp_manifest_with_surrogate",
    "verify_surrogate_stamp",
]
