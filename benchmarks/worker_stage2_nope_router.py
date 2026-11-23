#!/usr/bin/env python3
"""Stage 2 GPU Training & Honest Evaluation Worker:
Contrastive Native L14 Multi-Vector Semantic Router + Real NVMe 3-Bit TurboQuant KV Paging.

Benchmarks 5 retrieval modes head-to-head on disjoint real datasets:
  - Eval 1 : Held-out `10,000`-block `sentence-transformers/natural-questions` (+ low-overlap slice)
  - Eval 2a: Out-of-domain `mteb/scifact` (`5,183` corpus abstracts, `300` scientific claims)
  - Eval 2b: `40`-pair Strict Zero-Keyword Paraphrase Stress Test (`0` content-word overlap asserted)
  - Eval 3 : Real NVMe 3-Bit Frozen-KV Page-In -> Stage-1 Triton Attention vs Raw-Text Re-Prefill (`rajpurkar/squad`)
  - Eval 4 : `1,000,000,000`-token (`1,953,125`-block) `TwoLevelIVFRouterIndex` VRAM & latency benchmark
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

REPO_E2B_DEFAULT = "google/gemma-4-e2b-it-qat-q4_0-unquantized"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "done", "during", "each", "either", "every", "for",
    "from", "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "if", "in", "into", "is", "it", "its", "just", "like", "may", "might", "more", "most",
    "must", "near", "new", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with", "within",
    "without", "would", "you", "your",
}

# 40 curated domain-diverse pairs sharing ZERO overlapping content words (lexical BM25 == 0%)
STRICT_ZERO_OVERLAP_PAIRS: list[tuple[str, str]] = [
    ("Which orbital craft suffered frozen rubber seals causing an explosion after liftoff in chilly weather?",
     "On January 28, 1986, Space Shuttle Challenger disintegrated seventy-three seconds into flight because an O-ring joint in its right solid rocket booster lost elasticity amid unusually cold ambient temperatures at Cape Canaveral."),
    ("What celestial phenomenon produces ripples in spacetime when twin collapsed stars spiral inward and fuse?",
     "Gravitational waves are tiny distortions in cosmic geometry radiated whenever massive compact remnants such as binary neutron cores or black holes accelerate around one another before coalescing."),
    ("Why do metal rails need narrow spaces laid end to end during track construction?",
     "Steel beams expand linearly whenever summer sunlight heats iron crystals, so civil crews preserve deliberate expansion gaps between consecutive segments to stop warping and derailment under thermal stress."),
    ("Which landlocked republic stayed unaligned across both world conflicts while blasting subterranean granite train corridors?",
     "Switzerland guarded armored neutrality throughout 1914 to 1945 via militia mobilization, alpine fortifications, and strategic Gotthard railway bores linking northern Europe with Italy."),
    ("What cellular powerhouse synthesizes adenosine triphosphate using proton gradients inside inner folded membranes?",
     "Mitochondria oxidize pyruvate and fatty acids along cristae electron chains, pumping hydrogen ions across an impermeable bilayer so ATP synthase rotary motors phosphorylate ADP into usable biochemical fuel."),
    ("Which cryptographic technique establishes possession of a secret integer without revealing the hidden number?",
     "Zero-knowledge protocols let a prover convince a verifier that a mathematical statement holds true while leaking nothing beyond validity, enabling confidential rollup proofs and anonymous credentials."),
    ("How do desert cacti survive arid summers with almost no rainfall and scorching afternoons?",
     "Succulent plants stash moisture inside swollen stems, replace broad leaves with protective spines to cut evaporation, and crack stomata strictly overnight using Crassulacean acid metabolism."),
    ("What GPU memory bottleneck happens when multiplying huge query-key softmax matrices on streaming cores?",
     "Standard self-attention materializes quadratic score arrays inside sluggish HBM DRAM, causing bandwidth thrashing unless FlashAttention tiles blocks inside tiny on-chip SRAM registers."),
    ("Why does ocean water taste briny compared to mountain streams feeding inland lakes?",
     "Rainwater slowly dissolves sodium and chloride minerals out of continental bedrock and sweeps dissolved salts downhill via rivers, while solar evaporation leaves pure vapor behind and concentrates ions inside seas."),
    ("Which antibiotic mold was famously spotted ruining a bacterial petri dish by a Scottish physician?",
     "In 1928 Alexander Fleming noticed Penicillium fungus killing nearby Staphylococcus colonies inside an unwashed glass culture plate, spurring penicillin purification for battlefield wound infections."),
    ("What voting paradox arises when three citizens rank three candidates in opposing cyclical orders?",
     "Condorcet instability happens whenever option X defeats Y, Y defeats Z, yet Z triumphs over X in pairwise ballots, demonstrating that majority rule lacks transitive group preferences."),
    ("How does a magnetic compass needle align geographically even when hikers travel through dense clouds?",
     "Ferromagnetic iron alloy slivers torque freely along Earth's geomagnetic dipole field lines generated by swirling molten nickel currents deep inside the outer core."),
    ("What causes iridescent rainbow shimmering across wet asphalt puddles stained with leaked motor fuel?",
     "Thin-film optical interference splits white sunshine into spectrum hues whenever light rays bouncing off top gasoline boundaries cancel or reinforce rays reflecting from underlying water surfaces."),
    ("Which compression algorithm packs frequent symbols into brief labels while giving rare characters longer bitpatterns?",
     "Huffman trees assign short binary bitstrings to high-probability bytes and extend branches only for infrequent tokens, attaining optimal lossless prefix-free entropy coding."),
    ("Why do high-altitude jet cabins pump warmed gas inside sealed fuselages during stratospheric flight?",
     "Thin tropospheric air above nine kilometers carries scarce partial oxygen pressure, risking rapid hypoxia and blackout unless compressor bleeds maintain comfortable eight-thousand-foot breathing density for passengers."),
    ("What biological pigment lets nocturnal deep-sea fish sense dim blue bioluminescent flashes?",
     "Rhodopsin photoreceptor proteins packed inside retinal rod discs absorb scarce cyan photons around 480 nanometers, triggering amplified visual nerve cascades in pitch darkness."),
    ("Which sorting method recursively partitions an array around a chosen element before ordering halves?",
     "Quicksort picks a pivot item, swaps smaller keys leftward and larger values rightward in linear time, and sorts subarrays in place with logarithmic auxiliary stack space."),
    ("How do acoustic noise-canceling headphones quiet engine roar inside noisy train compartments?",
     "Tiny exterior microphones sample ambient rumble continuously and DSP chips radiate inverted phase waveforms so destructive wave superposition hushes low droning vibrations."),
    ("What tectonic boundary formed steep submarine trenches where oceanic plates sink beneath island arcs?",
     "Subduction zones plunge dense basalt lithosphere downward into hot mantle asthenosphere, bowing deep abyssal canyons like the Mariana trough along Pacific margins."),
    ("Why do autumn maple canopies shift from emerald green to fiery scarlet before winter frosts?",
     "Cool nights and waning daylight halt chlorophyll synthesis in tree foliage, unmasking golden carotenoids while trapped leaf sugars trigger vivid crimson anthocyanin blooms."),
    ("Which subatomic particle lacks electrical charge and escapes dense fusion reactors almost unimpeded?",
     "Neutrinos interact exclusively via the weak nuclear force and gravity, zipping straight through light-years of solid lead shielding without deflecting."),
    ("What HTTP caching header tells surrogate proxies not to serve outdated copies without origin checks?",
     "Setting Cache-Control must-revalidate alongside strict ETags forbids stale CDN edge responses once freshness expires, forcing conditional 304 validation against upstream web servers."),
    ("How do suspension bridges carry four-lane highway decks safely across wide stormy straits?",
     "Lofty steel pylons drape braided main cables anchored deeply into concrete blocks, hanging vertical suspender rods that transfer deck weight straight into compression towers."),
    ("Which neurological disorder involves erratic misfiring clusters across brain lobes causing convulsive blackouts?",
     "Epilepsy stems from hypersynchronous cortical neuron storms disrupting normal electrical rhythm, often calmed by sodium-channel anticonvulsants or targeted temporal resection."),
    ("Why do pressurized fizzy beverages erupt into foam whenever someone shakes a sealed bottle?",
     "Agitation suspends microscopic gas pockets throughout liquid syrup that serve as nucleation triggers, letting dissolved carbon dioxide flash out into frothy bubbles once cap torque releases."),
    ("What statistical fallacy misreads noisy streaks in basketball shots as sudden mystical skill shifts?",
     "Cognitive bias leads fans to perceive random independent coin-flip clusters as reliable momentum runs rather than natural variance around an athlete's stable base average."),
    ("Which metallurgy upgrade mixed charcoal into molten ore to craft tougher medieval sword blades?",
     "Smelting controlled carbon percentages into pure iron forged martensitic steel lattices after quenching, delivering hard cutting edges that resisted snapping in combat."),
    ("How do radar altimeters let autonomous lunar landers touch down softly across cratered dust?",
     "Downward microwave pulses measure round-trip Doppler shift and slant range precisely to surface regolith, throttling descent thrusters smoothly right before leg contact."),
    ("What architectural dome technique in Rome used stepped lightweight volcanic pumice toward the oculus?",
     "Builders poured dense travertine concrete around thick lower walls of the Pantheon while grading lighter tufa aggregate higher upward to ease outward thrust without buttresses."),
    ("Which database isolation hazard lets two concurrent bank transactions read identical balances before overwriting?",
     "Write skew under optimistic concurrency permits parallel threads to inspect overlapping snapshot rows yet commit conflicting updates unless serializable conflict locking enforces ordering."),
    ("Why do arctic foxes grow snowy white pelts in December yet shed into brownish coats in July?",
     "Photoperiod hormones flip melanin output biannually so predators stay camouflaged against winter blizzards and summer tundra moss alike."),
    ("What naval clockwork breakthrough fixed maritime east-west longitude navigation across open oceans?",
     "John Harrison's H4 marine chronometer preserved Greenwich time steadily despite rolling hulls and tropical humidity shifts, eliminating deadly coastal shipwreck estimation errors."),
    ("Which greenhouse trace gas emitted by waterlogged rice paddies traps far more heat per molecule than CO2?",
     "Methane liberated by anaerobic methanogenic microbes absorbs strong infrared radiation bands across twenty-year horizons despite shorter atmospheric residence."),
    ("How does specular highlight shading differ mathematically from soft matte chalk surface reflections?",
     "Lambertian diffuse illumination scatters incoming rays uniformly in every hemisphere direction regardless of camera angle, whereas glossy mirror lobes peak narrowly near reflected view vectors."),
    ("What emergency cockpit handle halts runaway jet turbine fires immediately during emergency landings?",
     "Pulling illuminated T-handles severs hydraulic lines, shutters bleed valves, starves fuel pumps, and arms Halon extinguishing bottles straight into nacelle bays."),
    ("Which Renaissance printer coupled movable metal cast letters with oil ink and wooden screw mechanisms?",
     "Johannes Gutenberg perfected lead-tin-antimony punch matrices paired with linseed varnish pigments and wine-press frames around 1450 in Mainz."),
    ("Why does fresh yeast dough puff higher inside warm ovens right before crusty browning finishes?",
     "Trapped ethanol and fermentation vapor expand rapidly under initial baking heat while gluten starches gelatinize into firm springy crumb pockets."),
    ("What security vulnerability tricks SQL engines into running attacker commands embedded inside user forms?",
     "Unescaped string concatenation lets crafted quotes break out of literal text fields and hijack backend query parsers unless parameterized placeholders separate logic from data."),
    ("Which icy outer moon shoots salty geysers out of tiger-stripe southern fractures into Saturn's rings?",
     "Enceladus vents pressurized subsurface ocean plumes through warm basal rifts heated by tidal flexing inside its elliptical orbit."),
    ("How does quantized mixed-precision inference slash transformer memory without ruining token outputs?",
     "Compressing bulky matrix weights down to four-bit integer scales preserves sensitive outlier activations in BF16 registers, halving VRAM bandwidth pressure seamlessly."),
]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


def verify_zero_overlap_pairs():
    for i, (q, p) in enumerate(STRICT_ZERO_OVERLAP_PAIRS):
        ov = content_words(q) & content_words(p)
        assert not ov, f"Pair {i} has content-word overlap {ov}: q={q!r}"


def resolve_model_dir() -> str:
    env_dir = os.environ.get("E2B_MODEL_DIR")
    if env_dir and os.path.isdir(env_dir) and glob.glob(os.path.join(env_dir, "*.safetensors")):
        return env_dir
    for pat in ("/kaggle/input/*", "/kaggle/input/*/*", "/models/*", "/persistent-storage/models/*"):
        for d in sorted(glob.glob(pat)):
            if os.path.isdir(d) and "gemma-4-e2b-it" in d and glob.glob(os.path.join(d, "*.safetensors")):
                return d
    hf_repo = os.environ.get("E2B_HF_REPO", REPO_E2B_DEFAULT)
    hf_tok = os.environ.get("HF_TOKEN") or None
    if hf_tok is None:
        tok_p = Path.home() / ".cache" / "huggingface" / "token"
        if tok_p.exists():
            hf_tok = tok_p.read_text().strip() or None
    cache_dir = os.environ.get("HF_HUB_CACHE")
    from huggingface_hub import snapshot_download
    log(f"Downloading / resolving HF repo {hf_repo} (cache_dir={cache_dir})...")
    return snapshot_download(repo_id=hf_repo, token=hf_tok, cache_dir=cache_dir)


def load_frozen_e2b(device: torch.device):
    e2b_dir = resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(e2b_dir)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    bos_id = int(tok.bos_token_id or 2)
    eos_ids = {1, 50, 106}
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for sp in ("<turn|>", "<end_of_turn>", "<eos>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_ids.add(tid)

    model = Gemma4ForConditionalGeneration.from_pretrained(
        e2b_dir, dtype=torch.bfloat16, device_map={"": str(device)},
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.vision_tower = None
    model.model.audio_tower = None
    gc.collect()
    torch.cuda.empty_cache()

    nope_mask = H1B.get_global_nope_mask(model)
    return model, tok, bos_id, eos_ids, nope_mask


def tokenize_batch(
    tok,
    texts: list[str],
    bos_id: int,
    max_len: int,
    device: torch.device,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """Tokenize right-padded `(B, S)` batch anchored with `[bos_id]`."""
    enc = tok(
        texts,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1,
        padding=False,
    )["input_ids"]
    seqs = [[bos_id] + ids for ids in enc]
    s_max = max(len(s) for s in seqs)
    pad_id = int(tok.pad_token_id or 0)
    b_ids = torch.full((len(seqs), s_max), pad_id, dtype=torch.long)
    b_mask = torch.zeros((len(seqs), s_max), dtype=torch.long)
    for i, s in enumerate(seqs):
        l = len(s)
        b_ids[i, :l] = torch.tensor(s, dtype=torch.long)
        b_mask[i, :l] = 1
    return b_ids.to(device, non_blocking=True), b_mask.to(device, non_blocking=True)


@torch.no_grad()
def encode_corpus_features_and_router(
    model,
    router: S2.NativeL14MultiVectorRouter,
    tok,
    texts: list[str],
    bos_id: int,
    nope_mask: torch.Tensor,
    max_len: int,
    batch_size: int,
    device: torch.device,
    keep_token_ids: bool = False,
) -> dict:
    """Extract Stage-2 router embeddings (`INT8` + `1-bit`) and `raw_l14_nope` baselines."""
    N = len(texts)
    rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)
    d_vecs_all = torch.empty((N, router.n_doc_slots, router.embed_dim), dtype=torch.float32, device=device)
    raw_nope_all = torch.empty((N, router.nope_dim), dtype=torch.float32, device=device)
    token_rows: list[list[int]] = [] if keep_token_ids else []

    t0 = time.perf_counter()
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        b_ids, b_mask = tokenize_batch(tok, texts[s:e], bos_id=bos_id, max_len=max_len, device=device)
        if keep_token_ids:
            lens = b_mask.sum(dim=1).cpu().tolist()
            b_cpu = b_ids.cpu().tolist()
            for r, l in zip(b_cpu, lens):
                token_rows.append(r[1:l])
        feats = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=False)
        d_vecs_all[s:e] = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
        vm = feats["valid_mask"].unsqueeze(-1).float()
        raw_mean = (feats["k_nope"] * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
        raw_nope_all[s:e] = F.normalize(raw_mean, dim=-1, eps=1e-6)
        if (s // batch_size) % 50 == 0 and e > batch_size:
            log(f"    encoded {e:,}/{N:,} docs ({time.perf_counter() - t0:.1f}s)")

    d_i8, d_sc = S2.quantize_router_int8(d_vecs_all)
    d_u8 = S2.quantize_router_1bit(d_vecs_all, rot_emb)
    enc_s = time.perf_counter() - t0
    return {
        "d_i8": d_i8,
        "d_sc": d_sc,
        "d_u8": d_u8,
        "d_vecs_fp32": d_vecs_all,
        "raw_nope": raw_nope_all,
        "rot_emb": rot_emb,
        "token_rows": token_rows,
        "encode_s": round(enc_s, 2),
    }


@torch.no_grad()
def encode_queries_features(
    model,
    router: S2.NativeL14MultiVectorRouter,
    tok,
    queries: list[str],
    bos_id: int,
    nope_mask: torch.Tensor,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    Q = len(queries)
    q_vecs_all = torch.empty((Q, router.n_query_slots, router.embed_dim), dtype=torch.float32, device=device)
    raw_q_all = torch.empty((Q, router.nope_dim), dtype=torch.float32, device=device)
    q_tok_lists: list[list[int]] = []

    for s in range(0, Q, batch_size):
        e = min(Q, s + batch_size)
        b_ids, b_mask = tokenize_batch(tok, queries[s:e], bos_id=bos_id, max_len=max_len, device=device)
        lens = b_mask.sum(dim=1).cpu().tolist()
        for r, l in zip(b_ids.cpu().tolist(), lens):
            q_tok_lists.append(r[1:l])
        feats = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=False)
        q_vecs_all[s:e] = router.encode_query(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
        vm = feats["valid_mask"].unsqueeze(-1).float()
        raw_mean = (feats["k_nope"] * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
        raw_q_all[s:e] = F.normalize(raw_mean, dim=-1, eps=1e-6)
    return {
        "q_vecs": q_vecs_all,
        "raw_q": raw_q_all,
        "q_tok_lists": q_tok_lists,
    }


def _build_native_bm25(token_rows: list[list[int]], block_len: int = 256) -> H1B.NativeGemmaTokenTLB:
    N = len(token_rows)
    arr = np.zeros((N, block_len), dtype=np.uint32)
    for i, r in enumerate(token_rows):
        n = min(len(r), block_len)
        if n > 0:
            arr[i, :n] = np.asarray(r[:n], dtype=np.uint32)
    return H1B.NativeGemmaTokenTLB(arr, top_rare_per_block=64)


def _eval_retrieval_metrics(
    score_mat: torch.Tensor,     # (Q, N) float32 on device
    gt_lists: list[set[int]],
    q_indices: list[int] | None = None,
) -> dict:
    idxs = q_indices if q_indices is not None else list(range(len(gt_lists)))
    if not idxs:
        return {"n": 0, "r1_pct": 0.0, "r5_pct": 0.0, "r16_pct": 0.0, "mrr16": 0.0}
    sub = score_mat[idxs]
    k_top = min(16, sub.shape[1])
    top_ids = torch.topk(sub, k=k_top, dim=-1).indices.cpu().tolist()
    r1 = r5 = r16 = 0
    mrr_sum = 0.0
    for q_pos, row_top in zip(idxs, top_ids):
        gts = gt_lists[q_pos]
        first_rank = None
        for rank_0, did in enumerate(row_top):
            if did in gts:
                first_rank = rank_0 + 1
                break
        if first_rank is not None:
            r16 += 1
            mrr_sum += 1.0 / float(first_rank)
            if first_rank <= 5:
                r5 += 1
            if first_rank == 1:
                r1 += 1
    n = float(len(idxs))
    return {
        "n": len(idxs),
        "r1_pct": round(100.0 * r1 / n, 2),
        "r5_pct": round(100.0 * r5 / n, 2),
        "r16_pct": round(100.0 * r16 / n, 2),
        "mrr16": round(mrr_sum / n, 4),
    }


@torch.no_grad()
def evaluate_all_5_retrievers(
    name: str,
    corpus_pack: dict,
    query_pack: dict,
    gt_lists: list[set[int]],
    tlb: H1B.NativeGemmaTokenTLB,
    device: torch.device,
    slice_indices: dict[str, list[int]] | None = None,
) -> dict:
    Q = query_pack["q_vecs"].shape[0]
    N = corpus_pack["raw_nope"].shape[0]
    q_vecs = query_pack["q_vecs"]
    raw_q = query_pack["raw_q"]
    q_toks = query_pack["q_tok_lists"]

    # 1) Raw L14 NoPE
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sc_raw = torch.matmul(raw_q, corpus_pack["raw_nope"].t())
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_raw_ms = (time.perf_counter() - t0) * 1000.0 / max(Q, 1)

    # 2) Native BM25 TLB
    bm25_rows = []
    bm25_times = []
    for qt in q_toks:
        arr_sc, ms = tlb.score_query_ids(qt)
        bm25_rows.append(torch.from_numpy(arr_sc))
        bm25_times.append(ms)
    sc_bm25 = torch.stack(bm25_rows, dim=0).to(device)
    lat_bm25_ms = float(statistics.median(bm25_times)) if bm25_times else 0.0

    # 3) Stage-2 INT8 Router (512 B/blk)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sc_int8 = S2.score_router_int8(q_vecs, corpus_pack["d_i8"], corpus_pack["d_sc"], chunk_n=8192)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_int8_ms = (time.perf_counter() - t0) * 1000.0 / max(Q, 1)

    # 4) Stage-2 1-Bit Rotated Router (64 B/blk)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sc_1bit = S2.score_router_1bit(q_vecs, corpus_pack["d_u8"], corpus_pack["rot_emb"], chunk_n=8192)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_1bit_ms = (time.perf_counter() - t0) * 1000.0 / max(Q, 1)

    # 5) Hybrid RRF (stage2_router_int8 + native_bm25)
    t0 = time.perf_counter()
    sc_rrf = torch.empty((Q, N), dtype=torch.float32, device=device)
    for qi in range(Q):
        sc_rrf[qi] = H1B.rrf_fuse_scores([sc_int8[qi], sc_bm25[qi]], weights=[1.2, 0.8], k_rrf=20.0, top_pool=256)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_rrf_ms = lat_int8_ms + lat_bm25_ms + (time.perf_counter() - t0) * 1000.0 / max(Q, 1)

    channels = {
        "raw_l14_nope": (sc_raw, lat_raw_ms),
        "native_bm25": (sc_bm25, lat_bm25_ms),
        "stage2_router_int8": (sc_int8, lat_int8_ms),
        "stage2_router_1bit": (sc_1bit, lat_1bit_ms),
        "stage2_hybrid_rrf": (sc_rrf, lat_rrf_ms),
    }

    res = {"dataset": name, "n_docs": N, "n_queries": Q, "retrievers": {}, "slices": {}}
    for cname, (mat, lms) in channels.items():
        m = _eval_retrieval_metrics(mat, gt_lists)
        m["avg_query_ms"] = round(lms, 3)
        res["retrievers"][cname] = m

    if slice_indices:
        for sname, idxs in slice_indices.items():
            res["slices"][sname] = {
                cname: _eval_retrieval_metrics(mat, gt_lists, q_indices=idxs)
                for cname, (mat, _) in channels.items()
            }
    return res


def load_real_datasets(seed: int = 202611):
    from datasets import load_dataset

    log("Loading real HF Parquet datasets (MS-MARCO triplets, Natural Questions, SciFact, SQuAD)...")
    ds_ms = load_dataset("sentence-transformers/msmarco-bm25", "triplet-hard", split="train[:14000]")
    ds_nq_tr = load_dataset("sentence-transformers/natural-questions", "pair", split="train[:10000]")
    ds_nq_ev = load_dataset("sentence-transformers/natural-questions", "pair", split="train[25000:48000]")

    train_ms = [
        (r["query"].strip(), r["positive"].strip(), r["negative"].strip())
        for r in ds_ms
        if r.get("query") and r.get("positive") and r.get("negative")
    ]
    train_nq = [
        (r["query"].strip(), r["answer"].strip())
        for r in ds_nq_tr
        if r.get("query") and r.get("answer")
    ]
    train_passages = {p for _, p, _ in train_ms} | {a for _, a in train_nq}

    # Build strict unseen 10,000-doc NQ corpus + 1,000 unseen queries
    eval_nq_docs: list[str] = []
    doc_to_id: dict[str, int] = {}
    eval_nq_pairs: list[tuple[str, int]] = []
    seen_q: set[str] = set()
    for r in ds_nq_ev:
        q = (r.get("query") or "").strip()
        a = (r.get("answer") or "").strip()
        if not q or not a or a in train_passages:
            continue
        if a not in doc_to_id:
            if len(eval_nq_docs) >= 10_000:
                continue
            doc_to_id[a] = len(eval_nq_docs)
            eval_nq_docs.append(a)
        if q not in seen_q and len(eval_nq_pairs) < 1_000:
            seen_q.add(q)
            eval_nq_pairs.append((q, doc_to_id[a]))

    # Append 40 zero-keyword paraphrase docs at indices [10000 .. 10039]
    verify_zero_overlap_pairs()
    base_idx = len(eval_nq_docs)
    para_queries = []
    para_gts: list[set[int]] = []
    for idx_off, (pq, pp) in enumerate(STRICT_ZERO_OVERLAP_PAIRS):
        eval_nq_docs.append(pp)
        para_queries.append(pq)
        para_gts.append({base_idx + idx_off})

    nq_queries = [q for q, _ in eval_nq_pairs]
    nq_gts = [{did} for _, did in eval_nq_pairs]
    low_ov_indices = [
        qi for qi, (q, did) in enumerate(eval_nq_pairs)
        if len(content_words(q) & content_words(eval_nq_docs[did])) <= 1
    ]

    # SciFact OOD retrieval
    sf_corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus")
    sf_queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    sf_qrel_ds = load_dataset("mteb/scifact", split="test")

    sf_id_to_idx: dict[str, int] = {}
    sf_docs: list[str] = []
    for row in sf_corpus_ds:
        cid = str(row["_id"])
        txt = f"{(row.get('title') or '').strip()}\n{(row.get('text') or '').strip()}".strip()
        sf_id_to_idx[cid] = len(sf_docs)
        sf_docs.append(txt)

    sf_qmap = {str(r["_id"]): str(r["text"]).strip() for r in sf_queries_ds}
    sf_rel_by_q: dict[str, set[int]] = defaultdict(set)
    for row in sf_qrel_ds:
        if float(row.get("score", 1.0)) > 0:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            if qid in sf_qmap and cid in sf_id_to_idx:
                sf_rel_by_q[qid].add(sf_id_to_idx[cid])

    sf_queries: list[str] = []
    sf_gts: list[set[int]] = []
    for qid in sorted(sf_rel_by_q.keys()):
        sf_queries.append(sf_qmap[qid])
        sf_gts.append(sf_rel_by_q[qid])

    # SQuAD validation (1,000 unique passages + 40 held-out QA items)
    sq_ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(seed)
    sq_ctx_to_id: dict[str, int] = {}
    sq_docs: list[str] = []
    sq_items: list[dict] = []
    all_sq = list(sq_ds)
    rng.shuffle(all_sq)
    for row in all_sq:
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans = row.get("answers", {}).get("text") or []
        if not ctx or not q or not ans:
            continue
        if ctx not in sq_ctx_to_id:
            if len(sq_docs) >= 1_000:
                continue
            sq_ctx_to_id[ctx] = len(sq_docs)
            sq_docs.append(ctx)
        sq_items.append({"question": q, "gt_doc_id": sq_ctx_to_id[ctx], "answers": ans})

    # Pick 40 SQuAD questions across distinct contexts
    seen_sq_did: set[int] = set()
    sq_40: list[dict] = []
    for it in sq_items:
        if it["gt_doc_id"] not in seen_sq_did:
            seen_sq_did.add(it["gt_doc_id"])
            sq_40.append(it)
            if len(sq_40) >= 40:
                break

    log(
        f"Datasets ready | train_ms={len(train_ms):,} train_nq={len(train_nq):,} | "
        f"eval_nq={len(eval_nq_docs):,} docs / {len(nq_queries):,} q (low_ov={len(low_ov_indices)}) | "
        f"scifact={len(sf_docs):,} docs / {len(sf_queries)} q | squad={len(sq_docs)} docs / {len(sq_40)} q"
    )
    return {
        "train_ms": train_ms,
        "train_nq": train_nq,
        "eval_nq_docs": eval_nq_docs,
        "nq_queries": nq_queries,
        "nq_gts": nq_gts,
        "low_ov_indices": low_ov_indices,
        "para_queries": para_queries,
        "para_gts": para_gts,
        "sf_docs": sf_docs,
        "sf_queries": sf_queries,
        "sf_gts": sf_gts,
        "sq_docs": sq_docs,
        "sq_40": sq_40,
    }


def _norm_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gts: list[str]) -> float:
    p_toks = _norm_ans(pred).split()
    if not p_toks:
        return 0.0
    best = 0.0
    for g in gts:
        g_toks = _norm_ans(g).split()
        if not g_toks:
            continue
        common = sum(min(p_toks.count(w), g_toks.count(w)) for w in set(p_toks))
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def _score_squad_pred(pred: str, gts: list[str]) -> tuple[bool, bool, float]:
    np_ = _norm_ans(pred)
    em = any(np_ == _norm_ans(g) for g in gts)
    sub = any((_norm_ans(g) in np_ and len(_norm_ans(g)) > 0) for g in gts)
    f1 = _token_f1(pred, gts)
    return em, sub, f1


def train_stage2_router(
    model,
    tok,
    bos_id: int,
    nope_mask: torch.Tensor,
    train_ms: list[tuple[str, str, str]],
    train_nq: list[tuple[str, str]],
    device: torch.device,
    steps: int = 350,
    batch_size: int = 128,
    micro_batch_size: int = 64,
    max_doc_len: int = 192,
    max_q_len: int = 48,
    seed: int = 2026,
) -> tuple[S2.NativeL14MultiVectorRouter, list[dict]]:
    rng = random.Random(seed)
    tm = YD.get_text_model(model)
    hidden_dim = int(tm.config.hidden_size)
    nope_dim = int(nope_mask.sum().item())

    router = S2.NativeL14MultiVectorRouter(
        hidden_dim=hidden_dim,
        nope_dim=nope_dim,
        mlp_dim=512,
        pool_dim=256,
        embed_dim=128,
        n_doc_slots=4,
        n_query_slots=2,
    ).to(device)

    opt = torch.optim.AdamW(router.parameters(), lr=5e-4, weight_decay=1e-2)
    warmup = min(40, steps // 5)

    def _lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(max(1, warmup))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_scale)

    def _extract_micro(b_ids: torch.LongTensor, b_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = b_ids.shape[0]
        if n <= micro_batch_size:
            f = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=False)
            return f["h_mid"], f["k_nope"].to(f["h_mid"].dtype), f["valid_mask"]
        hs, ks, ms = [], [], []
        for s0 in range(0, n, micro_batch_size):
            e0 = min(n, s0 + micro_batch_size)
            f = S2.extract_batched_l14_features(model, b_ids[s0:e0], b_mask[s0:e0], nope_mask, return_kv=False)
            hs.append(f["h_mid"])
            ks.append(f["k_nope"].to(f["h_mid"].dtype))
            ms.append(f["valid_mask"])
        return torch.cat(hs, dim=0), torch.cat(ks, dim=0), torch.cat(ms, dim=0)

    history: list[dict] = []
    t0 = time.perf_counter()
    router.train()
    n_hard_per_batch = batch_size // 2  # Mix live BM25 hard negatives directly on MS-MARCO triplets

    for st in range(1, steps + 1):
        queries: list[str] = []
        pos_docs: list[str] = []
        hard_docs: list[str] = []

        n_ms = int(round(batch_size * 0.6))
        for _ in range(n_ms):
            q, p, h = train_ms[rng.randrange(len(train_ms))]
            queries.append(q)
            pos_docs.append(p)
            if len(hard_docs) < n_hard_per_batch:
                hard_docs.append(h)
        for _ in range(batch_size - n_ms):
            q, a = train_nq[rng.randrange(len(train_nq))]
            queries.append(q)
            pos_docs.append(a)

        q_ids, q_mask = tokenize_batch(tok, queries, bos_id=bos_id, max_len=max_q_len, device=device)
        d_ids, d_mask = tokenize_batch(tok, pos_docs, bos_id=bos_id, max_len=max_doc_len, device=device)
        h_ids, h_mask = (tokenize_batch(tok, hard_docs, bos_id=bos_id, max_len=max_doc_len, device=device) if hard_docs else (None, None))

        with torch.no_grad():
            qh, qk, qvm = _extract_micro(q_ids, q_mask)
            dh, dk, dvm = _extract_micro(d_ids, d_mask)
            hh, hk, hvm = _extract_micro(h_ids, h_mask) if h_ids is not None else (None, None, None)

        opt.zero_grad()
        q_vecs = router.encode_query(qh, qk, qvm)
        d_pos = router.encode_doc(dh, dk, dvm)
        d_hard = router.encode_doc(hh, hk, hvm) if hh is not None else None

        loss, info = router.compute_contrastive_loss(q_vecs, d_pos, d_hard=d_hard, mem_queue=None, div_weight=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

        if st == 1 or st % 50 == 0 or st == steps:
            el = time.perf_counter() - t0
            row = {"step": st, "elapsed_s": round(el, 1), **{k: round(v, 4) for k, v in info.items()}}
            history.append(row)
            log(
                f"  [TRAIN {st:4d}/{steps}] nce={info['loss_nce']:.3f} | div={info['loss_div']:.4f} | "
                f"inbatch_acc={info['inbatch_acc']*100:5.1f}% | scale={info['logit_scale']:.1f} | {el:.1f}s"
            )

    router.eval()
    return router, history


@torch.no_grad()
def run_squad_nvme_kv_pagein_eval(
    model,
    router: S2.NativeL14MultiVectorRouter,
    tok,
    bos_id: int,
    eos_ids: set[int],
    nope_mask: torch.Tensor,
    sq_docs: list[str],
    sq_40: list[dict],
    device: torch.device,
    store_dir: str = "/tmp/stage2_squad_kv_store",
) -> dict:
    """Eval 3: Archive 1,000 real SQuAD passages as frozen 3-bit TurboQuant NVMe blocks,
    retrieve top-4 per query via Stage-2 INT8 router, and compare:
      (a) Closed-book E2B
      (b) Stage-2 Direct NVMe Frozen-KV Page-In -> Stage-1 Fused Triton Attention (ZERO re-prefill!)
      (c) Raw-Text Re-Prefill Oracle
    """
    log("Running Eval 3 (SQuAD NVMe 3-Bit Frozen-KV Page-In vs Re-Prefill across 1,000 docs)...")
    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2048)
    store = S2.NVMeTurboQuantKVStore(store_dir, cache.codecs)
    store.cleanup()
    store = S2.NVMeTurboQuantKVStore(store_dir, cache.codecs)

    # Archive opening chat header as block_id=-1 so paged KV carries clean Gemma-4 user-turn framing
    sentinel = "<<<SQ_SLOT>>>"
    shell = f"Answer using ONLY the exact short span from the archive below.\n--- ARCHIVE ---\n{sentinel}"
    try:
        shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False)
    pre_txt, _ = shell_txt.split(sentinel, 1)
    hdr_ids = tok.encode(pre_txt, add_special_tokens=False)
    if not hdr_ids or hdr_ids[0] != bos_id:
        hdr_ids = [bos_id] + hdr_ids
    h_tens = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    h_feat = S2.extract_batched_l14_features(model, h_tens, torch.ones_like(h_tens), nope_mask, return_kv=True)
    store.archive_block(-1, h_feat["kv_global_pre"], row_idx=0, valid_len=len(hdr_ids))

    try:
        close_txt = tok.apply_chat_template([{"role": "user", "content": "Q_HERE"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        close_txt = tok.apply_chat_template([{"role": "user", "content": "Q_HERE"}], tokenize=False, add_generation_prompt=True)
    c_pre, c_post = close_txt.split("Q_HERE", 1)

    # Encode and archive all 1,000 SQuAD passages cleanly
    N = len(sq_docs)
    doc_raw_toks: list[list[int]] = []
    d_vecs = torch.empty((N, router.n_doc_slots, router.embed_dim), dtype=torch.float32, device=device)
    t_arch0 = time.perf_counter()
    bs_arch = 32
    max_sq_doc_tok = 384
    formatted_docs = [f"[Passage {i}]\n{d}\n" for i, d in enumerate(sq_docs)]
    for s in range(0, N, bs_arch):
        e = min(N, s + bs_arch)
        b_ids, b_mask = tokenize_batch(tok, formatted_docs[s:e], bos_id=bos_id, max_len=max_sq_doc_tok, device=device)
        feats = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=True)
        d_vecs[s:e] = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
        lens = b_mask.sum(dim=1).cpu().tolist()
        ids_cpu = b_ids.cpu().tolist()
        for row_i, l in enumerate(lens):
            s0 = 1 if l > 1 else 0
            doc_raw_toks.append(ids_cpu[row_i][s0:l])
            store.archive_block(s + row_i, feats["kv_global_pre"], row_idx=row_i, valid_len=l, start_idx=s0)
    archive_s = round(time.perf_counter() - t_arch0, 2)

    d_i8, d_sc = S2.quantize_router_int8(d_vecs)
    q_pack = encode_queries_features(model, router, tok, [it["question"] for it in sq_40], bos_id, nope_mask, 64, 32, device)
    sc_mat = S2.score_router_int8(q_pack["q_vecs"], d_i8, d_sc, chunk_n=2048)
    top4_lists = torch.topk(sc_mat, k=4, dim=-1).indices.cpu().tolist()

    stats = {
        "n_corpus_docs": N,
        "archive_1k_kv_s": archive_s,
        "n_questions": len(sq_40),
        "top4_retrieval_hits": 0,
        "closed_book": {"em": 0, "sub": 0, "f1": [], "lat_ms": []},
        "nvme_kv_page_in": {"em": 0, "sub": 0, "f1": [], "disk_ms": [], "page_in_ms": [], "q_gen_ms": [], "tot_ms": [], "paged_tokens": []},
        "raw_text_reprefill": {"em": 0, "sub": 0, "f1": [], "tot_ms": []},
        "top4_hit_subset": {"nvme_em": 0, "nvme_sub": 0, "oracle_em": 0, "oracle_sub": 0, "n": 0},
    }

    for qi, it in enumerate(sq_40):
        qtxt = it["question"]
        gts = it["answers"]
        top4 = top4_lists[qi]
        is_hit = (it["gt_doc_id"] in top4)
        stats["top4_retrieval_hits"] += int(is_hit)

        # (a) Closed-book
        cb_str = f"{c_pre}Answer concisely in as few words as possible.\nQuestion: {qtxt}{c_post}"
        cb_ids = torch.tensor([tok.encode(cb_str, add_special_tokens=False)], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        cb_res = TTQ.chunked_prefill_and_generate_triton(model, cb_ids, chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
        cb_ms = (time.perf_counter() - t0) * 1000.0
        cb_pred = tok.decode(cb_res["generated_ids"], skip_special_tokens=True).strip()
        em, sub, f1 = _score_squad_pred(cb_pred, gts)
        stats["closed_book"]["em"] += int(em)
        stats["closed_book"]["sub"] += int(sub)
        stats["closed_book"]["f1"].append(f1)
        stats["closed_book"]["lat_ms"].append(cb_ms)

        # Query suffix ids (appended after archived doc context)
        q_suffix = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nConcise exact answer:{c_post}"
        q_suf_ids = torch.tensor([tok.encode(q_suffix, add_special_tokens=False)], dtype=torch.long, device=device)

        # (b) Direct NVMe Frozen-KV Page-In + Triton Decode
        p_info = store.page_in_blocks_to_triton_cache(model, [-1] + top4, cache)
        t_q0 = time.perf_counter()
        kv_res = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
        q_gen_ms = (time.perf_counter() - t_q0) * 1000.0
        kv_tot_ms = p_info["disk_read_ms"] + p_info["page_in_ms"] + q_gen_ms
        kv_pred = tok.decode(kv_res["generated_ids"], skip_special_tokens=True).strip()
        kv_em, kv_sub, kv_f1 = _score_squad_pred(kv_pred, gts)
        stats["nvme_kv_page_in"]["em"] += int(kv_em)
        stats["nvme_kv_page_in"]["sub"] += int(kv_sub)
        stats["nvme_kv_page_in"]["f1"].append(kv_f1)
        stats["nvme_kv_page_in"]["disk_ms"].append(p_info["disk_read_ms"])
        stats["nvme_kv_page_in"]["page_in_ms"].append(p_info["page_in_ms"])
        stats["nvme_kv_page_in"]["q_gen_ms"].append(q_gen_ms)
        stats["nvme_kv_page_in"]["tot_ms"].append(kv_tot_ms)
        stats["nvme_kv_page_in"]["paged_tokens"].append(p_info["paged_tokens"])

        # (c) Raw-Text Re-Prefill Oracle (same retrieved docs, re-tokenized & re-prefilled from scratch)
        oracle_seq = list(hdr_ids)
        for bid in top4:
            oracle_seq.extend(doc_raw_toks[bid])
        oracle_seq.extend(q_suf_ids[0].tolist())
        or_tens = torch.tensor([oracle_seq], dtype=torch.long, device=device)
        t_o0 = time.perf_counter()
        or_res = TTQ.chunked_prefill_and_generate_triton(model, or_tens, chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
        or_ms = (time.perf_counter() - t_o0) * 1000.0
        or_pred = tok.decode(or_res["generated_ids"], skip_special_tokens=True).strip()
        or_em, or_sub, or_f1 = _score_squad_pred(or_pred, gts)
        stats["raw_text_reprefill"]["em"] += int(or_em)
        stats["raw_text_reprefill"]["sub"] += int(or_sub)
        stats["raw_text_reprefill"]["f1"].append(or_f1)
        stats["raw_text_reprefill"]["tot_ms"].append(or_ms)

        if is_hit:
            stats["top4_hit_subset"]["n"] += 1
            stats["top4_hit_subset"]["nvme_em"] += int(kv_em)
            stats["top4_hit_subset"]["nvme_sub"] += int(kv_sub)
            stats["top4_hit_subset"]["oracle_em"] += int(or_em)
            stats["top4_hit_subset"]["oracle_sub"] += int(or_sub)

        if (qi + 1) % 10 == 0 or (qi + 1) == len(sq_40):
            log(
                f"    SQuAD {qi + 1}/{len(sq_40)} | top4_hits={stats['top4_retrieval_hits']} | "
                f"nvme_sub={stats['nvme_kv_page_in']['sub']} | oracle_sub={stats['raw_text_reprefill']['sub']}"
            )

    store.cleanup()
    nq = float(len(sq_40))
    n_hit = max(1, stats["top4_hit_subset"]["n"])
    return {
        "n_corpus_docs": N,
        "archive_1k_kv_s": archive_s,
        "n_questions": len(sq_40),
        "stage2_top4_recall_pct": round(100.0 * stats["top4_retrieval_hits"] / nq, 1),
        "closed_book": {
            "em_pct": round(100.0 * stats["closed_book"]["em"] / nq, 1),
            "sub_pct": round(100.0 * stats["closed_book"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(stats["closed_book"]["f1"]), 1),
            "median_ms": round(statistics.median(stats["closed_book"]["lat_ms"]), 1),
        },
        "nvme_kv_page_in": {
            "em_pct": round(100.0 * stats["nvme_kv_page_in"]["em"] / nq, 1),
            "sub_pct": round(100.0 * stats["nvme_kv_page_in"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(stats["nvme_kv_page_in"]["f1"]), 1),
            "median_disk_ms": round(statistics.median(stats["nvme_kv_page_in"]["disk_ms"]), 1),
            "median_page_in_ms": round(statistics.median(stats["nvme_kv_page_in"]["page_in_ms"]), 1),
            "median_q_gen_ms": round(statistics.median(stats["nvme_kv_page_in"]["q_gen_ms"]), 1),
            "median_total_ms": round(statistics.median(stats["nvme_kv_page_in"]["tot_ms"]), 1),
            "median_paged_tokens": int(statistics.median(stats["nvme_kv_page_in"]["paged_tokens"])),
        },
        "raw_text_reprefill": {
            "em_pct": round(100.0 * stats["raw_text_reprefill"]["em"] / nq, 1),
            "sub_pct": round(100.0 * stats["raw_text_reprefill"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(stats["raw_text_reprefill"]["f1"]), 1),
            "median_total_ms": round(statistics.median(stats["raw_text_reprefill"]["tot_ms"]), 1),
        },
        "on_top4_retrieved_subset": {
            "n": stats["top4_hit_subset"]["n"],
            "nvme_kv_em_pct": round(100.0 * stats["top4_hit_subset"]["nvme_em"] / n_hit, 1),
            "nvme_kv_sub_pct": round(100.0 * stats["top4_hit_subset"]["nvme_sub"] / n_hit, 1),
            "oracle_em_pct": round(100.0 * stats["top4_hit_subset"]["oracle_em"] / n_hit, 1),
            "oracle_sub_pct": round(100.0 * stats["top4_hit_subset"]["oracle_sub"] / n_hit, 1),
        },
    }


@torch.no_grad()
def benchmark_1b_router_index(
    real_d_u8: torch.Tensor,         # (~10K, 4, 16) uint8 on device
    real_d_vecs: torch.Tensor,       # (~10K, 4, 128) float32 on device
    rot_emb: TQ.FastRandomOrthogonal,
    q_sample: torch.Tensor,          # (50, 2, 128)
    device: torch.device,
) -> dict:
    """Eval 4: Benchmark `TwoLevelIVFRouterIndex` across 1,953,125 blocks (~1B tokens @ 512 tok/blk)."""
    n_target_blocks = 1_953_125
    n_base = real_d_u8.shape[0]
    reps = (n_target_blocks // n_base) + 1
    big_u8 = real_d_u8.repeat(reps, 1, 1)[:n_target_blocks].contiguous()
    means_base = rot_emb.forward(real_d_vecs).mean(dim=1).to(torch.float16)
    big_means = means_base.repeat(reps, 1)[:n_target_blocks].contiguous()

    t_b0 = time.perf_counter()
    idx = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(big_u8, big_means, n_lists=2048, n_iters=5, sample_n=65536)
    if device.type == "cuda":
        torch.cuda.synchronize()
    build_s = round(time.perf_counter() - t_b0, 2)

    lats = []
    # Warmup
    _ = idx.search(q_sample[0], rot_emb, n_probe=64, top_k=16)
    for qi in range(min(50, q_sample.shape[0])):
        _, lms = idx.search(q_sample[qi], rot_emb, n_probe=64, top_k=16)
        lats.append(lms)
    res = {
        "n_blocks": n_target_blocks,
        "virtual_tokens": n_target_blocks * 512,
        "bytes_per_block": 64,
        "index_vram_mib": idx.memory_mib(),
        "build_s": build_s,
        "n_lists": 2048,
        "n_probe": 64,
        "median_search_ms": round(statistics.median(lats), 3),
        "p95_search_ms": round(sorted(lats)[int(0.95 * len(lats))], 3),
    }
    del idx, big_u8, big_means
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_stage2(out_dir: str | Path, steps: int = 350, batch_size: int = 128) -> dict:
    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    verify_zero_overlap_pairs()

    data = load_real_datasets()
    model, tok, bos_id, eos_ids, nope_mask = load_frozen_e2b(device)
    log(f"Loaded frozen Gemma-4-E2B on {torch.cuda.get_device_name(0)} | nope_dim={int(nope_mask.sum().item())}")

    # 1) Train Stage-2 Contrastive Multi-Vector Router on MS-MARCO + NQ
    router, train_hist = train_stage2_router(
        model, tok, bos_id, nope_mask,
        data["train_ms"], data["train_nq"],
        device=device, steps=steps, batch_size=batch_size,
    )
    q_state, int8_mib = router.export_int8_state()
    ckpt_path = out_p / "stage2_l14_router_e2b.pt"
    torch.save({
        "state_dict_fp32": {k: v.cpu() for k, v in router.state_dict().items()},
        "state_dict_int8": q_state,
        "int8_mib": int8_mib,
        "config": {
            "hidden_dim": router.hidden_dim,
            "nope_dim": router.nope_dim,
            "pool_dim": router.pool_dim,
            "embed_dim": router.embed_dim,
            "n_doc_slots": router.n_doc_slots,
            "n_query_slots": router.n_query_slots,
        },
    }, ckpt_path)
    log(f"Saved router weights -> {ckpt_path} (INT8={int8_mib} MiB)")

    # 2) Eval 1 + Eval 2b: Held-out 10,040-doc NQ + Strict Zero-Keyword Paraphrase
    log("Encoding Eval 1 (10,040 NQ + Zero-Overlap Paraphrase docs)...")
    nq_pack = encode_corpus_features_and_router(
        model, router, tok, data["eval_nq_docs"], bos_id, nope_mask,
        max_len=256, batch_size=64, device=device, keep_token_ids=True,
    )
    nq_tlb = _build_native_bm25(nq_pack["token_rows"], block_len=256)
    nq_q_pack = encode_queries_features(model, router, tok, data["nq_queries"], bos_id, nope_mask, 64, 64, device)
    eval1 = evaluate_all_5_retrievers(
        "nq_unseen_10k", nq_pack, nq_q_pack, data["nq_gts"], nq_tlb, device,
        slice_indices={"low_overlap_le1": data["low_ov_indices"]},
    )
    log(f"  [EVAL 1 NQ-10K] raw={eval1['retrievers']['raw_l14_nope']['r16_pct']}% | bm25={eval1['retrievers']['native_bm25']['r16_pct']}% | int8={eval1['retrievers']['stage2_router_int8']['r16_pct']}% | 1bit={eval1['retrievers']['stage2_router_1bit']['r16_pct']}% | rrf={eval1['retrievers']['stage2_hybrid_rrf']['r16_pct']}%")

    para_q_pack = encode_queries_features(model, router, tok, data["para_queries"], bos_id, nope_mask, 64, 40, device)
    eval2b = evaluate_all_5_retrievers(
        "strict_zero_overlap_40_in_10k", nq_pack, para_q_pack, data["para_gts"], nq_tlb, device,
    )
    log(f"  [EVAL 2b 0-KW PARA] raw={eval2b['retrievers']['raw_l14_nope']['r16_pct']}% | bm25={eval2b['retrievers']['native_bm25']['r16_pct']}% | int8={eval2b['retrievers']['stage2_router_int8']['r16_pct']}% | 1bit={eval2b['retrievers']['stage2_router_1bit']['r16_pct']}%")

    # 3) Eval 4: 1B-token (1,953,125 blocks) TwoLevelIVFRouterIndex using real NQ encodings
    eval4 = benchmark_1b_router_index(nq_pack["d_u8"], nq_pack["d_vecs_fp32"], nq_pack["rot_emb"], nq_q_pack["q_vecs"], device)
    log(f"  [EVAL 4 1B INDEX] {eval4['n_blocks']:,} blks | {eval4['index_vram_mib']} MiB VRAM | med={eval4['median_search_ms']} ms")
    del nq_pack, nq_q_pack, para_q_pack, nq_tlb
    gc.collect(); torch.cuda.empty_cache()

    # 4) Eval 2a: Out-of-Domain SciFact (5,183 abstracts, 300 test queries)
    log("Encoding Eval 2a (mteb/scifact 5,183 abstracts, OOD zero-shot)...")
    sf_pack = encode_corpus_features_and_router(
        model, router, tok, data["sf_docs"], bos_id, nope_mask,
        max_len=384, batch_size=32, device=device, keep_token_ids=True,
    )
    sf_tlb = _build_native_bm25(sf_pack["token_rows"], block_len=384)
    sf_q_pack = encode_queries_features(model, router, tok, data["sf_queries"], bos_id, nope_mask, 64, 64, device)
    eval2a = evaluate_all_5_retrievers("mteb_scifact_ood", sf_pack, sf_q_pack, data["sf_gts"], sf_tlb, device)
    log(f"  [EVAL 2a SCIFACT OOD] raw={eval2a['retrievers']['raw_l14_nope']['r16_pct']}% | bm25={eval2a['retrievers']['native_bm25']['r16_pct']}% | int8={eval2a['retrievers']['stage2_router_int8']['r16_pct']}% | rrf={eval2a['retrievers']['stage2_hybrid_rrf']['r16_pct']}%")
    del sf_pack, sf_q_pack, sf_tlb
    gc.collect(); torch.cuda.empty_cache()

    # 5) Eval 3: SQuAD Real NVMe 3-Bit Frozen-KV Page-In vs Re-Prefill
    eval3 = run_squad_nvme_kv_pagein_eval(
        model, router, tok, bos_id, eos_ids, nope_mask, data["sq_docs"], data["sq_40"], device,
    )
    log(f"  [EVAL 3 SQUAD NVMe KV] top4={eval3['stage2_top4_recall_pct']}% | closed={eval3['closed_book']['sub_pct']}% | nvme_kv={eval3['nvme_kv_page_in']['sub_pct']}% ({eval3['nvme_kv_page_in']['median_total_ms']}ms) | oracle={eval3['raw_text_reprefill']['sub_pct']}% ({eval3['raw_text_reprefill']['median_total_ms']}ms)")

    results = {
        "stage": "stage2_contrastive_l14_nope_router",
        "gpu": torch.cuda.get_device_name(0),
        "router_params": sum(p.numel() for p in router.parameters()),
        "router_int8_mib": int8_mib,
        "train_config": {"steps": steps, "batch_size": batch_size, "variant": "v2_shared_trunk_live_sym_nce", "datasets": ["msmarco-bm25:14k", "natural-questions:10k"]},
        "train_history": train_hist,
        "eval1_nq_10k": eval1,
        "eval2a_scifact_ood": eval2a,
        "eval2b_zero_keyword_paraphrase": eval2b,
        "eval3_squad_nvme_kv_pagein": eval3,
        "eval4_1b_token_index": eval4,
        "wall_s": round(time.time() - t_start, 1),
    }
    res_p = out_p / "stage2_nope_router_results.json"
    res_p.write_text(json.dumps(results, indent=2))
    log(f"[STAGE 2 DONE] wall={results['wall_s']}s | saved {res_p}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/stage2_router_out")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    run_stage2(args.out_dir, steps=args.steps, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
