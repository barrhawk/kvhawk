"""Zero-PyTorch pure-Python parity, LaTeX syntax, citation, and hygiene tests for paper/."""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
MD_PATH = PAPER_DIR / "kvhawk_whitepaper.md"
TEX_PATH = PAPER_DIR / "kvhawk_whitepaper.tex"
BIB_PATH = PAPER_DIR / "references.bib"
RESULTS_DIR = REPO_ROOT / "results"


def _load_json(name: str) -> dict:
    p = RESULTS_DIR / name
    assert p.is_file(), f"Missing canonical report JSON: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def _tex_num_variants(val: str) -> tuple[str, ...]:
    """Return plain (`13,405`, `53.0%`, `441.31 ms`) and LaTeX (`13{,}405`, `53.0\\%`, `441.31\\text{ ms}`) variants."""
    variants = [val]
    for plain, latex in ((",", "{,}"), ("%", "\\%"), (" ms", "\\text{ ms}")):
        variants += [v.replace(plain, latex) for v in variants if plain in v]
    return tuple(dict.fromkeys(variants))


def _assert_in_both(md: str, tex: str, plain_token: str, *, label: str) -> None:
    assert plain_token in md, f"Markdown whitepaper missing {label}: {plain_token!r}"
    variants = _tex_num_variants(plain_token)
    assert any(v in tex for v in variants), f"LaTeX whitepaper missing {label}: expected one of {variants}"


def test_whitepaper_files_exist_and_structure() -> None:
    for p in (MD_PATH, TEX_PATH, BIB_PATH):
        assert p.is_file(), f"Missing whitepaper file: {p}"
        assert p.stat().st_size > 2000, f"Whitepaper file unexpectedly small: {p}"

    md = MD_PATH.read_text(encoding="utf-8")
    tex = TEX_PATH.read_text(encoding="utf-8")

    # Required title & sections
    title = "KVHawk: A Copy-on-Write Virtual Memory and Mutable Worldstate Engine for Agentic LLMs"
    assert title in md
    assert title in tex
    for heading in (
        "## Abstract",
        "## 1. Introduction",
        "## 2. Virtual Memory Storage",
        "## 3. Local",
        "## 4. Open System-1",
        "## 5. Multi-Tenant",
        "## 6. Empirical Evaluation",
        "## 7. Honest Misses",
    ):
        assert heading in md, f"Missing Markdown section: {heading}"

    assert "\\documentclass" in tex
    assert "\\begin{document}" in tex
    assert "\\end{document}" in tex
    assert "\\begin{abstract}" in tex
    assert "\\end{abstract}" in tex
    assert "\\bibliography{references}" in tex


def test_latex_balanced_environments_braces_and_citations() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Strip LaTeX comments (unescaped %)
    clean_lines = []
    for ln in tex.splitlines():
        m = re.search(r"(?<!\\)%", ln)
        clean_lines.append(ln[: m.start()] if m else ln)
    clean_tex = "\n".join(clean_lines)

    # 2. Check balanced \begin{env} / \end{env}
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", clean_tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Unbalanced LaTeX environment: got \\end{{{env}}}, stack={stack}"
            stack.pop()
    assert not stack, f"Unclosed LaTeX environments: {stack}"

    # 3. Check balanced unescaped braces { }
    depth = 0
    i = 0
    n = len(clean_tex)
    while i < n:
        ch = clean_tex[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Negative brace depth in kvhawk_whitepaper.tex"
        i += 1
    assert depth == 0, f"Unbalanced braces in kvhawk_whitepaper.tex (final depth={depth})"

    # 4. Every cited key in .tex must exist in references.bib AND zero orphan BibTeX entries
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    assert len(bib_keys) >= 18, f"Expected >= 18 BibTeX entries, got {len(bib_keys)}"

    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]+)\}", clean_tex):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    assert cited_keys, "No citations found in kvhawk_whitepaper.tex"
    missing_bib = sorted(cited_keys - bib_keys)
    assert not missing_bib, f"Citations missing from paper/references.bib: {missing_bib}"
    orphan_bib = sorted(bib_keys - cited_keys)
    assert not orphan_bib, f"Uncited orphan entries in paper/references.bib: {orphan_bib}"

    # 5. Layout & math-bolding hygiene in .tex
    assert "\\usepackage{graphicx}" in clean_tex, "Missing \\usepackage{graphicx} for wide table scaling"
    assert clean_tex.count("\\resizebox{\\textwidth}{!}") >= 3, "Wide 8-col tables should be wrapped in \\resizebox"
    assert "\\mathbf{\\text{" not in clean_tex, "Use \\textbf{...} instead of \\mathbf{\\text{...}} in LaTeX"

    # 6. Every arXiv ID in Markdown body must appear in Markdown References AND references.bib
    md = MD_PATH.read_text(encoding="utf-8")
    assert "## References" in md
    md_body, md_refs = md.split("## References", 1)
    body_arxiv = set(re.findall(r"arXiv:(\d{4}\.\d{5})", md_body))
    assert body_arxiv, "No arXiv IDs found in Markdown body"
    missing_md_refs = sorted(aid for aid in body_arxiv if aid not in md_refs)
    assert not missing_md_refs, f"arXiv IDs cited in .md body but missing from ## References: {missing_md_refs}"
    missing_bib_ids = sorted(aid for aid in body_arxiv if aid not in bib)
    assert not missing_bib_ids, f"arXiv IDs cited in .md body but missing from references.bib: {missing_bib_ids}"

    # Verify key 2026 arXiv IDs are present in references.bib
    for arxiv_id in (
        "2611.07025",
        "2606.17107",
        "2611.23035",
        "2611.25813",
        "2611.30027",
        "2611.32423",
        "2611.10240",
        "2611.02230",
        "2611.25945",
        "2611.25112",
        "2611.28171",
        "2611.28833",
        "2610.15509",
        "2608.03893",
    ):
        assert arxiv_id in bib, f"Expected verified arXiv ID {arxiv_id} in paper/references.bib"


def test_whitepaper_zero_hygiene_leaks() -> None:
    patterns = [
        ("local_linux_home", re.compile(r"/" + "home/" + r"(?!kvhawk\b|runner\b|ubuntu\b)[A-Za-z0-9._-]+/")),
        ("local_macos_home", re.compile(r"/" + "Users/" + r"[A-Za-z0-9._-]+/")),
        ("local_win_home", re.compile(r"[A-Za-z]:\\" + "Users\\" + r"[A-Za-z0-9._-]+\\")),
        ("tailscale_ip", re.compile(r"\b100\.68\.\d+\.\d+\b")),
        ("aws_key", re.compile(r"\b" + "AKIA" + r"[0-9A-Z]{16}\b")),
        ("github_pat", re.compile(r"\b(?:" + "ghp_" + r"[A-Za-z0-9]{30,}|" + "github_pat_" + r"[A-Za-z0-9_]{20,})\b")),
        ("openai_key", re.compile(r"\b" + "sk-" + r"(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
        ("hf_token", re.compile(r"\b" + "hf_" + r"[A-Za-z0-9]{24,}\b")),
        ("pem_key", re.compile(r"-----BEGIN " + r"(?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ]
    for p in (MD_PATH, TEX_PATH, BIB_PATH):
        text = p.read_text(encoding="utf-8")
        for name, rx in patterns:
            assert not rx.search(text), f"Hygiene leak ({name}) detected in {p}"


def test_whitepaper_exact_parity_with_canonical_json_reports() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    tex = TEX_PATH.read_text(encoding="utf-8")

    # 1. v0.6.0 local_26b_system1_report.json
    r60 = _load_json("local_26b_system1_report.json")
    pa60 = r60["part_a_quantization_cuda_graph_lowram"]
    pb60 = r60["part_b_system1_judge_erratum_gateway"]

    e2b_pure3b = f"{pa60['e2b_lowram_ab']['repack_128k_1layer_ms']['pure3b_lloyd_max']:.2f}"
    e2b_2bqjl = f"{pa60['e2b_lowram_ab']['repack_128k_1layer_ms']['2b_qjl']:.2f}"
    _assert_in_both(md, tex, e2b_pure3b, label="v0.6.0 E2B pure3b repack ms")
    _assert_in_both(md, tex, e2b_2bqjl, label="v0.6.0 E2B 2b_qjl repack ms")

    s300 = pb60["agent_decision_300"]
    _assert_in_both(md, tex, f"{s300['test_accuracy'] * 100:.2f}", label="v0.6.0 300-case acc")
    _assert_in_both(md, tex, f"{s300['test_ece_calibrated']:.5f}", label="v0.6.0 300-case cal ECE")
    _assert_in_both(md, tex, f"{s300['calibrated_temperature']:.4f}", label="v0.6.0 cal temp T*")

    err = pb60["salient_erratum_ab"]
    _assert_in_both(md, tex, f"{err['ab_conflict_suite']['accuracy_none'] * 100:.2f}", label="conflict60 none")
    _assert_in_both(md, tex, f"{err['ab_conflict_suite']['accuracy_dry'] * 100:.2f}", label="conflict60 dry")
    _assert_in_both(md, tex, f"{err['unseen64']['accuracy_dry'] * 100:.2f}", label="unseen64 dry")

    gw = pb60["managed_hybrid_100turn"]
    _assert_in_both(md, tex, f"{gw['managed_token_cut_pct']:.3f}", label="gateway token cut pct")
    _assert_in_both(md, tex, f"{gw['managed_tokens_baseline']:,}", label="gateway baseline tokens")
    _assert_in_both(md, tex, f"{gw['managed_tokens_hybrid']:,}", label="gateway hybrid tokens")

    # 2. v0.6.1 v061_l4_kernel_polish_report.json
    r61 = _load_json("v061_l4_kernel_polish_report.json")
    cfgs61 = r61["before_after_decode_configs"]
    for cname in ("cfg_A", "cfg_B", "cfg_C_untied", "cfg_C_tied"):
        c = cfgs61[cname]
        _assert_in_both(md, tex, f"{c['v061_1x1_tok_s']:.2f}", label=f"v0.6.1 {cname} 1x1 tok/s")
        _assert_in_both(md, tex, f"{c['v061_adaptive_k_tok_s']:.2f}", label=f"v0.6.1 {cname} adaptive-K tok/s")
        _assert_in_both(md, tex, f"{c['v061_weight_gib']:.4f}", label=f"v0.6.1 {cname} weight GiB")

    j61 = r61["before_after_judge_32k_pool0"]
    _assert_in_both(md, tex, f"{j61['v061_1q_p50_ms']:.3f}", label="v0.6.1 1q 32K ms")
    _assert_in_both(md, tex, f"{j61['v061_16q_total_p50_ms']:.3f}", label="v0.6.1 16q 32K ms")
    _assert_in_both(md, tex, f"{j61['v061_16q_per_q_p50_ms']:.3f}", label="v0.6.1 16q per-q ms")
    _assert_in_both(md, tex, f"{j61['16q_speedup_vs_v060_pass1']:.3f}", label="v0.6.1 16q speedup vs pass1")

    # 3. v0.7.0 v070_frontier_silicon_report.json
    r70 = _load_json("v070_frontier_silicon_report.json")
    tr70 = r70["live_l4_proof"]["tracks"]
    t2 = tr70["track2_latent_l8_hop"]
    _assert_in_both(md, tex, f"{t2['heldout_latent_dense']['recall_at_5']:.4f}", label="v0.7.0 Track2 R@5")
    _assert_in_both(md, tex, f"{t2['latency_vs_text_hop']['latent_l8_hop_ms_p50']:.5f}", label="v0.7.0 Track2 hop ms")
    _assert_in_both(md, tex, f"{t2['latency_vs_text_hop']['speedup_vs_text_hop_x']:,.2f}", label="v0.7.0 Track2 speedup")
    _assert_in_both(md, tex, f"{t2['artifact']['total_bytes']:,}", label="v0.7.0 Track2 artifact bytes")

    t3 = tr70["track3_cuda_kv_lsm_compactor"]
    _assert_in_both(md, tex, f"{int(round(t3['swap_pool0_slab_p50_ns'])):,}", label="v0.7.0 Track3 swap p50 ns")
    _assert_in_both(md, tex, f"{t3['foreground_reader_total_reads']:,}", label="v0.7.0 Track3 reader reads")

    t4 = tr70["track4_real_gemma4_attestation_sentinel"]
    _assert_in_both(md, tex, f"{t4['sentinel_heldout_benchmark']['auroc']:.6f}", label="v0.7.0 Track4 AUROC")
    _assert_in_both(md, tex, f"{t4['sentinel_heldout_benchmark']['scan_64blocks_p50_ms']:.4f}", label="v0.7.0 Track4 scan ms")

    # Track 1A Pass 4 numbers (sweep['gemma4_neox'] & ['prefix'])
    t1a_neox = tr70["track1a_single_row_triton_sm89"]["sweep"]["gemma4_neox"]
    for kv_len in ("8192", "32768", "65536", "131072"):
        row = t1a_neox[kv_len]
        _assert_in_both(md, tex, f"{row['single_row_triton_p50_ms']:.4f}", label=f"v0.7.0 Track1A neox {kv_len} ms")
        _assert_in_both(md, tex, f"{row['speedup_vs_dual_sdpa_x']:.3f}", label=f"v0.7.0 Track1A neox {kv_len} vs SDPA")

    # Track 1B partial-128 & BF16 sink guard
    t1b_k = tr70["track1b_single_row_3bit_and_sinks"]["gemma4_e2b_real_k_stream"]
    t1b_v = tr70["track1b_single_row_3bit_and_sinks"]["gemma4_e2b_real_v_stream"]
    _assert_in_both(md, tex, f"{t1b_k['naive_full_double_quant_cos']:.6f}", label="v0.7.0 Track1B naive cos")
    _assert_in_both(md, tex, f"{t1b_k['partial_rot16_cos']:.6f}", label="v0.7.0 Track1B rot16 cos")
    _assert_in_both(md, tex, f"{t1b_k['unguarded_3bit_sink_k_max_abs_err']:.4f}", label="v0.7.0 Track1B E2B K-stream K sink err")
    _assert_in_both(md, tex, f"{t1b_k['unguarded_3bit_sink_v_max_abs_err']:.4f}", label="v0.7.0 Track1B E2B K-stream V sink err")
    _assert_in_both(md, tex, f"{t1b_v['unguarded_3bit_sink_v_max_abs_err']:.4f}", label="v0.7.0 Track1B E2B V-stream sink err")

    # Track 1C FCA stair schedule
    t1c = tr70["track1c_fca_stair_32k_cuda"]
    _assert_in_both(md, tex, f"{t1c['cuda_p50_ms']:,.2f}", label="v0.7.0 Track1C FCA p50 ms")
    _assert_in_both(md, tex, f"{t1c['base_pos']:,}", label="v0.7.0 Track1C base_pos")

    # 4. v0.5.2 longbench_v2_killshot_report.json
    r52 = _load_json("longbench_v2_killshot_report.json")
    pa52 = r52["results"]["per_arm"]
    _assert_in_both(md, tex, f"{pa52['arm3']['overall_acc']:.1f}", label="v0.5.2 Arm 3 overall")
    _assert_in_both(md, tex, f"{pa52['arm1']['overall_acc']:.1f}", label="v0.5.2 Arm 1 overall")
    _assert_in_both(md, tex, f"{pa52['arm2']['overall_acc']:.1f}", label="v0.5.2 Arm 2 overall")
    _assert_in_both(md, tex, f"{pa52['arm0']['overall_acc']:.1f}", label="v0.5.2 Arm 0 overall")
    _assert_in_both(md, tex, f"{pa52['arm3']['code_repo_acc']:.1f}", label="v0.5.2 Arm 3 Code")
    _assert_in_both(md, tex, f"{pa52['arm3']['long_acc']:.1f}", label="v0.5.2 Arm 3 Long")
    _assert_in_both(md, tex, f"{pa52['arm3_bf16']['overall_acc']:.1f}", label="v0.5.2 Arm 3 BF16 paired")

    sg = r52["same_gpu_a100_latency_comparison"]
    _assert_in_both(md, tex, f"{sg['speedup_ttft_arm1_over_arm3_same_gpu']:.2f}", label="v0.5.2 A100 TTFT speedup")
    _assert_in_both(md, tex, f"{sg['arm3_v2_a100']['ttft_ms_p50']:.2f}", label="v0.5.2 Arm 3 TTFT ms")
    _assert_in_both(md, tex, f"{sg['arm1_a100_fresh']['ttft_ms_p50']:,.2f}", label="v0.5.2 Arm 1 TTFT ms")

    p100 = r52["paired_100_killshot_summary"]["arm3_v2_vs_arm3_v051"]
    _assert_in_both(md, tex, f"{p100['p_value_two_sided']:.6f}", label="v0.5.2 vs v0.5.1 McNemar p")

    # 5. Honest misses transparently disclosed in both editions
    for disclosure in ("58.0", "135.0", "218.197", "BlockJack", "RefineKV", "TripleKV", "240"):
        _assert_in_both(md, tex, disclosure, label=f"honest disclosure {disclosure}")


def test_whitepaper_v071_hypic_parity_with_canonical_json() -> None:
    """Every v0.7.1 HYPIC number quoted in the paper must be derived from hypic_longbench_v2_report.json."""
    md = MD_PATH.read_text(encoding="utf-8")
    tex = TEX_PATH.read_text(encoding="utf-8")
    r = _load_json("hypic_longbench_v2_report.json")
    arms = r["arms_100"]
    hy, a2 = arms["arm3_v071_hypic"], arms["arm2"]
    pm = r["paired_mcnemar_100"]
    lat = r["same_gpu_blackwell_g4_latency"]
    inv = r["model_and_integrity"]["recompute_budget_invariant"]

    # Headline accuracies (and cross-check against verbatim upstream result.py)
    assert hy["accuracy_pct"] == r["upstream_result_py_crosscheck"]["arm3_v071_hypic"]["overall_acc"]
    assert a2["accuracy_pct"] == r["upstream_result_py_crosscheck"]["arm2"]["overall_acc"]
    _assert_in_both(md, tex, f"{hy['accuracy_pct']:.1f}%", label="HYPIC overall")
    _assert_in_both(md, tex, f"{a2['accuracy_pct']:.1f}%", label="Arm 2 overall")
    _assert_in_both(md, tex, f"{arms['arm1']['accuracy_pct']:.1f}%", label="Arm 1 overall")
    _assert_in_both(md, tex, f"{hy['code_repo_acc_pct']:.1f}%", label="HYPIC Code Repo")
    _assert_in_both(md, tex, f"{hy['multi_doc_acc_pct']:.1f}%", label="HYPIC Multi-Doc")
    _assert_in_both(md, tex, f"{a2['multi_doc_acc_pct']:.1f}%", label="Arm 2 Multi-Doc")
    _assert_in_both(md, tex, f"{hy['multi_doc_correct']}/{hy['multi_doc_total']}", label="HYPIC Multi-Doc count")
    _assert_in_both(md, tex, f"{a2['multi_doc_correct']}/{a2['multi_doc_total']}", label="Arm 2 Multi-Doc count")
    lo, hi = hy["bootstrap_95_ci_pct"]
    assert f"[{lo:.1f}, {hi:.1f}]" in md and f"[{lo:.1f}, {hi:.1f}]" in tex

    # Honest miss vs Arm 2 (overall / Code tie / Multi-Doc) with exact McNemar p
    vs2 = pm["hypic_vs_arm2"]
    assert vs2["acc_a_pct"] == hy["accuracy_pct"] and vs2["acc_b_pct"] == a2["accuracy_pct"]
    _assert_in_both(md, tex, f"{vs2['delta_pp']:.1f}", label="HYPIC vs Arm 2 delta pp")
    _assert_in_both(md, tex, f"p = {vs2['mcnemar_exact_p']:.4f}", label="HYPIC vs Arm 2 McNemar p")
    code = pm["hypic_vs_arm2_code_repo"]
    assert code["acc_a_pct"] == code["acc_b_pct"] == hy["code_repo_acc_pct"]
    _assert_in_both(md, tex, f"p = {code['mcnemar_exact_p']:.4f}", label="Code Repo tie McNemar p")
    multi = pm["hypic_vs_arm2_multi_doc"]
    _assert_in_both(md, tex, f"p = {multi['mcnemar_exact_p']:.4f}", label="Multi-Doc McNemar p")
    _assert_in_both(md, tex, f"{multi['delta_pp']:.1f}", label="Multi-Doc delta pp")
    _assert_in_both(md, tex, f"p = {pm['hypic_vs_arm1']['mcnemar_exact_p']:.4f}", label="HYPIC vs Arm 1 p")
    _assert_in_both(md, tex, f"p = {pm['hypic_vs_arm3_v052']['mcnemar_exact_p']:.4f}", label="HYPIC vs v0.5.2 p")
    _assert_in_both(md, tex, f"{hy['parse_failures']}", label="HYPIC parse failures")

    # Same-GPU Blackwell G4 latency
    _assert_in_both(md, tex, f"{lat['ttft_speedup_vs_arm1_128k']:.2f}", label="TTFT speedup vs 128K")
    _assert_in_both(md, tex, f"{lat['ttft_speedup_vs_arm2_all100']:.2f}", label="TTFT speedup vs RAG")
    _assert_in_both(md, tex, f"{lat['arm3_v071_hypic_n100']['ttft_ms']['p50']:.2f} ms", label="HYPIC TTFT")
    _assert_in_both(md, tex, f"{lat['arm2_8k_rag_bf16_n10']['ttft_ms']['p50']:.2f} ms", label="RAG TTFT")
    _assert_in_both(md, tex, f"{lat['arm1_128k_bf16_n3']['ttft_ms']['p50']:,.2f}", label="128K TTFT")
    br = lat["hypic_component_breakdown_ms"]
    for k in ("paging_ms", "hypic_seam_ms", "hypic_tail_and_query_ms"):
        _assert_in_both(md, tex, f"{br[k]['p50']:.2f}", label=f"HYPIC breakdown {k}")
    _assert_in_both(md, tex, f"{r['hop2_telemetry']['trigger_rate_pct']:.1f}%", label="Hop-2 trigger rate")

    # Recompute budget invariant (incl. the pre-cap-fix 1026-token median tail disclosure)
    assert inv["items_violating_cap"] == 0
    assert inv["recompute_fraction"]["max"] <= inv["max_allowed_fraction"]
    _assert_in_both(md, tex, f"{inv['recompute_fraction']['p50'] * 100:.2f}%", label="median recompute")
    _assert_in_both(md, tex, f"{inv['recompute_fraction']['max'] * 100:.2f}%", label="max recompute")
    _assert_in_both(md, tex, f"{inv['prefill_reduction_x_p50']:.2f}", label="prefill reduction")
    _assert_in_both(md, tex, f"{int(inv['tail_recomputed_tokens']['p50'])}", label="median tail tokens")
    _assert_in_both(md, tex, f"{int(inv['seam_recomputed_tokens']['p50'])}", label="median seam tokens")
    _assert_in_both(md, tex, f"{int(inv['recomputed_context_tokens']['p50'])}", label="median recomputed tokens")
    assert inv["tail_recomputed_tokens"]["p50"] > 1024, "tail-cap disclosure no longer matches the JSON"
    assert "before" in md and "cap fix" in md and "cap fix" in tex


def test_whitepaper_v071_ridge_fcd_security_parity_with_canonical_json() -> None:
    """Every v0.7.1 Ridge-KV / FCD / BlockJack / KVGuard / RefineKV number must match the canonical JSON."""
    md = MD_PATH.read_text(encoding="utf-8")
    tex = TEX_PATH.read_text(encoding="utf-8")
    r = _load_json("v071_ridge_fcd_security_report.json")
    L = r["live_l4_proof"]
    assert r["modal_used"] is False

    e1 = L["exp1_ridge_kv_same_arch_e2b"]
    naive, ridge = e1["fcd_naive_zero_bridge"], e1["fcd_ridge_kv_bridge"]
    _assert_in_both(md, tex, f"{naive['candidate_needle_exact_acc'] * 100:.1f}%", label="naive PT->IT acc")
    _assert_in_both(md, tex, f"{ridge['candidate_needle_exact_acc'] * 100:.1f}%", label="Ridge-KV PT->IT acc")
    _assert_in_both(md, tex, f"{ridge['native_needle_exact_acc'] * 100:.1f}%", label="native IT acc")
    buckets = ridge["per_depth_buckets"]
    assert buckets["mid_33_67"]["candidate_acc"] == 1.0 and buckets["late_67_100"]["candidate_acc"] == 1.0
    _assert_in_both(md, tex, f"{buckets['early_0_33']['candidate_acc'] * 100:.1f}%", label="early-depth acc")
    _assert_in_both(md, tex, f"{ridge['needle_logit_kl_mean']:.4f}", label="Ridge-KV needle KL")
    _assert_in_both(md, tex, f"{ridge['continuation_top1_agreement'] * 100:.2f}%", label="Ridge cont agreement")
    assert ridge["gate_verdict"] == "BLOCKED_FCD_ROT"
    assert "BLOCKED_FCD_ROT" in md and "BLOCKED\\_FCD\\_ROT" in tex

    e2 = L["exp2_cross_size_e2b_to_26b_w4a16"]
    xs = e2["fcd_cross_size_report"]
    assert xs["fcd_trap_detected"] is True and xs["gate_verdict"] == "BLOCKED_FCD_ROT"
    _assert_in_both(md, tex, f"{xs['continuation_top1_agreement'] * 100:.2f}%", label="cross-size cont agreement")
    caught = f"{round(xs['candidate_needle_exact_acc'] * xs['n_probes'])}/{xs['n_probes']}"
    _assert_in_both(md, tex, caught, label="cross-size needles")
    _assert_in_both(md, tex, f"{xs['needle_logit_kl_mean']:.4f}", label="cross-size needle KL")
    _assert_in_both(md, tex, f"{e2['global_d256_to_d512_k_cos_mean']:.6f}", label="cross-size K cos")
    _assert_in_both(md, tex, f"{e2['global_d256_to_d512_v_cos_mean']:.6f}", label="cross-size V cos")

    e3 = L["exp3_blockjack_kvguard_cuda"]
    _assert_in_both(md, tex, f"{e3['fault_classes_detected']}/{e3['fault_classes_total']}", label="faults caught")
    _assert_in_both(md, tex, f"{e3['clean_false_positives']}/{e3['clean_operations_tested']:,}", label="clean FPR")
    _assert_in_both(md, tex, f"{e3['shadow_memory_overhead']['live_overhead_pct']:.6f}%", label="shadow overhead")
    _assert_in_both(md, tex, f"{e3['latency_us']['combined_blockjack_kvguard_p50_us']:.3f}", label="combined p50 us")
    _assert_in_both(md, tex, f"{e3['latency_us']['blockjack_mac_p50_us']:.2f}", label="MAC p50 us")

    e4 = L["exp4_refine_kv_32k_l4"]
    sw = e4["expand_ratio_sweep"]
    _assert_in_both(md, tex, f"{sw['0.20']['speedup_vs_full_sdpa_x']:.3f}", label="RefineKV 0.20 speedup")
    _assert_in_both(md, tex, f"{sw['0.25']['speedup_vs_full_sdpa_x']:.3f}", label="RefineKV 0.25 speedup")
    _assert_in_both(md, tex, f"{sw['0.20']['output_cosine_vs_exact_fp32']:.6f}", label="RefineKV 0.20 cos")
    _assert_in_both(md, tex, f"{sw['0.25']['output_cosine_vs_exact_fp32']:.6f}", label="RefineKV 0.25 cos")
    _assert_in_both(md, tex, f"{sw['0.20']['triton_p50_ms']:.4f}", label="RefineKV 0.20 triton ms")
    _assert_in_both(md, tex, f"{sw['0.20']['speedup_vs_full_triton_x']:.3f}", label="RefineKV vs Split-K")
    b = e4["baselines_32k_ms"]
    _assert_in_both(md, tex, f"{b['full_triton_splitk_p50_ms']:.4f}", label="Split-K p50 ms")
    _assert_in_both(md, tex, f"{b['full_sdpa_p50_ms']:.3f}", label="SDPA p50 ms")
    assert sw["0.20"]["speedup_vs_full_triton_x"] < 1.0, "RefineKV honest miss vs Split-K no longer holds"


def test_whitepaper_v074_to_v090_parity_with_canonical_jsons() -> None:
    """Every v0.7.4 -> v0.9.0 silicon receipt quoted in the paper must match canonical results/*.json."""
    md = MD_PATH.read_text(encoding="utf-8")
    tex = TEX_PATH.read_text(encoding="utf-8")

    # 1. v0.8.2 3-Archetype 100/100 LongBench-v2 Matrix
    m3 = _load_json("v082_3archetype_matrix_report.json")["archetypes_longbench_100"]
    _assert_in_both(md, tex, f"{m3['qwen25_coder_7b_gqa']['kvhawk']['accuracy_pct']:.1f}%", label="Qwen2.5 LBv2 KVH")
    _assert_in_both(md, tex, f"{m3['qwen25_coder_7b_gqa']['bf16']['accuracy_pct']:.1f}%", label="Qwen2.5 LBv2 BF16")
    _assert_in_both(md, tex, f"{m3['deepseek_v2_lite_mla']['kvhawk']['accuracy_pct']:.1f}%", label="DeepSeek LBv2 KVH")

    # 2. v0.8.2 uint32 Fused Triton Dual-KV + CUDAGraph
    u32 = _load_json("v082_uint32_pareto_report.json")["qwen25_e2e"]["v2_u32_cudagraph"]
    _assert_in_both(md, tex, f"{u32['mean_decode_tok_s']:.2f}", label="v0.8.2 uint32 tok/s")
    _assert_in_both(md, tex, f"{u32['mean_kl_div']:.4f}", label="v0.8.2 uint32 KL")

    # 3. v0.7.4 25-Commit Live Repo Drift & v0.8.4 Spec 2 Pointer-Splice
    dr = _load_json("v074_live_repo_drift_report.json")
    _assert_in_both(md, tex, f"{dr['arm_a_kvhawk_incremental']['summary']['overall_acc'] * 100:.1f}%", label="v0.7.4 drift acc")
    _assert_in_both(md, tex, f"{dr['workday_comparison']['speedup_vs_full_bf16']:.2f}", label="v0.7.4 workday speedup")
    ps = _load_json("v084_pointer_splice_report.json")
    _assert_in_both(md, tex, f"{ps['phase1_stage1_fsm']['output_token_cut_pct']:.2f}%", label="v0.8.4 token cut")

    # 4. v0.8.4 Play 1 POSIX CoWKVTree
    cow = _load_json("v084_cow_fork_rlvr_report.json")
    _assert_in_both(md, tex, f"{cow['phase_n32']['memory_accounting']['total_cow_mib']:.1f}", label="CoW N=32 MiB")
    _assert_in_both(md, tex, f"{cow['phase_n32']['memory_accounting']['savings_vs_bf16_prefix_broken']:.3f}", label="CoW N=32 cut")

    # 5. v0.9.0 Gate 2 L-8 Contrastive + Int8 CPU MaxSim + MVCC + MLA
    g2 = _load_json("v090_gate2_l8_contrastive_report.json")
    _assert_in_both(md, tex, f"{g2['int8_cpu_maxsim']['int8_cpu_maxsim_p50_ms']:.4f}", label="Gate 2 Int8 MaxSim ms")
    _assert_in_both(md, tex, f"{g2['l8_contrastive']['after_heldout_recall_at_8'] * 100:.2f}%", label="Gate 2 R@8")
    assert "MLA_3B_FP16KPE" in md and "MLA\\_3B\\_FP16KPE" in tex

    # 6. v0.9.0 Gate 3 Live vLLM 0.34.0
    g3 = _load_json("v090_gate3_vllm_live_receipt.json")
    _assert_in_both(md, tex, g3["hardware"]["vllm_version"], label="Gate 3 vLLM version")
    _assert_in_both(md, tex, f"{g3['comparisons']['arm_c_vs_arm_a_post_eviction_ttft_speedup']:.2f}", label="Gate 3 post-evict")
    _assert_in_both(md, tex, f"{g3['comparisons']['arm_c_vs_arm_a_kv_hbm_compression']:.2f}", label="Gate 3 HBM cut")

    # 7. v0.9.0 Play 2 Cross-Model Teleportation
    p2 = _load_json("v090_play2_cross_model_teleport_report.json")["arms"]
    _assert_in_both(md, tex, f"{p2['arm3_hybrid_15pct']['niah_f1'] * 100:.1f}%", label="Play 2 15pct NIAH F1")
    _assert_in_both(md, tex, f"{p2['arm3_hybrid_15pct']['speedup_vs_cold_7b']:.2f}", label="Play 2 speedup")

    # 8. v0.9.0 Track 3 1.1T Amazon-FMR/Ergo 64L AirLLM
    er = _load_json("v090_ergo_1t_airllm_longbench_report.json")
    _assert_in_both(md, tex, f"{er['hardware']['peak_vram_gib']:.2f}", label="Ergo peak VRAM")
    _assert_in_both(md, tex, f"{er['hardware']['peak_shard_disk_gib']:.2f}", label="Ergo peak disk")
    _assert_in_both(md, tex, f"{er['summary']['mean_kl_262k_bf16_to_3bit']:.6f}", label="Ergo mean KL")
    _assert_in_both(md, tex, f"{er['kvhawk_3bit_global_nope_spec']['global_kv_compression_ratio']:.4f}", label="Ergo Global NoPE cut")
    _assert_in_both(md, tex, f"{er['router_lookahead_and_dma']['b1_vs_full_904gib_shard_reduction']:.1f}", label="Ergo B1 DMA cut")
    _assert_in_both(md, tex, f"{er['router_lookahead_and_dma']['b8_vs_full_904gib_shard_reduction']:.2f}", label="Ergo B8 DMA cut")
