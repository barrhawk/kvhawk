"""CPU verification tests for Phase-1 CI/Packaging/Docker & Retrieval Eval Benchmark."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_GPU_MODULES = ("torch", "transformers", "triton")


def _extract_dep_name(spec: str) -> str:
    return re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0].lower()


def test_pyproject_metadata_scripts_crypto_and_zero_gpu_base_deps():
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    from kvhawk import __version__ as kvhawk_version

    project = data["project"]
    assert project["name"] == "kvhawk"
    assert project["version"] == kvhawk_version
    desc_lower = project["description"].lower()
    assert "kv" in desc_lower and "memory" in desc_lower

    base_deps = project["dependencies"]
    base_names = {_extract_dep_name(d) for d in base_deps}
    for forbidden in FORBIDDEN_GPU_MODULES:
        assert forbidden not in base_names, f"Forbidden GPU package in base deps: {forbidden}"

    scripts = project["scripts"]
    assert scripts["kvhawk"] == "kvhawk.cli:main"
    assert scripts["kvhawk-mcp"] == "kvhawk.mcp_server:main"
    assert scripts["kvhawkd"] == "kvhawk.server:main"

    opt_deps = project["optional-dependencies"]
    assert "crypto" in opt_deps
    assert any(d.lower().startswith("cryptography>=42") for d in opt_deps["crypto"])

    pytest_opts = data["tool"]["pytest"]["ini_options"]
    assert "tests" in pytest_opts["testpaths"]
    for expected_path in ("src", "src/kvhawk", "benchmarks"):
        assert expected_path in pytest_opts["pythonpath"]


def test_ci_workflow_structure_matrix_sha256_and_packaging_hygiene():
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    raw = ci_path.read_text(encoding="utf-8")

    # Structural validation using PyYAML if available, plus text checks for minimal CI envs
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(raw)
        assert isinstance(doc, dict)
        jobs = doc.get("jobs", {})
        assert isinstance(jobs, dict) and len(jobs) >= 3

        matrix_jobs = [
            j for j in jobs.values()
            if isinstance(j, dict) and "strategy" in j and "matrix" in j["strategy"]
        ]
        assert matrix_jobs, "Expected a multi-OS matrix job in ci.yml"
        matrix = matrix_jobs[0]["strategy"]["matrix"]
        assert set(matrix["os"]) >= {"ubuntu-latest", "macos-latest", "windows-latest"}
        py_vers = {str(v) for v in matrix["python-version"]}
        assert {"3.11", "3.12"}.issubset(py_vers)

        sha_jobs = [
            j for j in jobs.values()
            if isinstance(j, dict)
            and j.get("runs-on") == "ubuntu-latest"
            and any(
                "sha256sum -c results/SHA256SUMS.txt" in str(st.get("run", ""))
                and "sha256sum -c results/SHA256SUMS_v02.txt" in str(st.get("run", ""))
                for st in j.get("steps", [])
            )
        ]
        assert sha_jobs, "Expected Linux frozen-integrity sha256sum job in ci.yml"

        pkg_jobs = [
            j for j in jobs.values()
            if isinstance(j, dict)
            and any("pip wheel --no-deps" in str(st.get("run", "")) for st in j.get("steps", []))
        ]
        assert pkg_jobs, "Expected packaging wheel job in ci.yml"
    except ImportError:
        pass

    for token in (
        "ubuntu-latest",
        "macos-latest",
        "windows-latest",
        "3.11",
        "3.12",
        "TRITON_INTERPRET",
        "pytest",
        "sha256sum -c results/SHA256SUMS.txt",
        "sha256sum -c results/SHA256SUMS_v02.txt",
        "python -m pip wheel --no-deps",
        "--help",
    ):
        assert token in raw, f"Missing expected CI workflow token: {token}"


def test_dockerfile_and_dockerignore_security_and_cpu_invariants():
    dockerfile = REPO_ROOT / "Dockerfile"
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerfile.is_file()
    assert dockerignore.is_file()

    df_text = dockerfile.read_text(encoding="utf-8")
    df_lower = df_text.lower()

    assert re.search(r"^FROM\s+python:3\.12-slim\b", df_text, re.MULTILINE)
    assert re.search(r"^USER\s+kvhawk\b", df_text, re.MULTILINE)
    assert re.search(r"^HEALTHCHECK\b", df_text, re.MULTILINE)
    assert "/health" in df_text
    assert "kvhawkd" in df_text
    assert "0.0.0.0" in df_text
    assert "8420" in df_text
    assert "hybrid_cpu" in df_text

    for forbidden in FORBIDDEN_GPU_MODULES:
        assert forbidden not in df_lower, f"GPU dependency reference found in Dockerfile: {forbidden}"

    ignore_entries = {
        line.strip().rstrip("/")
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".git", ".kvhawk", ".pytest_cache", "checkpoints", "results"):
        assert required in ignore_entries, f"Missing required .dockerignore entry: {required}"


def test_prod_retrieval_eval_benchmark_offline_and_zero_gpu_imports(tmp_path: Path):
    script_path = REPO_ROOT / "benchmarks" / "eval_prod_retrieval_cpu.py"
    assert script_path.is_file()
    json_out = tmp_path / "eval_prod_retrieval_offline.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--offline",
            "--json-out",
            str(json_out),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert json_out.is_file()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["offline"] is True
    assert report["dense_model"] == "hash_int8_test"
    assert set(report["languages"]) == {"c", "python", "typescript", "rust", "markdown"}
    assert report["forbidden_gpu_modules_loaded"] == []

    arms = report["arms"]
    assert {"lexical", "lexical_ast_graph", "hybrid_cpu", "hybrid_cpu_ast_graph"}.issubset(arms.keys())

    lex = arms["lexical"]
    hyb_ast = arms["hybrid_cpu_ast_graph"]

    assert hyb_ast["recall_at_5"] >= 0.80, f"Recall@5 too low: {hyb_ast['recall_at_5']}"
    assert hyb_ast["mrr"] >= 0.70, f"MRR too low: {hyb_ast['mrr']}"
    assert hyb_ast["recall_at_5"] >= lex["recall_at_5"], (
        f"AST+hybrid Recall@5 ({hyb_ast['recall_at_5']}) < lexical ({lex['recall_at_5']})"
    )
    assert hyb_ast["mount_ms"] > 0.0
    assert hyb_ast["p50_query_ms"] >= 0.0
    assert hyb_ast["p95_query_ms"] >= hyb_ast["p50_query_ms"]
    assert hyb_ast["rss_mib"] >= 0.0
    assert hyb_ast["workspace_stats"]["ast_parsed_files"] > 0
    assert hyb_ast["workspace_stats"]["n_graph_edges"] > 0

    # Also verify direct in-process invocation leaks zero GPU modules into sys.modules
    import eval_prod_retrieval_cpu as bench_mod

    direct_report = bench_mod.run_benchmark(offline=True)
    assert direct_report["arms"]["hybrid_cpu_ast_graph"]["recall_at_5"] >= 0.80
    assert direct_report["arms"]["hybrid_cpu_ast_graph"]["mrr"] >= 0.70
    leaked_in_proc = [m for m in FORBIDDEN_GPU_MODULES if m in sys.modules]
    assert not leaked_in_proc, f"GPU modules leaked into sys.modules: {leaked_in_proc}"
