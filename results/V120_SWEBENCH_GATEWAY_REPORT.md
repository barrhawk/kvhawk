# KVHawk v1.2.0 — Real SWE-bench Verified 3-Arm Hybrid Gateway Report

- **Dataset:** `princeton-nlp/SWE-bench_Verified` (`N = 25` real GitHub issues across `12` repos; `35` total turns including `2` live file-mutation probes)
- **Local Model:** `Qwen/Qwen2.5-Coder-7B-Instruct` on `NVIDIA L4` (`22.0 GiB` VRAM)
- **Shared KV Pool Budget:** `1144.9 MiB` (All 25 repos: `4689.6 MiB` BF16 vs `915.9 MiB` 3-bit `.kvimage` — **`5.12x` VRAM cut**)
- **Pricing Profile (`PhysCostContext`):** Cloud `$3.00 / 1M` input, `$15.00 / 1M` output; Local GPU `$0.80 / hr`, `$0.15 / kWh`
- **Wall Time:** `629.3s`

## 3-Arm Head-to-Head Summary

| Metric | Arm 1: Cloud Full-Context | Arm 2: Stock BF16 Local Cache | Arm 3: KVHawk `kvhawk up` 3-Bit Hybrid |
| :--- | ---: | ---: | ---: |
| **File Localization Recall@1** | 84.8% | 84.8% | **84.8%** |
| **File Localization Recall@3** | 87.9% | 84.8% | **93.9%** |
| **Cloud Input Tokens Cut (%)** | 0.0% | 0.0% | **75.3%** |
| **Cost / Task (`$/task`)** | `$0.01742` | `$0.01744` | **`$0.00897`** (`-48.5%`) |
| **Cost / Correct Task** | `$0.01967` | `$0.02034` | **`$0.00952`** (`-51.6%`) |
| **TTFT p50 / p95 (ms)** | `1209.5` / `1521.5` | `1308.2` / `1625.7` | **`264.4` / `432.2`** (`4.57x` p50) |
| **Cache Evictions (25 Repos)** | N/A | `29` | **`0`** |
| **25-Repo KV Footprint (MiB)** | N/A | `4689.6` | **`915.9` (`5.12x` cut)** |
| **Stale-Code Errors (Mutated)** | `0` | `0` | **`0`** (`337.3 ms` `.kvlayer` swap) |

## Repos Covered

`astropy/astropy`, `django/django`, `matplotlib/matplotlib`, `mwaskom/seaborn`, `pallets/flask`, `psf/requests`, `pydata/xarray`, `pylint-dev/pylint`, `pytest-dev/pytest`, `scikit-learn/scikit-learn`, `sphinx-doc/sphinx`, `sympy/sympy`
