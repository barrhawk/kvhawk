# KVHawk v0.5.0 — Omarchy & `linux-omarchy` Local Triage Quickstart

Mount a unified, SHA-256-deduplicated 5-layer **Omarchy + `linux-omarchy` + upstream Linux** `.kvimage` cartridge locally via **`kvhawk-mcp`** for zero-cloud hardware quirk, carried-patch collision, and GitHub issue triage.

---

## 1. Architectural Clarity: `kvhawk-mcp` vs. Native `.kvimage` GPU KV-Paging

KVHawk ships **two strictly distinct execution layers** that share the same portable `.kvimage` cartridge format:

| Layer | Runtime | Hardware | What It Does |
| :--- | :--- | :--- | :--- |
| **`kvhawk-mcp` (System-1 Retrieval Oracle)** | Local CPU, **zero PyTorch** (`onnxruntime` INT8 + NumPy BM25/TLB + AST symbol graph + `< 1 MiB` `sidecar_v1/` alias & query adapter) | Any x86_64 / ARM64 laptop CPU (`0.00 CU`) | Mounts `omarchy-kernel.kvimage` in `~110 ms` and serves cross-layer provenance (`block_id`, `namespace`, `rel_path`, line span, SHA-256) over MCP stdio to frontier coding agents (Claude Code, Gemini CLI, Cursor, etc.). |
| **Native `.kvimage` GPU KV-Paging + Block Speculation** | Local GPU (`torch` + Triton TurboQuant 3-bit Pre-RoPE KV paging + `ActiveCartridgeSuffixDrafter`) | Local or single-GPU CUDA host (`Gemma 4 E2B` / `26B-A4B`) | Pages 3-bit Pre-RoPE KV tensors directly off NVMe into a local LLM's KV cache (zero prefill) and speculatively emits verified code/diff blocks with true `O(1)` rollback (`recomputed_lower_tokens == 0`, Gate A3 exact greedy parity). |

> **Bottom line:** You do **not** need a GPU or PyTorch to build, verify, mount, or query `omarchy-kernel.kvimage` with `kvhawk-mcp`. Everything in Sections 2–5 runs 100% locally on CPU.

---

## 2. The 5 Unified Cartridge Layers

`omarchy-kernel.kvimage` indexes five repositories/snapshots into one content-addressed cartridge (`5,778` blocks, `719` deduplicated files, `27.0 MB` total, `24.1 KiB` `sidecar_v1/`):

| Namespace | Source | Example Contents |
| :--- | :--- | :--- |
| `linux-patches` | `omarchy-pkgs/pkgbuilds/linux-omarchy/` | Carried kernel patches (`0110-bore-*.patch`, `0680-wifi-brcmfmac-*.patch`, ...), `PKGBUILD`, `config.x86_64` |
| `omarchy` | `omacom/omarchy` | OS hardware scripts (`bin/omarchy-hw-*`, `install/hardware/apple/fix-brcmfmac-supplicant.sh`), configs, migrations |
| `omarchy-pkgs` | `omacom/omarchy-pkgs` | Companion PKGBUILDs & quirks (`dell-xps13-sidecar-amps`, `linux-omarchy-eevdf`, etc.; SHA-256 deduplicated against `linux-patches`) |
| `issues` | Snapshotted GitHub issues/PRs | Structured markdown snapshots (e.g., `omacom_omarchy_issue_17124.md`, `omacom_omarchy_pr_20466.md`) |
| `linux-upstream` | Pinned upstream Linux tag (e.g., `v7.3.6`) | Sparse checkout of patch-touched C/H/Kconfig driver subtrees (`brcmfmac/pcie.c`, `xhci-ring.c`, `sof_sdw.c`, ...) |

---

## 3. Prerequisites & Staging Your Local Workspace

Configure a workspace directory via `KVHAWK_OMARCHY_WORK` (never store large kernel checkouts inside the `kvhawk` git repo):

```bash
export KVHAWK_OMARCHY_WORK="${XDG_DATA_HOME:-$HOME/.local/share}/kvhawk-omarchy"
mkdir -p "$KVHAWK_OMARCHY_WORK"

# 1. Shallow clone Omarchy & Omarchy-pkgs
git clone --depth 1 https://github.com/omacom/omarchy.git "$KVHAWK_OMARCHY_WORK/omarchy"
git clone --depth 1 https://github.com/omacom/omarchy-pkgs.git "$KVHAWK_OMARCHY_WORK/omarchy-pkgs"

# 2. Sparse-checkout the exact upstream Linux tag pinned in pkgbuilds/linux-omarchy/PKGBUILD
KVER="$(awk -F= '/^pkgver=/{print $2; exit}' "$KVHAWK_OMARCHY_WORK/omarchy-pkgs/pkgbuilds/linux-omarchy/PKGBUILD")"
git clone --depth 1 --filter=blob:none --sparse --branch "v${KVER}" \
  https://github.com/gregkh/linux.git "$KVHAWK_OMARCHY_WORK/linux-upstream"
git -C "$KVHAWK_OMARCHY_WORK/linux-upstream" sparse-checkout set \
  drivers/net/wireless/broadcom/brcm80211/brcmfmac \
  drivers/usb/host \
  sound/soc/intel/boards \
  kernel/sched \
  scripts

# 3. Optional: snapshot GitHub issue/PR markdown files into "$KVHAWK_OMARCHY_WORK/issues/markdown/"
mkdir -p "$KVHAWK_OMARCHY_WORK/issues/markdown"
```

---

## 4. Building `omarchy-kernel.kvimage` (0.00 CU, Zero PyTorch)

Run the unified 5-layer builder directly from the `kvhawk` repository:

```bash
PYTHONPATH=./src python3 benchmarks/v050/build_omarchy_kvimage.py \
  --work-root "$KVHAWK_OMARCHY_WORK" \
  --output "$KVHAWK_OMARCHY_WORK/omarchy-kernel.kvimage" \
  --ref "omarchy-kernel:v0.5.0" \
  --mode hybrid_cpu \
  --summary-out "$KVHAWK_OMARCHY_WORK/b2_build_receipt.json"
```

What the builder guarantees automatically:
- **Cross-layer SHA-256 deduplication:** Identical patches carried across `linux-omarchy`, `linux-omarchy-eevdf`, etc. are stored once (`128` duplicate files / `~848 KiB` saved on the reference build).
- **Native 5-layer namespace stamping:** Every block keeps its exact origin namespace (`linux-patches`, `omarchy`, `omarchy-pkgs`, `issues`, `linux-upstream`) so namespace-filtered MCP queries never mix layers.
- **`< 1 MiB` `sidecar_v1/` attachment:** Generates and SHA-256-verifies a `~24 KiB` domain `AliasGraph` + identity-safe `CartridgeQueryAdapter` mapping hardware SKUs/PCI SSIDs/chips (e.g., `BCM43602`, `1028:0e53`) directly to upstream C files, carried patches, and Omarchy hardware scripts.
- **Zero-PyTorch enforcement:** Raises an error if `torch` was ever imported during the build.

Use `--mode lexical` for an even faster offline build with zero ONNX model downloads.

---

## 5. Mounting & Querying via `kvhawk-mcp`

### A. Launch the MCP Server over Stdio

Register `kvhawk-mcp` in your MCP client configuration (Claude Code, Gemini CLI, Cursor, etc.):

```json
{
  "mcpServers": {
    "kvhawk-omarchy": {
      "command": "python3",
      "args": ["-m", "kvhawk.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/kvhawk/src"
      }
    }
  }
}
```

### B. Mount `omarchy-kernel.kvimage` (Preserving All 5 Namespaces + Live `sidecar_v1`)

Call the `kvhawk_mount_image` MCP tool (pass the expanded path to your `$KVHAWK_OMARCHY_WORK/omarchy-kernel.kvimage` directory, as JSON tool arguments do not expand shell environment variables):

```json
{
  "name": "kvhawk_mount_image",
  "arguments": {
    "name": "omarchy_kernel",
    "image": "/path/to/kvhawk-omarchy/omarchy-kernel.kvimage",
    "namespace": "omarchy-kernel",
    "preserve_namespaces": true,
    "verify": true
  }
}
```

Verify the mount response reports `sidecar_loaded: true` and all 5 namespaces (`issues`, `linux-patches`, `linux-upstream`, `omarchy`, `omarchy-pkgs`).

### C. Example Cross-Layer Triage Queries

1. **Issue -> Carried Patch -> Upstream Driver -> Omarchy Hardware Script** (powered by live `sidecar_v1` alias expansion):
   ```json
   {
     "name": "kvhawk_search",
     "arguments": {
       "query": "MacBook BCM43602 brcmfmac deep suspend wowl_enabled",
       "top_k": 10
     }
   }
   ```
   Expands automatically to `0680-wifi-brcmfmac-pcie-ignore-missing-d3-ack-without-wowl.patch`, `brcmfmac/pcie.c`, `brcmf_pcie_pm_enter_D3`, and `omarchy/install/hardware/apple/fix-brcmfmac-supplicant.sh` in `~80 ms` on CPU.

2. **Hardware PCI SSID / Audio Quirk Collision Check:**
   ```json
   {
     "name": "kvhawk_search",
     "arguments": {
       "query": "Dell XPS 13 DX13260 1028:0e53 SOC_SDW_SIDECAR_AMPS sof_sdw_ssid_quirk_table",
       "top_k": 10
     }
   }
   ```

3. **Namespace-Scoped Lookup** (restrict hits strictly to one layer, e.g. `linux-patches` or `linux-upstream`):
   ```json
   {
     "name": "kvhawk_search",
     "arguments": {
       "query": "brcmf_pcie_pm_leave_D3",
       "namespace": "linux-upstream",
       "top_k": 5
     }
   }
   ```

---

## 6. Local Deterministic Kernel Verification Workflow (Zero-Cloud)

Whenever you draft a kernel patch from retrieved cartridge blocks, verify it locally **before** staging any PR for human review:

```bash
# 1. Dry-run apply on top of the carried patch stack
git -C "$KVHAWK_OMARCHY_WORK/linux-upstream" apply --check \
  "$KVHAWK_OMARCHY_WORK/omarchy-pkgs/pkgbuilds/linux-omarchy/0680-wifi-brcmfmac-pcie-ignore-missing-d3-ack-without-wowl.patch" \
  "$KVHAWK_OMARCHY_WORK/shipback/0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch"

# 2. Run Linux checkpatch strict style gate
"$KVHAWK_OMARCHY_WORK/linux-upstream/scripts/checkpatch.pl" \
  --no-tree --strict --no-signoff \
  "$KVHAWK_OMARCHY_WORK/shipback/0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch"

# 3. Targeted single-object Kbuild compile (avoids full monolithic kernel build)
make -C "$KVHAWK_OMARCHY_WORK/linux-upstream" \
  O="$KVHAWK_OMARCHY_WORK/build_smoke" -j"$(nproc)" \
  drivers/net/wireless/broadcom/brcm80211/brcmfmac/pcie.o
```

> **Submission safety:** KVHawk stages patches, `PKGBUILD.diff`, and `PR_DRAFT.md` locally for human inspection and **never** auto-opens external pull requests or mails LKML.
