#!/usr/bin/env bash
# Turnkey 1-Command 1.0 Trillion Unique-Token KVHawk Mode-A+ Voronoi L3 Cloud NVMe Builder
# Target Node: 1x 8xH100-80GB SXM5 (or 8xRTX-PRO-6000 Blackwell) + 1x 2 TB NVMe SSD (~$24/hr spot)
#
# Grounded in real silicon Operation Trillion Stage-1 measurements (results/op_trillion_stage1_report.json):
#   - Mode-A+ L3 Voronoi + Rotated 4-Bit Q4 + 32 KB L0 Token-Bitset + uint32 TLB density (502.03M FineWeb-Edu):
#       1.1772 bytes/token -> 1.177 TB (1.071 TiB) for 1,000,000,000,000 unique tokens
#       -> FITS ON ONE SINGLE 2 TB NVMe SSD with ~800 GB Parquet scratch headroom!
#   - Measured single-chip sustained throughputs (real FineWeb-Edu + C++17 native_ingest):
#       * Colab TPU v5e-1 (Pure-JAX BF16 batch=2048, 1.97 CU/hr):  913,010 tok/s -> 304.2 hr -> 599.4 CU (fits in 2,441 CU balance!)
#       * Colab GPU G4 Blackwell (BF16 torch.compile batch=1024):  929,942 tok/s speedometer / 643,303 tok/s full Gate C build
#       * Colab GPU G4 Blackwell (FP8 torch._scaled_mm batch=1024): 848,013 tok/s (min_cos=0.9980 >= 0.995)
#       * Colab GPU L4 baseline (FP16 batch=256, Python ingest):   131,604 tok/s
#   - 8x H100-80GB SXM5 Spot Fallback (~$24/hr spot / ~$30/hr on-demand):
#       * Conservative full-build rate (8 x 643K = 5.15M tok/s): 53.97 hrs -> $1,295 @ $24/hr spot ($1,619 @ $30/hr)
#       * Peak embed-bound rate       (8 x 930K = 7.44M tok/s): 37.34 hrs ->   $896 @ $24/hr spot ($1,120 @ $30/hr)
#   - For zero-extra-dollar Colab TPU v5e-1 + Cloudflare R2 streaming build (~599-840 CU), use:
#       benchmarks/research/run_1t_colab_r2_streaming.sh

set -euo pipefail

WORK_DIR="${KVHAWK_1T_DIR:-/mnt/nvme/kvhawk_1t}"
TARGET_TOKENS="${KVHAWK_1T_TARGET_TOKENS:-1000000000000}"
N_SHARDS="${KVHAWK_1T_SHARDS:-1024}"
VORONOI_TRAIN_CHUNKS="${KVHAWK_1T_VORONOI_TRAIN:-250000}"
NUM_GPUS="${KVHAWK_1T_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 8)}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== KVHawk 1.0T Real Unique-Token Mode-A+ Voronoi L3 Cloud NVMe Runner ==="
echo "WORK_DIR             : ${WORK_DIR}"
echo "TARGET_TOKENS        : ${TARGET_TOKENS}"
echo "N_SHARDS             : ${N_SHARDS}"
echo "VORONOI_TRAIN_CHUNKS : ${VORONOI_TRAIN_CHUNKS}"
echo "NUM_GPUS             : ${NUM_GPUS}"
echo "REPO_ROOT            : ${REPO_ROOT}"

mkdir -p "${WORK_DIR}/logs" "${WORK_DIR}/shards"
AVAIL_GB="$(df -BG --output=avail "${WORK_DIR}" | tail -n 1 | tr -dc '0-9')"
echo "Free NVMe            : ${AVAIL_GB} GB (Mode-A+ 1T requires 1,177 GB / 1.071 TiB -> fits on ONE 2 TB NVMe)"
if [ "${AVAIL_GB:-0}" -lt 1400 ]; then
  echo "ERROR: Need >= 1,400 GB free NVMe on ${WORK_DIR} (1,177 GB Mode-A+ L3 index + Parquet scratch headroom)." >&2
  exit 1
fi

python3 -c "import torch, transformers, pyarrow, onnxruntime, huggingface_hub" 2>/dev/null || \
  pip install -q torch transformers pyarrow onnxruntime huggingface_hub

TOKENS_PER_GPU=$(( TARGET_TOKENS / NUM_GPUS ))
SHARDS_PER_GPU=$(( N_SHARDS / NUM_GPUS ))
echo "Launching ${NUM_GPUS} parallel GPU workers (${TOKENS_PER_GPU} tokens, ${SHARDS_PER_GPU} Voronoi shards each)..."

PIDS=()
for g in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="${g}" \
  PYTHONPATH="${REPO_ROOT}/src" \
  KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
  python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
    --work-dir "${WORK_DIR}/gpu_${g}" \
    --fallback-target-tokens "${TOKENS_PER_GPU}" \
    --n-shards "${SHARDS_PER_GPU}" \
    --voronoi-train-chunks "${VORONOI_TRAIN_CHUNKS}" \
    --max-build-minutes 20000 \
    > "${WORK_DIR}/logs/gpu_${g}.log" 2>&1 &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done

if [ "${FAIL}" -ne 0 ]; then
  echo "ERROR: One or more GPU workers failed. Inspect ${WORK_DIR}/logs/gpu_*.log" >&2
  exit 1
fi

echo "ALL ${NUM_GPUS} GPU WORKERS COMPLETE. Outputs under ${WORK_DIR}/gpu_*/gate_c_voronoi_500m_results.json"
