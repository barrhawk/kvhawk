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
MAX_PARQUETS="${KVHAWK_1T_MAX_PARQUETS:-0}"
VORONOI_PATH="${WORK_DIR}/voronoi_k${N_SHARDS}.npy"

if [ ! -f "${VORONOI_PATH}" ]; then
  echo "Step 1/2: Fitting shared global K=${N_SHARDS} Voronoi centroids on GPU 0 (${VORONOI_TRAIN_CHUNKS} chunks)..."
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH="${REPO_ROOT}/src" \
  KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
  python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
    --work-dir "${WORK_DIR}/voronoi_fit" \
    --n-shards "${N_SHARDS}" \
    --voronoi-train-chunks "${VORONOI_TRAIN_CHUNKS}" \
    --max-parquet-files "${MAX_PARQUETS}" \
    --voronoi-centroids-path "${VORONOI_PATH}" \
    --fit-voronoi-only \
    > "${WORK_DIR}/logs/voronoi_fit.log" 2>&1
fi

TOTAL_PQS="$(PYTHONPATH="${REPO_ROOT}/src" python3 -c "import sys; sys.path.insert(0, '${REPO_ROOT}/benchmarks/research'); from scale_1t_l3_pilot import list_fineweb_edu_parquets; print(len(list_fineweb_edu_parquets(max_files=${MAX_PARQUETS})))")"
PQS_PER_GPU=$(( (TOTAL_PQS + NUM_GPUS - 1) / NUM_GPUS ))
echo "Step 2/2: Launching ${NUM_GPUS} parallel GPU workers over ${TOTAL_PQS} disjoint Parquets (${PQS_PER_GPU}/GPU, shared K=${N_SHARDS} Voronoi)..."

PIDS=()
for g in $(seq 0 $((NUM_GPUS - 1))); do
  PQ_START=$(( g * PQS_PER_GPU ))
  PQ_END=$(( (g + 1) * PQS_PER_GPU ))
  if [ "${PQ_END}" -gt "${TOTAL_PQS}" ]; then
    PQ_END="${TOTAL_PQS}"
  fi
  CUDA_VISIBLE_DEVICES="${g}" \
  PYTHONPATH="${REPO_ROOT}/src" \
  KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
  python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
    --work-dir "${WORK_DIR}/gpu_${g}" \
    --fallback-target-tokens "${TOKENS_PER_GPU}" \
    --n-shards "${N_SHARDS}" \
    --voronoi-centroids-path "${VORONOI_PATH}" \
    --max-parquet-files "${MAX_PARQUETS}" \
    --parquet-start "${PQ_START}" \
    --parquet-end "${PQ_END}" \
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
