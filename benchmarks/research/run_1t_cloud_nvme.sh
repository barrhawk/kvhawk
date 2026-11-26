#!/usr/bin/env bash
# Turnkey 1-Command 1.0 Trillion Unique-Token KVHawk Mode-A L3 Builder & Router
# Target Node: 1x 8xH100-80GB SXM5 + >= 4 TB local NVMe SSD (~$24/hr spot / ~$30/hr on-demand)
#
# Grounded in empirical Colab NVIDIA L4 measurements (results/scale_1b_1t_routing_report.json):
#   - Amortized Mode-A L3 index density (500M real FineWeb-Edu tokens across 16 shards):
#       0.7716 bytes/token -> 771.6 GB (718.6 GiB) for 1,000,000,000,000 unique tokens
#       (1.0014 B/tok unamortized on tiny 9.7M pilot shard -> 932.6 GiB upper bound).
#   - 1x L4 sustained end-to-end streaming + SHA-256 dedup + FP16 BGE-small + L3 write:
#       131,604 tok/s (336.5 blocks/s).
#   - 8x H100-80GB throughput projection:
#       * Conservative 8x L4-per-GPU floor: ~1.05M tok/s -> 263.8 hrs (~$6,332 @ $24/hr).
#       * Realistic H100 Tensor-Core scaling (4x-5x per GPU vs L4): ~4.2M-5.3M tok/s -> 53-66 hrs (~$1,270-$1,580 @ $24/hr).
#   - Architectural lesson from Phase 3 IID eval:
#       Always fit a 1,024-centroid coarse Voronoi router on the first 1M real chunks and route
#       every incoming chunk to its nearest Voronoi shard (0..999) rather than sequential Parquet
#       assignment, preventing Level-0 centroid collapse (M/N_shards) at 1,000-shard scale.

set -euo pipefail

WORK_DIR="${KVHAWK_1T_DIR:-/mnt/nvme/kvhawk_1t}"
TARGET_TOKENS="${KVHAWK_1T_TARGET_TOKENS:-1000000000000}"
N_SHARDS="${KVHAWK_1T_SHARDS:-1000}"
NUM_GPUS="${KVHAWK_1T_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 8)}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== KVHawk 1.0T Real Unique-Token Mode-A L3 Cloud Runner ==="
echo "WORK_DIR      : ${WORK_DIR}"
echo "TARGET_TOKENS : ${TARGET_TOKENS}"
echo "N_SHARDS      : ${N_SHARDS}"
echo "NUM_GPUS      : ${NUM_GPUS}"
echo "REPO_ROOT     : ${REPO_ROOT}"

mkdir -p "${WORK_DIR}/logs" "${WORK_DIR}/shards"
AVAIL_GB="$(df -BG --output=avail "${WORK_DIR}" | tail -n 1 | tr -dc '0-9')"
echo "Free NVMe     : ${AVAIL_GB} GB (Mode-A 1T requires ~772 GB amortized / ~933 GB upper bound)"
if [ "${AVAIL_GB:-0}" -lt 1200 ]; then
  echo "ERROR: Need >= 1,200 GB free NVMe on ${WORK_DIR} (772 GB L3 index + Parquet scratch headroom)." >&2
  exit 1
fi

python3 -c "import torch, transformers, pyarrow, onnxruntime, huggingface_hub" 2>/dev/null || \
  pip install -q torch transformers pyarrow onnxruntime huggingface_hub

TOKENS_PER_GPU=$(( TARGET_TOKENS / NUM_GPUS ))
SHARDS_PER_GPU=$(( N_SHARDS / NUM_GPUS ))
echo "Launching ${NUM_GPUS} parallel GPU workers (${TOKENS_PER_GPU} tokens, ${SHARDS_PER_GPU} shards each)..."

PIDS=()
for g in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="${g}" \
  KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
  python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
    --work-dir "${WORK_DIR}/gpu_${g}" \
    --pilot-seconds 60 \
    --fallback-target-tokens "${TOKENS_PER_GPU}" \
    --n-shards "${SHARDS_PER_GPU}" \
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

echo "ALL ${NUM_GPUS} GPU WORKERS COMPLETE. Outputs under ${WORK_DIR}/gpu_*/scale_1t_l3_results.json"
