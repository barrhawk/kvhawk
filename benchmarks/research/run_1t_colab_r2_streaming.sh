#!/usr/bin/env bash
# Turnkey Streaming 1.0 Trillion Unique-Token KVHawk Mode-A+ Builder on Colab TPU v5e-1 + Cloudflare R2
#
# WHY THIS RUNNER EXISTS (verified real silicon measurements, results/op_trillion_stage1_report.json):
#   - Colab TPU v5e-1 (Pure-JAX BF16 batch=2048 + C++17 native_ingest, 1.97 CU/hr):
#       * Measured sustained throughput: 913,010 tok/s (2,301.4 blk/s), min_cos_vs_fp32 = 0.999958
#       * 1.0T unique tokens = 304.24 TPU-hours = 599.4 CU (embed+pack) / ~840 CU (incl. full Voronoi + R2 flush)
#       * FITS COMFORTABLY INSIDE A 2,440 CU COLAB ACCOUNT (< 35% of balance) WITH $0 EXTRA CLOUD SPEND!
#   - Mode-A+ index size at 1.0T (Voronoi K=1024 + 1-bit + rotated 4-bit Q4 + 32 KB L0 tokbits + uint32 TLB):
#       * 1.1772 B/tok -> 1.177 TB (1.071 TiB) total across 1,024 shards (~1.15 GB/shard)
#       * Cloudflare R2 zero-egress storage cost: ~$17.65/month for 1.177 TB; $0 egress to pull onto ONE 2 TB NVMe!
#
# Architecture (resumable shard-streaming across 12-hour Colab TPU sessions):
#   1. Fit global K=1024 Voronoi centroids ONCE on the first 500K real deduplicated chunks -> upload `voronoi_k1024.npy` to R2.
#   2. Partition FineWeb-Edu Parquet shards across N resumable chunks (each ~10B–25B tokens = ~3–8 hrs = ~6–16 CU per TPU session).
#   3. Each TPU worker streams Parquets in C++17, embeds static (2048, 512) BF16 batches on TPU v5e-1,
#      assigns each block to its global Voronoi shard (0..1023), appends local spill partitions (`ann_bin`, `ann_q4`, `tlb`, `tokbits`),
#      uploads the completed segment to Cloudflare R2 via S3-compatible endpoint (`aws s3 sync --endpoint-url "$R2_ENDPOINT"`),
#      and wipes local `/content` scratch so Colab's ~200 GB VM disk never fills!
#   4. Final merge pass pulls shards from R2 ($0 egress) onto ONE 2 TB NVMe SSD (`1.177 TB` total).
#
# Required environment variables:
#   R2_ENDPOINT       e.g. https://<account_id>.r2.cloudflarestorage.com
#   R2_BUCKET         e.g. s3://kvhawk-1t-voronoi
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY  (Cloudflare R2 API token, never hardcoded!)
# Optional:
#   KVHAWK_TPU_VARIANT (default: V5E1; set V6E1 when Trillium capacity is available)
#   KVHAWK_SHARD_START / KVHAWK_SHARD_END (Parquet file range for this resumable worker)

set -euo pipefail

R2_ENDPOINT="${R2_ENDPOINT:-}"
R2_BUCKET="${R2_BUCKET:-}"
TPU_VARIANT="${KVHAWK_TPU_VARIANT:-V5E1}"
BATCH_SIZE="${KVHAWK_TPU_BATCH:-2048}"
SEQ_LEN="${KVHAWK_TPU_SEQ_LEN:-512}"
N_SHARDS="${KVHAWK_1T_SHARDS:-1024}"
WORK_DIR="${KVHAWK_WORK_DIR:-/content/kvhawk_1t_stream}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== KVHawk 1.0T Streaming Colab TPU (${TPU_VARIANT}) + Cloudflare R2 Runner ==="
echo "WORK_DIR    : ${WORK_DIR}"
echo "BATCH_SIZE  : ${BATCH_SIZE} x ${SEQ_LEN} (static XLA BF16)"
echo "VORONOI_K   : ${N_SHARDS} global shards (~1.15 GB/shard -> 1.177 TB total)"
echo "R2_BUCKET   : ${R2_BUCKET:-<DRY-RUN: set R2_BUCKET & R2_ENDPOINT>}"

if [ -z "${R2_ENDPOINT}" ] || [ -z "${R2_BUCKET}" ]; then
  echo "DRY-RUN MODE: R2_ENDPOINT / R2_BUCKET not set. Running 60s TPU speedometer verification only."
  PYTHONPATH="${REPO_ROOT}/src" \
  python3 -u "${REPO_ROOT}/benchmarks/research/speedometer_duel_1t.py" \
    --arm tpu_v6e1 \
    --batch-size "${BATCH_SIZE}" \
    --seq-len "${SEQ_LEN}" \
    --seconds 60 \
    --out "${WORK_DIR}/tpu_speedometer_check.json"
  exit 0
fi

mkdir -p "${WORK_DIR}/spill" "${WORK_DIR}/logs"
command -v aws >/dev/null 2>&1 || pip install -q awscli
python3 -c "import jax, transformers, safetensors, pyarrow, huggingface_hub, watchdog" 2>/dev/null || \
  pip install -q "transformers>=4.46" safetensors huggingface_hub pyarrow watchdog

echo "Step 1/3: Verifying JAX TPU parity (>= 0.998 vs FP32) and C++17 ingest..."
PYTHONPATH="${REPO_ROOT}/src" \
python3 -u "${REPO_ROOT}/benchmarks/research/speedometer_duel_1t.py" \
  --arm tpu_v6e1 \
  --batch-size "${BATCH_SIZE}" \
  --seq-len "${SEQ_LEN}" \
  --seconds 15 \
  --out "${WORK_DIR}/tpu_parity_preflight.json"

SHARD_START="${KVHAWK_SHARD_START:-0}"
SHARD_END="${KVHAWK_SHARD_END:-16}"
SEG_TOKENS="${KVHAWK_SEGMENT_TOKENS:-15000000000}"
VORONOI_LOCAL="${WORK_DIR}/voronoi_k${N_SHARDS}.npy"

echo "Step 2/3: Syncing global Voronoi K=${N_SHARDS} centroids from ${R2_BUCKET}/meta/..."
if ! aws s3 cp --endpoint-url "${R2_ENDPOINT}" \
  "${R2_BUCKET}/meta/voronoi_k${N_SHARDS}.npy" "${VORONOI_LOCAL}" 2>/dev/null; then
  echo "No existing voronoi_k${N_SHARDS}.npy in R2 yet; fitting global K=${N_SHARDS} Voronoi centroids on 500K chunks and uploading..."
  PYTHONPATH="${REPO_ROOT}/src" \
  KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
  python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
    --work-dir "${WORK_DIR}/voronoi_fit" \
    --n-shards "${N_SHARDS}" \
    --voronoi-train-chunks 500000 \
    --max-parquet-files 0 \
    --voronoi-centroids-path "${VORONOI_LOCAL}" \
    --fit-voronoi-only
  aws s3 cp --endpoint-url "${R2_ENDPOINT}" "${VORONOI_LOCAL}" "${R2_BUCKET}/meta/voronoi_k${N_SHARDS}.npy"
fi

SEG_ID="seg_${SHARD_START}_${SHARD_END}"
echo "Step 3/3: Running resumable Parquet slice [${SHARD_START}:${SHARD_END}) -> spill -> R2 (${R2_BUCKET}/segments/${SEG_ID}/)..."
PYTHONPATH="${REPO_ROOT}/src" \
KVHAWK_SCALE_ROOT="${REPO_ROOT}" \
python3 -u "${REPO_ROOT}/benchmarks/research/scale_1t_l3_pilot.py" \
  --work-dir "${WORK_DIR}/spill/${SEG_ID}" \
  --fallback-target-tokens "${SEG_TOKENS}" \
  --n-shards "${N_SHARDS}" \
  --voronoi-centroids-path "${VORONOI_LOCAL}" \
  --max-parquet-files 0 \
  --parquet-start "${SHARD_START}" \
  --parquet-end "${SHARD_END}" \
  --max-build-minutes 660

aws s3 sync --endpoint-url "${R2_ENDPOINT}" \
  "${WORK_DIR}/spill/${SEG_ID}/l3_shards/" "${R2_BUCKET}/segments/${SEG_ID}/l3_shards/"
rm -rf "${WORK_DIR}/spill/${SEG_ID}"
echo "SEGMENT ${SEG_ID} COMPLETE AND UPLOADED TO R2 (local scratch wiped)."
