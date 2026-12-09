#!/usr/bin/env bash
set -euo pipefail

# Cloud sharded ETL runner:
#   SHARD_INDEX=0 NUM_SHARDS=8 WORKERS=32 ./scripts/run_cloud_etl.sh configs/full_rcsb.yaml

CONFIG="${1:-configs/full_rcsb.yaml}"
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
WORKERS="${WORKERS:-32}"

echo "==> Running cloud ETL shard ${SHARD_INDEX}/${NUM_SHARDS} with ${WORKERS} workers (${CONFIG})"
resfrag etl \
  --config "$CONFIG" \
  --shard-index "$SHARD_INDEX" \
  --num-shards "$NUM_SHARDS" \
  --workers "$WORKERS" \
  --prefetch-ccds
