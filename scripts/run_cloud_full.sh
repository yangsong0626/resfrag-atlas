#!/usr/bin/env bash
set -euo pipefail

# Full RCSB Cloud Build Orchestrator (single big multi-core VM or node)
# Recommended cloud VM: 32–64 vCPU, 32–64 GB RAM, 150 GB SSD (~30 min total, <$2 spot)

CONFIG="${1:-configs/full_rcsb.yaml}"
WORKERS="${WORKERS:-32}"

echo "==> [1/4] Building bulk zero-HTTP CCD SQLite index from RCSB components.cif.gz (~90 MB)..."
resfrag build-ccd-index --config "$CONFIG"

echo "==> [2/4] Querying RCSB Search API v2 & downloading qualifying mmCIF structures..."
resfrag fetch --config "$CONFIG" --no-fetch-ccds

echo "==> [3/4] Running resumable multiprocess ETL (${WORKERS} workers)..."
resfrag etl --config "$CONFIG" --workers "$WORKERS" --no-prefetch-ccds

echo "==> [4/4] Aggregating DuckDB cluster-deduped stats & 3D exemplars -> SQLite DB..."
resfrag build-db --config "$CONFIG"

echo "==> Full RCSB build complete!"
resfrag stats --db data/full/resfrag_full.sqlite
