#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/pilot_1000.yaml}"

echo "==> [1/3] Fetching cluster-diverse high-res PDB entries..."
resfrag fetch --config "$CONFIG"

echo "==> [2/3] Running resumable multiprocess ETL..."
resfrag etl --config "$CONFIG" --prefetch-ccds

echo "==> [3/3] Aggregating DuckDB stats & building SQLite database..."
resfrag build-db --config "$CONFIG"

echo "==> Pilot complete! Quick overview:"
resfrag stats --db data/pilot/resfrag_pilot.sqlite
