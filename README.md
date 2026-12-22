# ResFrag Atlas

RCSB PDB residue-fragment interaction dictionary and molecular design engine.

Live web dictionary: https://yangsong0626.github.io/resfrag-atlas/

ResFrag Atlas mines RCSB PDB protein-ligand crystal structures to build an amino-acid-indexed dictionary of experimentally observed ligand fragments. Each entry includes `[*]` exit vectors, medicinal chemistry property filters, and 3D crystal structure templates.

## Production Atlas Scale (`resfrag_full.sqlite`)

| Metric | Full-RCSB Production Build |
| :--- | ---: |
| Qualifying RCSB PDB Entries Scanned ($\le 3.0\text{ \AA}$) | 126,119 |
| QC-Passed Non-Covalent Complexes | 82,768 |
| Non-Redundant 30% Sequence Clusters | 10,033 |
| Raw Residue-Fragment Interaction Rows | 2,889,234 |
| Unique Sanitized Fragments (3 Levels) | 38,632 |
| Residue-Interaction Statistical Buckets | 189,236 |
| Dual-Residue Bridging Pairs | 351,029 |
| 3D Crystal Structure Exemplars | 311,414 |
| SQLite Database Size (Uncompressed / Gzipped) | 404 MB / 101 MB |

## Capabilities

- **PDB Mining & Normalization**
  - Maps ligand bond orders and formal charges from RCSB CCD (`_chem_comp_atom` and `_chem_comp_bond`).
  - Filters crystallization artifacts (solvents, buffers, cryoprotectants, detergents, ions) and tags endogenous cofactors (`ATP`, `NAD`, `HEM`).
  - Separates `sidechain`, `backbone_N`, and `backbone_O` interactions across all 20 standard amino acids, plus metal coordination, water-bridged, and covalent interactions.
  - Deduplicates with 30% MMseqs2 sequence clusters and scores specificity with Bayesian-smoothed PMI.
  - Extracts 3-level atom-anchored fragments (`motif`, `building_block` with `[*]` exit vectors, and `ring_core`).
- **CLI & MCP Server (8 Tools)**
  - CLI (`resfrag`) supports `--json` output and ships with a companion skill at `skills/resfrag-design/SKILL.md`.
  - MCP server (`resfrag-mcp`) exposes 8 tools: `lookup_residue_fragments`, `find_interaction_bioisosteres`, `suggest_fragments_for_pocket`, `get_3d_interaction_exemplars`, `explain_fragment_preference`, `lookup_residue_pair_fragments`, `analyze_pocket_3d`, and `match_exit_vector`.
- **Sharded Cloud ETL**
  - Supports resumable checkpoints, Zstd Parquet batch shards, `--shard-index` / `--num-shards` horizontal fan-out, and containerized cloud runs.

## Quickstart (1,000-Structure Pilot)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Fetch 1,000 cluster-diverse high-resolution PDB structures and 30% clusters
resfrag fetch --config configs/pilot_1000.yaml

# 2. Run resumable multiprocess ETL (interactions + 3-level fragments -> Parquet)
resfrag etl --config configs/pilot_1000.yaml --prefetch-ccds

# 3. Aggregate cluster-deduplicated PMI stats and 3D exemplars -> SQLite
resfrag build-db --config configs/pilot_1000.yaml

# 4. Query single residues, dual-residue bridges, and bioisosteres
resfrag lookup ASP --db data/pilot/resfrag_pilot.sqlite --part sidechain --sort balanced --top 15
resfrag pair ARG TYR --db data/pilot/resfrag_pilot.sqlite
resfrag isostere "O=C(O)c1ccccc1" --residue ARG --db data/pilot/resfrag_pilot.sqlite

# 5. Launch the 20-AA web dictionary (RDKit SVG + 3Dmol.js)
resfrag serve --db data/pilot/resfrag_pilot.sqlite --port 8765

# 6. Start the MCP server (8 tools)
RESFRAG_DB_PATH=data/pilot/resfrag_pilot.sqlite resfrag-mcp
```

## Full-RCSB Cloud & Colab Runs

### Google Colab + Google Drive (Streaming ETL)

Open [`notebooks/ResFrag_Atlas_Full_RCSB_Colab.ipynb`](notebooks/ResFrag_Atlas_Full_RCSB_Colab.ipynb) in Google Colab with a CPU High-RAM runtime. `resfrag stream-etl` downloads 500 mmCIF files per batch to `/tmp`, writes Zstd Parquet shards and checkpoints to Google Drive, and deletes temporary mmCIFs after each batch (`< 500 MB` disk footprint). When running `resfrag serve` locally against `resfrag_full.sqlite`, the 3D viewer fetches and caches individual `.cif.gz` files on demand.

### Multi-Core VM or Docker

```bash
# Single multi-core VM (32-64 vCPU, ~25-40 min for ~126k PDBs)
# Compiles a local zero-HTTP CCD SQLite index from components.cif.gz
WORKERS=32 ./scripts/run_cloud_full.sh configs/full_rcsb.yaml

# Streaming mode with minimal disk usage
resfrag stream-etl --config configs/full_rcsb.yaml --workers 32 --batch-size 500

# Containerized or sharded across N cloud nodes
docker build -t resfrag-atlas:latest .
resfrag etl --config configs/full_rcsb.yaml --shard-index 0 --num-shards 8 --no-prefetch-ccds
```

## License

MIT License. See [LICENSE](LICENSE).
