# ResFrag Atlas

**RCSB PDB Residue-Fragment Interaction Dictionary & AI Agent Molecular Design Engine**

**Live Interactive Web Dictionary (GitHub Pages):** https://yangsong0626.github.io/resfrag-atlas/

ResFrag Atlas mines RCSB PDB protein–ligand crystal structures to build an amino-acid-indexed,
statistically enriched dictionary of experimentally validated ligand fragments—complete with
`[*]` exit vectors, medicinal chemistry filters, and real PDB 3D interaction templates.

## Production Full-RCSB Atlas Scale (`resfrag_full.sqlite`)

| Metric | Full-RCSB Production Build |
| :--- | ---: |
| Qualifying RCSB PDB Entries Scanned ($\le 3.0\text{ \AA}$) | **126,119** |
| QC-Passed Non-Covalent Complexes | **82,768** |
| Non-Redundant 30% Sequence Clusters | **10,033** |
| Raw Residue–Fragment Interaction Rows | **2,889,234** |
| Unique Sanitized Fragments (3 Levels) | **38,632** |
| Residue–Interaction Statistical Buckets | **189,236** |
| Dual-Residue Bridging Pairs | **351,029** |
| 3D Crystal Structure Exemplars | **311,414** |
| SQLite Database Size (Uncompressed / Gzipped) | **404 MB / 101 MB** |

## Key Features

- **Scientifically Rigorous PDB Mining**:
  - Exact ligand bond orders & formal charges mapped directly from **RCSB CCD** (`_chem_comp_atom` / `_chem_comp_bond`).
  - Curated artifact filtering (solvents, buffers, cryoprotectants, detergents, ions) and separate **cofactor tagging** (`ATP`, `NAD`, `HEM`, etc.).
  - Strict separation of **`sidechain`** vs **`backbone_N`** / **`backbone_O`** interactions across all 20 standard amino acids.
  - **30% MMseqs2 sequence-cluster deduplication** + **Bayesian-smoothed PMI specificity enrichment** (eliminating both target over-sampling and phenyl-ring dominance).
  - **3-level atom-anchored fragmentation**: `motif` (functional group), `building_block` (BRICS/ring-linker with `[*]` exit vectors), and `ring_core`.
- **AI Agent Native**:
  - **MCP Server** (`resfrag-mcp`) with 5 structured tools: `lookup_residue_fragments`, `find_interaction_bioisosteres`, `suggest_fragments_for_pocket`, `get_3d_interaction_exemplars`, and `explain_fragment_preference`.
  - **CLI** (`resfrag`) with `--json` output and companion **Agent Skill** (`skills/resfrag-design/SKILL.md`).
- **Cloud-Ready Sharded ETL**:
  - Resumable checkpointing, Zstd Parquet batch shards, `--shard-index / --num-shards` horizontal scaling, and Docker image for multi-core cloud runs over all ~140,000 ligand-bearing RCSB PDB structures.

## Quickstart (Phase 0 Pilot — 1,000 Diverse High-Res PDBs)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Fetch 1,000 cluster-diverse high-resolution PDB structures & RCSB 30% clusters
resfrag fetch --config configs/pilot_1000.yaml

# 2. Run resumable multiprocess ETL (extract interactions + 3-level fragments -> Parquet)
resfrag etl --config configs/pilot_1000.yaml --prefetch-ccds

# 3. Aggregate cluster-deduplicated PMI stats & 3D exemplars -> SQLite DB
resfrag build-db --config configs/pilot_1000.yaml

# 4. Query like a CADD dictionary (single residue or dual-residue bridge)
resfrag lookup ASP --db data/pilot/resfrag_pilot.sqlite --part sidechain --sort balanced --top 15
resfrag pair ARG TYR --db data/pilot/resfrag_pilot.sqlite
resfrag isostere "O=C(O)c1ccccc1" --residue ARG --db data/pilot/resfrag_pilot.sqlite

# 5. Launch the interactive 20-AA CADD Dictionary Web UI (RDKit SVG + 3Dmol.js)
resfrag serve --db data/pilot/resfrag_pilot.sqlite --port 8765

# 6. Start the AI Agent MCP server (6 tools)
RESFRAG_DB_PATH=data/pilot/resfrag_pilot.sqlite resfrag-mcp
```

## Full RCSB Cloud & Google Colab Deployment

### Option A: Google Colab + Google Drive (Zero-Disk Streaming ETL, Auto-Resume)
Open [`notebooks/ResFrag_Atlas_Full_RCSB_Colab.ipynb`](notebooks/ResFrag_Atlas_Full_RCSB_Colab.ipynb) in Google Colab (select **CPU High-RAM** runtime). It runs `resfrag stream-etl`, downloading 500 mmCIFs at a time to `/tmp`, writing Zstd Parquet shards and checkpoints to Google Drive, and deleting temporary mmCIFs after every batch (`< 500 MB` disk footprint). When you download `resfrag_full.sqlite` locally and run `resfrag serve`, the 3D viewer lazily fetches and caches individual PDB `.cif.gz` files on demand.

### Option B: Cloud Multi-Core VM / Docker
```bash
# Single multi-core cloud VM (32-64 vCPU -> ~25-40 min for all ~120k+ PDBs)
# Automatically compiles bulk zero-HTTP CCD SQLite index from components.cif.gz
WORKERS=32 ./scripts/run_cloud_full.sh configs/full_rcsb.yaml

# Or streaming mode with minimal disk footprint
resfrag stream-etl --config configs/full_rcsb.yaml --workers 32 --batch-size 500

# Or run containerized / sharded across N cloud nodes
docker build -t resfrag-atlas:latest .
resfrag etl --config configs/full_rcsb.yaml --shard-index 0 --num-shards 8 --no-prefetch-ccds
```
