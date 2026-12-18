"""Resumable, cloud-ready multiprocess ETL pipeline (mmCIF -> Parquet interaction shards)."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger

from resfrag.config import ETLConfig, FetchConfig, PipelineConfig
from resfrag.etl.fragmentation import extract_anchored_fragments
from resfrag.etl.interactions import detect_interactions
from resfrag.etl.structure_prep import extract_complexes_from_mmcif, scan_ligand_ccds_in_mmcif
from resfrag.fetch.ccd_cache import CCDCache
from resfrag.fetch.rcsb_client import load_entity_cluster_map, load_pdb_cluster_map

logger = logging.getLogger(__name__)

# Arrow schema for raw interaction-fragment rows written per batch
INTERACTION_ROW_SCHEMA = pa.schema([
    ("pdb_id", pa.string()),
    ("resolution", pa.float32()),
    ("cluster_id", pa.int32()),
    ("chain_id", pa.string()),
    ("res_seq", pa.int32()),
    ("residue", pa.string()),
    ("part", pa.string()),
    ("interaction_type", pa.string()),
    ("ligand_ccd", pa.string()),
    ("ligand_smiles", pa.string()),
    ("is_cofactor", pa.bool_()),
    ("frag_id", pa.string()),
    ("frag_level", pa.string()),
    ("frag_smiles", pa.string()),
    ("attachment_smiles", pa.string()),
    ("contact_atom_idxs", pa.string()),
    ("n_exit_vectors", pa.int16()),
    ("ligand_atom_span", pa.string()),
    ("distance", pa.float32()),
    ("angle", pa.float32()),
    ("canonical_3d_mol", pa.string()),
])


# Per-worker global state initialized once per worker process
_WORKER_CCD: Optional[CCDCache] = None
_WORKER_FETCH_CFG: Optional[FetchConfig] = None
_WORKER_ETL_CFG: Optional[ETLConfig] = None
_WORKER_PDB_CLUSTERS: dict[str, int] = {}
_WORKER_ENTITY_CLUSTERS: dict[tuple[str, str], int] = {}


def _init_worker(
    ccd_dir: str,
    ccd_index_db: str,
    fetch_cfg_json: str,
    etl_cfg_json: str,
    clusters_file: str,
) -> None:
    global _WORKER_CCD, _WORKER_FETCH_CFG, _WORKER_ETL_CFG, _WORKER_PDB_CLUSTERS, _WORKER_ENTITY_CLUSTERS
    RDLogger.DisableLog("rdApp.*")
    idx_path = Path(ccd_index_db) if ccd_index_db else None
    _WORKER_CCD = CCDCache(Path(ccd_dir), index_db=idx_path)
    _WORKER_FETCH_CFG = FetchConfig.model_validate_json(fetch_cfg_json)
    _WORKER_ETL_CFG = ETLConfig.model_validate_json(etl_cfg_json)
    cpath = Path(clusters_file)
    _WORKER_PDB_CLUSTERS = load_pdb_cluster_map(cpath)
    _WORKER_ENTITY_CLUSTERS = load_entity_cluster_map(cpath)


def _process_one_mmcif(cif_path_str: str) -> tuple[str, list[dict]]:
    assert _WORKER_CCD is not None and _WORKER_FETCH_CFG is not None and _WORKER_ETL_CFG is not None
    cif_path = Path(cif_path_str)
    pdb_id = cif_path.name.split(".")[0].upper()

    complexes = extract_complexes_from_mmcif(
        cif_path=cif_path,
        ccd_cache=_WORKER_CCD,
        fetch_cfg=_WORKER_FETCH_CFG,
        etl_cfg=_WORKER_ETL_CFG,
    )
    rows: list[dict] = []
    for cpx in complexes:
        interactions = detect_interactions(cpx, _WORKER_ETL_CFG)
        for inter in interactions:
            # Resolve sequence cluster ID (entity-level preferred, fallback to PDB-level, else hash)
            cid = _WORKER_ENTITY_CLUSTERS.get((cpx.pdb_id, inter.entity_id))
            if cid is None:
                cid = _WORKER_PDB_CLUSTERS.get(cpx.pdb_id, -abs(hash(cpx.pdb_id)) % 10000000)

            frags = extract_anchored_fragments(
                mol=cpx.ligand_mol,
                contact_atom_idxs=inter.ligand_atom_idxs,
                frame_origin=inter.frame_origin,
                frame_rot=inter.frame_rot,
                include_3d=(inter.part in ("sidechain", "backbone_N", "backbone_O")),
            )
            for fr in frags:
                rows.append({
                    "pdb_id": cpx.pdb_id,
                    "resolution": cpx.resolution,
                    "cluster_id": int(cid),
                    "chain_id": inter.chain_id,
                    "res_seq": int(inter.res_seq),
                    "residue": inter.residue,
                    "part": inter.part,
                    "interaction_type": inter.interaction_type,
                    "ligand_ccd": cpx.ligand_ccd,
                    "ligand_smiles": cpx.ligand_smiles,
                    "is_cofactor": bool(cpx.is_cofactor),
                    "frag_id": fr.frag_id,
                    "frag_level": fr.frag_level,
                    "frag_smiles": fr.smiles,
                    "attachment_smiles": fr.attachment_smiles,
                    "contact_atom_idxs": json.dumps(list(fr.contact_atom_idxs)),
                    "n_exit_vectors": int(fr.n_exit_vectors),
                    "ligand_atom_span": fr.ligand_atom_span,
                    "distance": float(inter.distance),
                    "angle": float(inter.angle) if inter.angle is not None else None,
                    "canonical_3d_mol": fr.canonical_3d_mol if fr.frag_level == "building_block" else None,
                })
    return pdb_id, rows


@dataclass
class ETLRunSummary:
    processed_pdbs: int
    total_rows: int
    parquet_files_written: int


def _load_checkpoint(checkpoint_file: Path) -> set[str]:
    if not checkpoint_file.exists():
        return set()
    return {line.strip().upper() for line in checkpoint_file.read_text().splitlines() if line.strip()}


def _append_checkpoint(checkpoint_file: Path, pdb_ids: list[str]) -> None:
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_file, "a", encoding="utf-8") as fh:
        for pid in pdb_ids:
            fh.write(f"{pid}\n")


def prefetch_ccds_for_mmcifs(
    cif_files: list[Path],
    cfg: PipelineConfig,
) -> tuple[int, int]:
    """Scan local mmCIFs for candidate ligand CCD codes and download missing CCD definitions."""
    all_ccds: set[str] = set()
    for p in cif_files:
        all_ccds |= scan_ligand_ccds_in_mmcif(p, cfg.fetch)
    logger.info("Found %d unique candidate ligand CCD codes across %d structures", len(all_ccds), len(cif_files))
    cache = CCDCache(cfg.paths.ccd_dir)
    return cache.prefetch_many(all_ccds, concurrency=max(16, cfg.fetch.concurrency))


def run_etl_pipeline(
    cfg: PipelineConfig,
    shard_index: int = 0,
    num_shards: int = 1,
    prefetch_ccds: bool = False,
) -> ETLRunSummary:
    """Run resumable, sharded multiprocess ETL over downloaded mmCIF files."""
    cfg.ensure_dirs()
    all_cifs = sorted(cfg.paths.mmcif_dir.glob("*.cif.gz"))
    if num_shards > 1:
        all_cifs = [p for i, p in enumerate(all_cifs) if i % num_shards == shard_index]

    done = _load_checkpoint(cfg.paths.checkpoint_file)
    todo = [p for p in all_cifs if p.name.split(".")[0].upper() not in done]
    logger.info(
        "ETL shard %d/%d: %d total mmCIFs, %d already checkpointed, %d remaining",
        shard_index, num_shards, len(all_cifs), len(all_cifs) - len(todo), len(todo),
    )
    if not todo:
        return ETLRunSummary(processed_pdbs=0, total_rows=0, parquet_files_written=0)

    if prefetch_ccds and not cfg.paths.ccd_index_db.exists():
        ok, fail = prefetch_ccds_for_mmcifs(todo, cfg)
        logger.info("Prefetched CCD definitions: %d ok, %d missing/failed", ok, fail)

    batch_size = cfg.etl.batch_size
    total_rows = 0
    processed = 0
    files_written = 0

    existing_parts = list(cfg.paths.parquet_dir.glob(f"shard{shard_index:03d}_part*.parquet"))
    part_idx = len(existing_parts)

    with ProcessPoolExecutor(
        max_workers=cfg.etl.workers,
        initializer=_init_worker,
        initargs=(
            str(cfg.paths.ccd_dir),
            str(cfg.paths.ccd_index_db),
            cfg.fetch.model_dump_json(),
            cfg.etl.model_dump_json(),
            str(cfg.paths.clusters_file),
        ),
    ) as pool:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            batch_rows: list[dict] = []
            batch_pdbs: list[str] = []
            for pdb_id, rows in pool.map(_process_one_mmcif, [str(p) for p in batch]):
                batch_pdbs.append(pdb_id)
                batch_rows.extend(rows)

            if batch_rows:
                table = pa.Table.from_pylist(batch_rows, schema=INTERACTION_ROW_SCHEMA)
                out_path = cfg.paths.parquet_dir / f"shard{shard_index:03d}_part{part_idx:05d}.parquet"
                tmp_path = out_path.with_suffix(".parquet.tmp")
                pq.write_table(table, tmp_path, compression="zstd")
                tmp_path.replace(out_path)
                part_idx += 1
                files_written += 1
                total_rows += len(batch_rows)

            _append_checkpoint(cfg.paths.checkpoint_file, batch_pdbs)
            processed += len(batch_pdbs)
            logger.info(
                "Batch done: %d/%d PDBs processed, %d interaction-fragment rows accumulated",
                processed, len(todo), total_rows,
            )

    return ETLRunSummary(
        processed_pdbs=processed,
        total_rows=total_rows,
        parquet_files_written=files_written,
    )


def run_streaming_etl_pipeline(
    cfg: PipelineConfig,
    pdb_ids: list[str],
    scratch_mmcif_dir: Path,
    shard_index: int = 0,
    num_shards: int = 1,
    cleanup_batch_files: bool = True,
) -> ETLRunSummary:
    """Colab/Cloud-friendly streaming ETL: download batch -> ETL -> write Parquet -> delete mmCIFs.

    Keeps ephemeral disk usage under ~500 MB even when scanning all 120,000+ RCSB PDB entries,
    while persisting Parquet shards and `processed_pdbs.txt` checkpoints to durable storage
    (e.g. Google Drive or S3/GCS mount) after every batch for instant resume on disconnect.
    """
    from resfrag.fetch.rcsb_client import download_mmcifs

    cfg.ensure_dirs()
    scratch_mmcif_dir.mkdir(parents=True, exist_ok=True)

    target_ids = [pid.upper() for pid in pdb_ids]
    if num_shards > 1:
        target_ids = [pid for i, pid in enumerate(target_ids) if i % num_shards == shard_index]

    done = _load_checkpoint(cfg.paths.checkpoint_file)
    todo = [pid for pid in target_ids if pid not in done]
    logger.info(
        "Streaming ETL shard %d/%d: %d total PDBs, %d already checkpointed, %d remaining",
        shard_index, num_shards, len(target_ids), len(target_ids) - len(todo), len(todo),
    )
    if not todo:
        return ETLRunSummary(processed_pdbs=0, total_rows=0, parquet_files_written=0)

    batch_size = cfg.etl.batch_size
    total_rows = 0
    processed = 0
    files_written = 0

    existing_parts = list(cfg.paths.parquet_dir.glob(f"shard{shard_index:03d}_part*.parquet"))
    part_idx = len(existing_parts)

    with ProcessPoolExecutor(
        max_workers=cfg.etl.workers,
        initializer=_init_worker,
        initargs=(
            str(cfg.paths.ccd_dir),
            str(cfg.paths.ccd_index_db),
            cfg.fetch.model_dump_json(),
            cfg.etl.model_dump_json(),
            str(cfg.paths.clusters_file),
        ),
    ) as pool:
        for start in range(0, len(todo), batch_size):
            batch_ids = todo[start : start + batch_size]
            ok, fail = download_mmcifs(
                batch_ids,
                scratch_mmcif_dir,
                concurrency=cfg.fetch.concurrency,
            )
            batch_files = [
                scratch_mmcif_dir / f"{pid}.cif.gz"
                for pid in batch_ids
                if (scratch_mmcif_dir / f"{pid}.cif.gz").exists()
            ]
            logger.info(
                "Batch %d-%d: downloaded %d mmCIFs (%d failed), processing with %d workers...",
                start + 1, start + len(batch_ids), ok, fail, cfg.etl.workers,
            )

            batch_rows: list[dict] = []
            for _, rows in pool.map(_process_one_mmcif, [str(p) for p in batch_files]):
                batch_rows.extend(rows)

            if batch_rows:
                table = pa.Table.from_pylist(batch_rows, schema=INTERACTION_ROW_SCHEMA)
                out_path = cfg.paths.parquet_dir / f"shard{shard_index:03d}_part{part_idx:05d}.parquet"
                tmp_path = out_path.with_suffix(".parquet.tmp")
                pq.write_table(table, tmp_path, compression="zstd")
                tmp_path.replace(out_path)
                part_idx += 1
                files_written += 1
                total_rows += len(batch_rows)

            # Checkpoint all attempted IDs in this batch (including 404/empty) so resume skips them
            _append_checkpoint(cfg.paths.checkpoint_file, batch_ids)
            processed += len(batch_ids)

            if cleanup_batch_files:
                for p in batch_files:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

            logger.info(
                "Progress: %d/%d PDBs done (%.1f%%) | %d total rows | %d shards written",
                processed, len(todo), 100.0 * processed / len(todo), total_rows, files_written,
            )

    return ETLRunSummary(
        processed_pdbs=processed,
        total_rows=total_rows,
        parquet_files_written=files_written,
    )
