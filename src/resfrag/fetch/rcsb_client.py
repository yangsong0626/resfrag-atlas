"""RCSB PDB Search API v2 client, sequence cluster loader, and parallel mmCIF downloader."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

import httpx

from resfrag.config import FetchConfig

logger = logging.getLogger(__name__)

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
RCSB_CLUSTER_URL = (
    "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-{identity}.txt"
)


def download_sequence_clusters(dest: Path, identity: int = 30) -> Path:
    """Download RCSB MMseqs2 sequence identity cluster file if not already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        logger.info("Using cached sequence cluster file: %s", dest)
        return dest
    url = RCSB_CLUSTER_URL.format(identity=identity)
    logger.info("Downloading RCSB %d%% sequence clusters from %s", identity, url)
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 16):
                    fh.write(chunk)
            tmp.replace(dest)
    logger.info("Saved sequence clusters to %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def load_pdb_cluster_map(clusters_file: Path) -> dict[str, int]:
    """Map uppercase PDB ID -> primary sequence cluster integer ID.

    Each line of clusters-by-entity-*.txt contains space-separated `PDBID_ENTITYID` tokens.
    If a PDB entry has multiple protein entities, maps to the smallest (largest-cluster) ID,
    and we also support entity-specific lookup via `load_entity_cluster_map`.
    """
    pdb_to_cluster: dict[str, int] = {}
    if not clusters_file.exists():
        return pdb_to_cluster
    with open(clusters_file, "r", encoding="utf-8") as fh:
        for cluster_idx, line in enumerate(fh, start=1):
            for token in line.strip().split():
                pdb_id = token.split("_", 1)[0].upper()
                if pdb_id not in pdb_to_cluster:
                    pdb_to_cluster[pdb_id] = cluster_idx
    return pdb_to_cluster


def load_entity_cluster_map(clusters_file: Path) -> dict[tuple[str, str], int]:
    """Map (PDB_ID, entity_id) -> cluster integer ID."""
    mapping: dict[tuple[str, str], int] = {}
    if not clusters_file.exists():
        return mapping
    with open(clusters_file, "r", encoding="utf-8") as fh:
        for cluster_idx, line in enumerate(fh, start=1):
            for token in line.strip().split():
                parts = token.split("_", 1)
                if len(parts) == 2:
                    mapping[(parts[0].upper(), parts[1])] = cluster_idx
    return mapping


def query_rcsb_ligand_entries(
    cfg: FetchConfig,
    cluster_map: Optional[dict[str, int]] = None,
    diverse_per_cluster: bool = True,
    since_date: Optional[str] = None,
) -> list[str]:
    """Query RCSB Search API v2 for protein-ligand PDB IDs meeting quality filters.

    When `cfg.max_entries` is set and `cluster_map` is provided with `diverse_per_cluster=True`,
    selects at most 1 entry per 30% sequence cluster first so pilot datasets span maximally
    diverse protein families instead of over-sampling a few targets (e.g. Mpro / lysozyme).
    """
    method_nodes = [
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "exptl.method",
                "operator": "exact_match",
                "value": method,
            },
        }
        for method in cfg.experimental_methods
    ]
    method_group = (
        method_nodes[0]
        if len(method_nodes) == 1
        else {"type": "group", "logical_operator": "or", "nodes": method_nodes}
    )

    nodes: list[dict] = [
        method_group,
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.resolution_combined",
                "operator": "less_or_equal",
                "value": cfg.max_resolution,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "greater_or_equal",
                "value": 1,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.nonpolymer_entity_count",
                "operator": "greater_or_equal",
                "value": 1,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                # RCSB stores nonpolymer_molecular_weight_maximum in kDa
                "attribute": "rcsb_entry_info.nonpolymer_molecular_weight_maximum",
                "operator": "greater_or_equal",
                "value": round(cfg.min_ligand_mw / 1000.0, 4),
            },
        },
    ]
    if since_date:
        nodes.append({
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_accession_info.initial_release_date",
                "operator": "greater_or_equal",
                "value": since_date,
            },
        })

    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": nodes,
        },
        "request_options": {
            "return_all_hits": True,
            "sort": [
                {
                    "sort_by": "rcsb_entry_info.resolution_combined",
                    "direction": "asc",
                }
            ],
        },
        "return_type": "entry",
    }

    logger.info("Querying RCSB Search API v2 (resolution <= %.2f A)...", cfg.max_resolution)
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(RCSB_SEARCH_URL, json=query)
        resp.raise_for_status()
        if resp.status_code == 204 or not resp.content:
            return []
        payload = resp.json()

    all_ids = [item["identifier"].upper() for item in payload.get("result_set", [])]
    logger.info("RCSB Search API returned %d qualifying entries", len(all_ids))

    if cfg.max_entries is None or len(all_ids) <= cfg.max_entries:
        return all_ids

    if diverse_per_cluster and cluster_map:
        selected: list[str] = []
        seen_clusters: set[int] = set()
        overflow: list[str] = []
        # Skip ultra-high-res sub-0.9A tiny-peptide bias by interleaving or taking first per cluster
        # Since results are sorted by resolution asc, taking 1 per cluster selects the sharpest
        # structure from each distinct protein family.
        for pdb_id in all_ids:
            cid = cluster_map.get(pdb_id)
            if cid is not None and cid not in seen_clusters:
                seen_clusters.add(cid)
                selected.append(pdb_id)
                if len(selected) >= cfg.max_entries:
                    break
            else:
                overflow.append(pdb_id)
        if len(selected) < cfg.max_entries:
            selected.extend(overflow[: cfg.max_entries - len(selected)])
        logger.info(
            "Selected %d cluster-diverse PDB entries spanning %d distinct protein families",
            len(selected),
            len(seen_clusters),
        )
        return selected

    return all_ids[: cfg.max_entries]


async def _download_one_mmcif(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pdb_id: str,
    dest_dir: Path,
) -> tuple[str, bool]:
    out_path = dest_dir / f"{pdb_id.upper()}.cif.gz"
    if out_path.exists() and out_path.stat().st_size > 256:
        return pdb_id, True

    url = RCSB_MMCIF_URL.format(pdb_id=pdb_id.upper())
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.get(url)
                if resp.status_code == 200 and len(resp.content) > 256:
                    tmp = out_path.with_suffix(".gz.tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(out_path)
                    return pdb_id, True
                if resp.status_code == 404:
                    return pdb_id, False
            except httpx.HTTPError:
                if attempt == 2:
                    return pdb_id, False
                await asyncio.sleep(0.5 * (attempt + 1))
    return pdb_id, False


async def download_mmcifs_async(
    pdb_ids: list[str],
    dest_dir: Path,
    concurrency: int = 16,
) -> tuple[int, int]:
    """Download mmCIF.gz files in parallel with resumable local caching."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency)
    ok_count = 0
    fail_count = 0
    async with httpx.AsyncClient(timeout=60.0, limits=limits, follow_redirects=True) as client:
        tasks = [_download_one_mmcif(client, sem, pid, dest_dir) for pid in pdb_ids]
        for fut in asyncio.as_completed(tasks):
            _, ok = await fut
            if ok:
                ok_count += 1
            else:
                fail_count += 1
    return ok_count, fail_count


def download_mmcifs(
    pdb_ids: list[str],
    dest_dir: Path,
    concurrency: int = 16,
) -> tuple[int, int]:
    """Synchronous wrapper for parallel mmCIF downloading."""
    return asyncio.run(download_mmcifs_async(pdb_ids, dest_dir, concurrency=concurrency))
