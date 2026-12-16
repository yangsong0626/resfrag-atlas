"""Typer CLI for ResFrag Atlas ETL, database building, and CADD/Agent queries."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from resfrag.config import PipelineConfig
from resfrag.db.aggregate import build_sqlite_database
from resfrag.etl.pipeline import (
    prefetch_ccds_for_mmcifs,
    run_etl_pipeline,
    run_streaming_etl_pipeline,
)
from resfrag.fetch.ccd_cache import build_bulk_ccd_index, download_components_cif
from resfrag.fetch.rcsb_client import (
    download_mmcifs,
    download_sequence_clusters,
    load_pdb_cluster_map,
    query_rcsb_ligand_entries,
)
from resfrag.query.engine import ResFragQueryEngine

app = typer.Typer(
    name="resfrag",
    help="ResFrag Atlas: RCSB PDB Residue-Fragment Interaction Dictionary & Agent Engine",
    no_args_is_help=True,
)
console = Console()


def _default_db() -> Path:
    for p in (Path("data/full/resfrag_full.sqlite"), Path("data/pilot/resfrag_pilot.sqlite")):
        if p.exists():
            return p
    return Path("data/full/resfrag_full.sqlite")


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        # Silence per-request httpx logs so long Colab/cloud runs stay clean & lag-free
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


@app.command()
def fetch(
    config: Path = typer.Option(Path("configs/pilot_1000.yaml"), "--config", "-c"),
    max_entries: Optional[int] = typer.Option(None, "--max-entries", help="Override config max_entries"),
    fetch_ccds: bool = typer.Option(True, "--fetch-ccds/--no-fetch-ccds", help="Also download CCD definitions for ligands"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Query RCSB Search API v2 and download cluster-diverse mmCIF structures."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    if max_entries is not None:
        cfg.fetch.max_entries = max_entries
    cfg.ensure_dirs()

    cluster_map: dict[str, int] = {}
    if cfg.fetch.use_rcsb_clusters:
        download_sequence_clusters(cfg.paths.clusters_file, identity=cfg.fetch.cluster_identity)
        cluster_map = load_pdb_cluster_map(cfg.paths.clusters_file)

    pdb_ids = query_rcsb_ligand_entries(cfg.fetch, cluster_map=cluster_map, diverse_per_cluster=True)
    id_list_path = cfg.paths.data_dir / "selected_pdb_ids.txt"
    id_list_path.write_text("\n".join(pdb_ids) + "\n", encoding="utf-8")
    console.print(f"[green]Selected {len(pdb_ids)} PDB entries[/green] -> {id_list_path}")

    ok, fail = download_mmcifs(pdb_ids, cfg.paths.mmcif_dir, concurrency=cfg.fetch.concurrency)
    console.print(f"[bold green]Downloaded/cached {ok} mmCIF files[/bold green] ({fail} failed)")

    if fetch_ccds:
        cif_files = sorted(cfg.paths.mmcif_dir.glob("*.cif.gz"))
        ccd_ok, ccd_fail = prefetch_ccds_for_mmcifs(cif_files, cfg)
        console.print(f"[bold green]Prefetched {ccd_ok} ligand CCD definitions[/bold green] ({ccd_fail} failed)")


@app.command()
def etl(
    config: Path = typer.Option(Path("configs/pilot_1000.yaml"), "--config", "-c"),
    shard_index: int = typer.Option(0, "--shard-index", help="0-based shard index for cloud fan-out"),
    num_shards: int = typer.Option(1, "--num-shards", help="Total number of cloud shards"),
    prefetch_ccds: bool = typer.Option(True, "--prefetch-ccds/--no-prefetch-ccds"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run resumable multiprocess ETL extracting residue-fragment interactions to Parquet."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    if workers is not None:
        cfg.etl.workers = workers
    summary = run_etl_pipeline(
        cfg,
        shard_index=shard_index,
        num_shards=num_shards,
        prefetch_ccds=prefetch_ccds,
    )
    console.print(
        f"[bold green]ETL complete[/bold green]: {summary.processed_pdbs} PDBs processed, "
        f"{summary.total_rows:,} interaction-fragment rows written across {summary.parquet_files_written} parquet shard(s)."
    )


@app.command("stream-etl")
def stream_etl(
    config: Path = typer.Option(Path("configs/full_rcsb.yaml"), "--config", "-c"),
    max_entries: Optional[int] = typer.Option(None, "--max-entries", help="Cap PDB entries (None = all qualifying RCSB)"),
    diverse_per_cluster: bool = typer.Option(
        True,
        "--diverse-per-cluster/--no-diverse-per-cluster",
        help="When capping max_entries, sample 1 sharpest PDB per 30% sequence cluster first",
    ),
    scratch_dir: Path = typer.Option(Path("/tmp/resfrag_mmcif_batch"), "--scratch-dir"),
    shard_index: int = typer.Option(0, "--shard-index"),
    num_shards: int = typer.Option(1, "--num-shards"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", "-b"),
    keep_mmcifs: bool = typer.Option(False, "--keep-mmcifs", help="Keep downloaded mmCIF files instead of deleting per batch"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Colab/Cloud streaming ETL: download batch -> process -> write Parquet -> delete mmCIFs.

    Ideal for Google Colab + Google Drive: keeps local disk usage under ~500 MB while
    safely checkpointing every batch to durable storage for automatic resume after disconnects.
    """
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    if max_entries is not None:
        cfg.fetch.max_entries = max_entries
    if workers is not None:
        cfg.etl.workers = workers
    if batch_size is not None:
        cfg.etl.batch_size = batch_size
    cfg.ensure_dirs()

    # 1. Ensure bulk zero-HTTP CCD SQLite index exists
    if not cfg.paths.ccd_index_db.exists():
        cif_path = cfg.paths.ccd_index_db.parent / "components.cif.gz"
        if not cif_path.exists():
            download_components_cif(cif_path)
        n_ccd = build_bulk_ccd_index(cif_path, cfg.paths.ccd_index_db)
        console.print(f"[green]Built bulk CCD index ({n_ccd:,} ligands)[/green] -> {cfg.paths.ccd_index_db}")
        if not keep_mmcifs and cif_path.exists():
            cif_path.unlink(missing_ok=True)

    # 2. Ensure sequence clusters & target PDB ID list exist (cached on durable drive for resume!)
    cluster_map: dict[str, int] = {}
    if cfg.fetch.use_rcsb_clusters:
        download_sequence_clusters(cfg.paths.clusters_file, identity=cfg.fetch.cluster_identity)
        cluster_map = load_pdb_cluster_map(cfg.paths.clusters_file)

    id_list_path = cfg.paths.data_dir / "selected_pdb_ids.txt"
    if id_list_path.exists() and id_list_path.stat().st_size > 10:
        pdb_ids = [ln.strip().upper() for ln in id_list_path.read_text().splitlines() if ln.strip()]
        console.print(f"[green]Resuming with cached target list[/green]: {len(pdb_ids):,} PDB entries ({id_list_path})")
    else:
        pdb_ids = query_rcsb_ligand_entries(
            cfg.fetch,
            cluster_map=cluster_map,
            diverse_per_cluster=diverse_per_cluster,
        )
        id_list_path.write_text("\n".join(pdb_ids) + "\n", encoding="utf-8")
        console.print(f"[green]Selected {len(pdb_ids):,} PDB entries[/green] -> {id_list_path}")

    # 3. Stream batches cleanly
    summary = run_streaming_etl_pipeline(
        cfg=cfg,
        pdb_ids=pdb_ids,
        scratch_mmcif_dir=scratch_dir,
        shard_index=shard_index,
        num_shards=num_shards,
        cleanup_batch_files=not keep_mmcifs,
    )
    console.print(
        f"[bold green]Streaming ETL complete[/bold green]: {summary.processed_pdbs:,} PDBs processed, "
        f"{summary.total_rows:,} rows written across {summary.parquet_files_written} new parquet shard(s)."
    )


@app.command("sync-incremental")
def sync_incremental(
    config: Path = typer.Option(Path("configs/full_rcsb.yaml"), "--config", "-c"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO release date YYYY-MM-DD (defaults to DB built_at_utc)"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w"),
    rebuild_db: bool = typer.Option(True, "--rebuild-db/--no-rebuild-db"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Incrementally fetch & process newly released RCSB PDB entries since the last database build."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    if workers is not None:
        cfg.etl.workers = workers
    cfg.ensure_dirs()

    since_date = since
    if not since_date and cfg.paths.db_path.exists():
        ov = ResFragQueryEngine(cfg.paths.db_path).get_overview()
        built = ov.get("metadata", {}).get("built_at_utc", "")
        if len(built) >= 10:
            since_date = built[:10]
    if not since_date:
        raise typer.BadParameter("Provide --since YYYY-MM-DD when no existing database metadata is found.")

    console.print(f"[cyan]Querying RCSB for new PDB entries released >= {since_date}...[/cyan]")
    new_ids = query_rcsb_ligand_entries(cfg.fetch, since_date=since_date)
    console.print(f"[green]Found {len(new_ids):,} newly released qualifying PDB entries[/green]")
    if not new_ids:
        return

    summary = run_streaming_etl_pipeline(
        cfg=cfg,
        pdb_ids=new_ids,
        scratch_mmcif_dir=Path("/tmp/resfrag_incremental_batch"),
        cleanup_batch_files=True,
    )
    console.print(
        f"[bold green]Incremental ETL complete[/bold green]: {summary.processed_pdbs:,} new PDBs, "
        f"{summary.total_rows:,} new rows."
    )
    if rebuild_db and summary.parquet_files_written > 0:
        db_sum = build_sqlite_database(cfg)
        console.print(f"[bold green]Rebuilt DB[/bold green]: {db_sum.db_path} ({db_sum.unique_pdbs:,} PDBs)")


@app.command("build-ccd-index")
def build_ccd_index_cmd(
    config: Path = typer.Option(Path("configs/full_rcsb.yaml"), "--config", "-c"),
    components_cif: Optional[Path] = typer.Option(
        None, "--components-cif", help="Local path to RCSB components.cif.gz (downloads if omitted)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Download RCSB components.cif.gz (~90 MB) and compile a zero-HTTP SQLite CCD index for cloud ETL."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    cfg.ensure_dirs()
    cif_path = components_cif or (cfg.paths.ccd_index_db.parent / "components.cif.gz")
    if not cif_path.exists():
        download_components_cif(cif_path)
    n = build_bulk_ccd_index(cif_path, cfg.paths.ccd_index_db)
    console.print(f"[bold green]Indexed {n:,} CCD ligands[/bold green] -> {cfg.paths.ccd_index_db}")


@app.command("build-db")
def build_db(
    config: Path = typer.Option(Path("configs/pilot_1000.yaml"), "--config", "-c"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Aggregate Parquet shards via DuckDB into the serving SQLite knowledge base."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config)
    summary = build_sqlite_database(cfg)
    console.print(
        f"[bold green]Database built[/bold green]: {summary.db_path}\n"
        f"  PDBs: {summary.unique_pdbs:,} | 30%-Seq Clusters: {summary.unique_clusters:,} | "
        f"Raw Rows: {summary.total_raw_rows:,}\n"
        f"  Unique Fragments: {summary.unique_fragments:,} | Stat Buckets: {summary.stat_buckets:,} | "
        f"Pair Bridges: {summary.pair_buckets:,} | 3D Exemplars: {summary.exemplars_saved:,}"
    )


@app.command()
def stats(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite DB (defaults to data/full/resfrag_full.sqlite if present)"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show database overview and per-amino-acid coverage."""
    resolved_db = db or _default_db()
    eng = ResFragQueryEngine(resolved_db)
    info = eng.get_overview()
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return

    meta = info["metadata"]
    console.print(f"[bold]ResFrag Atlas DB[/bold]: {resolved_db}")
    console.print(
        f"PDBs: {meta.get('unique_pdbs')} | 30% Clusters: {meta.get('unique_clusters')} | "
        f"Unique Fragments: {meta.get('unique_fragments')} | Stat Buckets: {meta.get('stat_buckets')}"
    )
    tbl = Table(title="Sidechain Building-Block Coverage by Amino Acid")
    tbl.add_column("Residue", style="cyan bold")
    tbl.add_column("Unique Fragments", justify="right")
    tbl.add_column("Drug-like Cluster Hits", justify="right")
    for r in info["amino_acids"]:
        tbl.add_row(r["residue"], str(r["unique_building_blocks"]), str(r["druglike_cluster_hits"]))
    console.print(tbl)


@app.command()
def lookup(
    residue: str = typer.Argument(..., help="1- or 3-letter amino acid code (e.g., ASP, TYR, W)"),
    db: Optional[Path] = typer.Option(None, "--db"),
    part: str = typer.Option("sidechain", "--part", help="sidechain | backbone_N | backbone_O"),
    interaction_type: Optional[list[str]] = typer.Option(None, "--type", "-t"),
    level: str = typer.Option("building_block", "--level", help="motif | building_block | ring_core"),
    sort_by: str = typer.Option("balanced", "--sort", help="balanced | pmi | enrichment | frequency"),
    include_cofactors: bool = typer.Option(False, "--include-cofactors"),
    mw_max: Optional[float] = typer.Option(None, "--mw-max"),
    min_clusters: int = typer.Option(1, "--min-clusters"),
    top: int = typer.Option(15, "--top", "-k"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Lookup ranked PDB-validated fragments interacting with an amino acid."""
    eng = ResFragQueryEngine(db or _default_db())
    rows = eng.lookup_residue_fragments(
        residue=residue,
        part=part,
        interaction_types=interaction_type or None,
        frag_level=level,
        sort_by=sort_by,
        exclude_cofactors=not include_cofactors,
        mw_max=mw_max,
        min_nr_clusters=min_clusters,
        top_k=top,
    )
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    tbl = Table(title=f"{residue.upper()} ({part}) — {level} sorted by {sort_by}")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Interaction", style="magenta")
    tbl.add_column("Attachment SMILES ([*] exit)", style="green")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("PMI", justify="right", style="cyan")
    tbl.add_column("O/E", justify="right")
    tbl.add_column("MW", justify="right")
    tbl.add_column("cLogP", justify="right")
    tbl.add_column("Exemplar PDB")

    for i, r in enumerate(rows, start=1):
        ex = r.get("exemplars", [])
        ex_str = (
            f"{ex[0]['pdb_id']}:{ex[0]['ligand_ccd']} ({ex[0]['resolution']:.2f}A)"
            if ex and ex[0].get("resolution") is not None
            else (f"{ex[0]['pdb_id']}:{ex[0]['ligand_ccd']}" if ex else "-")
        )
        tbl.add_row(
            str(i),
            r["interaction_type"],
            r["attachment_smiles"],
            str(r["nr_count"]),
            f"{r['pmi_score']:+.2f}",
            f"{r['enrichment_ratio']:.1f}x",
            f"{r['mw']:.0f}",
            f"{r['clogp']:+.1f}",
            ex_str,
        )
    console.print(tbl)


@app.command()
def isostere(
    smiles: str = typer.Argument(..., help="Query fragment SMILES to replace"),
    residue: str = typer.Option(..., "--residue", "-r"),
    db: Optional[Path] = typer.Option(None, "--db"),
    part: str = typer.Option("sidechain", "--part"),
    interaction_type: Optional[str] = typer.Option(None, "--type", "-t"),
    max_tanimoto: float = typer.Option(0.5, "--max-tanimoto"),
    top: int = typer.Option(10, "--top", "-k"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Find PDB-validated bioisosteric replacements for a fragment at a target residue."""
    eng = ResFragQueryEngine(db or _default_db())
    res = eng.find_interaction_bioisosteres(
        query_smiles=smiles,
        residue=residue,
        part=part,
        interaction_type=interaction_type,
        max_tanimoto=max_tanimoto,
        top_k=top,
    )
    if as_json:
        typer.echo(json.dumps(res, indent=2))
        return

    tbl = Table(title=f"Bioisosteres for {res['query_smiles']} @ {res['target_residue']} ({res['interaction_type']})")
    tbl.add_column("Replacement ([*] exit)", style="green")
    tbl.add_column("Interaction", style="magenta")
    tbl.add_column("Sim", justify="right")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("PMI", justify="right", style="cyan")
    tbl.add_column("MW", justify="right")
    tbl.add_column("TPSA", justify="right")
    for r in res["replacements"]:
        tbl.add_row(
            r["attachment_smiles"],
            r["interaction_type"],
            f"{r['tanimoto_to_query']:.2f}",
            str(r["nr_count"]),
            f"{r['pmi_score']:+.2f}",
            f"{r['mw']:.0f}",
            f"{r['tpsa']:.0f}",
        )
    console.print(tbl)


@app.command()
def explain(
    smiles: str = typer.Argument(..., help="Fragment SMILES to profile across all 20 amino acids"),
    db: Optional[Path] = typer.Option(None, "--db"),
    top: int = typer.Option(15, "--top", "-k"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Reverse lookup: reveal which amino acids prefer a fragment across PDB."""
    eng = ResFragQueryEngine(db or _default_db())
    res = eng.explain_fragment_preference(smiles=smiles, top_k=top)
    if as_json:
        typer.echo(json.dumps(res, indent=2))
        return

    tbl = Table(title=f"Amino Acid Preference Profile for {res['query_smiles']}")
    tbl.add_column("Residue", style="cyan bold")
    tbl.add_column("Part")
    tbl.add_column("Interaction", style="magenta")
    tbl.add_column("Level")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("PMI", justify="right")
    tbl.add_column("O/E", justify="right")
    for r in res["preferred_residues"]:
        tbl.add_row(
            r["residue"],
            r["part"],
            r["interaction_type"],
            r["frag_level"],
            str(r["nr_count"]),
            f"{r['pmi_score']:+.2f}",
            f"{r['enrichment_ratio']:.1f}x",
        )
    console.print(tbl)


@app.command()
def pair(
    res1: str = typer.Argument(..., help="First amino acid (e.g. ASP)"),
    res2: str = typer.Argument(..., help="Second amino acid (e.g. TYR)"),
    db: Optional[Path] = typer.Option(None, "--db"),
    part1: Optional[str] = typer.Option(None, "--part1"),
    part2: Optional[str] = typer.Option(None, "--part2"),
    min_clusters: int = typer.Option(1, "--min-clusters"),
    top: int = typer.Option(15, "--top", "-k"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Lookup single building-block fragments bridging two residues simultaneously."""
    eng = ResFragQueryEngine(db or _default_db())
    rows = eng.lookup_residue_pair_fragments(
        res1=res1, res2=res2, part1=part1, part2=part2, min_nr_clusters=min_clusters, top_k=top
    )
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    tbl = Table(title=f"Dual-Residue Bridging Fragments: {res1.upper()} + {res2.upper()}")
    tbl.add_column("Anchor 1", style="cyan")
    tbl.add_column("Anchor 2", style="magenta")
    tbl.add_column("Attachment SMILES ([*] exit)", style="green")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("MW", justify="right")
    tbl.add_column("Exemplar PDB")
    for r in rows:
        a1 = f"{r['res1']}({r['part1']}:{r['itype1']})"
        a2 = f"{r['res2']}({r['part2']}:{r['itype2']})"
        ex = f"{r['exemplar_pdb']}:{r['exemplar_ccd']}" if r.get("exemplar_pdb") else "-"
        tbl.add_row(a1, a2, r["attachment_smiles"], str(r["nr_count"]), f"{r['mw']:.0f}", ex)
    console.print(tbl)


@app.command("pocket-seed")
def pocket_seed(
    pdb_id: Optional[str] = typer.Option(None, "--pdb", help="4-letter RCSB PDB ID (auto-fetched & cached)"),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="Local .pdb / .cif / .cif.gz protein structure"),
    db: Optional[Path] = typer.Option(None, "--db"),
    ligand_ccd: Optional[str] = typer.Option(None, "--ligand", help="Reference ligand CCD code defining the pocket"),
    center: Optional[str] = typer.Option(None, "--center", help="Pocket center 'x,y,z' in Angstroms"),
    residues: Optional[str] = typer.Option(None, "--residues", help="Explicit hotspots like 'A:189,A:215,A:228'"),
    radius: float = typer.Option(6.5, "--radius"),
    max_placed: int = typer.Option(30, "--max-placed"),
    min_clusters: int = typer.Option(3, "--min-clusters"),
    mw_max: float = typer.Option(240.0, "--mw-max"),
    medchem_clean: bool = typer.Option(True, "--medchem-clean/--no-medchem-clean"),
    out_sdf: Optional[Path] = typer.Option(None, "--out", "-o", help="Write 3D placed fragment cloud to .sdf"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Analyze a target protein pocket and project clash-free 3D PDB-validated fragments into it."""
    from resfrag.pocket.analyzer import analyze_and_seed_pocket

    resolved_db = db or _default_db()
    center_tup = None
    if center:
        parts = [float(x.strip()) for x in center.split(",")]
        if len(parts) != 3:
            raise typer.BadParameter("--center must be 'x,y,z'")
        center_tup = (parts[0], parts[1], parts[2])
    res_list = [x.strip() for x in residues.split(",") if x.strip()] if residues else None

    result = analyze_and_seed_pocket(
        db_path=resolved_db,
        structure_path=file,
        pdb_id=pdb_id,
        ligand_ccd=ligand_ccd,
        center=center_tup,
        pocket_radius=radius,
        hotspot_residues=res_list,
        max_total_placed=max_placed,
        min_nr_clusters=min_clusters,
        mw_max=mw_max,
        medchem_clean=medchem_clean,
        mmcif_cache_dir=resolved_db.parent / "mmcif",
        output_sdf_path=out_sdf,
    )
    if as_json:
        compact = {k: v for k, v in result.items() if k not in ("pocket_pdb", "hotspot_pdb", "reference_ligand_pdb", "sdf_text")}
        for pf in compact["placed_fragments"]:
            pf.pop("mol_block", None)
        typer.echo(json.dumps(compact, indent=2))
        return

    console.print(
        f"[bold green]Pocket 3D Seeding complete[/bold green]: {result['target_name']} "
        f"(ref={result['reference_ligand'] or 'custom'}, center={result['pocket_center']})"
    )
    if out_sdf:
        console.print(f"  Saved 3D fragment cloud -> [cyan]{out_sdf}[/cyan] ({result['placed_count']} clash-free fragments)")

    tbl = Table(title=f"Top Clash-Free 3D Projected Fragments ({result['placed_count']} placed)")
    tbl.add_column("#", justify="right", style="dim")
    tbl.add_column("Anchor", style="cyan")
    tbl.add_column("Interaction", style="magenta")
    tbl.add_column("Attachment SMILES ([*] exit)", style="green")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("PMI", justify="right")
    tbl.add_column("Open [*]", justify="right")
    tbl.add_column("Wall (A)", justify="right")
    tbl.add_column("Exemplar")
    for i, pf in enumerate(result["placed_fragments"][:20], start=1):
        tbl.add_row(
            str(i),
            pf["anchor_label"],
            pf["interaction_type"],
            pf["attachment_smiles"],
            str(pf["nr_clusters"]),
            f"{pf['pmi_score']:+.2f}",
            f"{pf['open_exit_vectors']}/{pf['total_exit_vectors']}",
            f"{pf['min_protein_dist']:.2f}",
            f"{pf['exemplar_pdb']}:{pf['exemplar_ccd']}",
        )
    console.print(tbl)


@app.command("match-vector")
def match_vector_cmd(
    core_xyz: str = typer.Option(..., "--core-xyz", help="Lead core growth point 'x,y,z'"),
    anchor: str = typer.Option(..., "--anchor", help="Target residue 'CHAIN:RESSEQ' (e.g. A:189)"),
    pdb_id: Optional[str] = typer.Option(None, "--pdb"),
    file: Optional[Path] = typer.Option(None, "--file", "-f"),
    core_dir: Optional[str] = typer.Option(None, "--core-dir", help="Optional growth direction 'dx,dy,dz'"),
    max_dist: float = typer.Option(3.2, "--max-dist"),
    db: Optional[Path] = typer.Option(None, "--db"),
    out_sdf: Optional[Path] = typer.Option(None, "--out", "-o"),
    top: int = typer.Option(12, "--top", "-k"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Find clash-free 3D fragments at an anchor residue whose [*] exit vector aligns with a lead core."""
    from resfrag.pocket.analyzer import match_exit_vector_3d

    resolved_db = db or _default_db()
    c_parts = [float(x.strip()) for x in core_xyz.split(",")]
    d_parts = [float(x.strip()) for x in core_dir.split(",")] if core_dir else None
    res = match_exit_vector_3d(
        db_path=resolved_db,
        core_exit_xyz=(c_parts[0], c_parts[1], c_parts[2]),
        anchor_residue=anchor,
        structure_path=file,
        pdb_id=pdb_id,
        core_dir_xyz=(d_parts[0], d_parts[1], d_parts[2]) if d_parts else None,
        max_link_dist=max_dist,
        top_k=top,
        mmcif_cache_dir=resolved_db.parent / "mmcif",
        output_sdf_path=out_sdf,
    )
    if as_json:
        typer.echo(json.dumps(res, indent=2))
        return
    tbl = Table(title=f"3D Exit-Vector Matches -> {res['anchor_residue']} ({res['match_count']} found)")
    tbl.add_column("Attachment SMILES", style="green")
    tbl.add_column("Interaction", style="magenta")
    tbl.add_column("Link Dist (A)", justify="right", style="cyan")
    tbl.add_column("Angle (deg)", justify="right")
    tbl.add_column("Clusters", justify="right")
    tbl.add_column("PMI", justify="right")
    tbl.add_column("Exemplar")
    for m in res["matches"]:
        tbl.add_row(
            m["attachment_smiles"], m["interaction_type"],
            f"{m['link_dist_angstrom']:.2f}",
            f"{m['vector_align_deg']:.1f}" if m["vector_align_deg"] is not None else "-",
            str(m["nr_clusters"]), f"{m['pmi_score']:+.2f}", m["exemplar"],
        )
    console.print(tbl)


@app.command("install-mcp")
def install_mcp(
    config_path: Path = typer.Option(
        Path.home() / ".gemini" / "config" / "mcp_config.json",
        "--mcp-config",
        help="Target MCP JSON config file to register resfrag-atlas into",
    ),
    db: Optional[Path] = typer.Option(None, "--db"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print config JSON without writing to disk"),
) -> None:
    """Register resfrag-mcp (8 Agent tools) into your global Antigravity MCP config."""
    import shutil
    import sys

    resolved_db = (db or _default_db()).resolve()
    mcp_bin = shutil.which("resfrag-mcp") or str(Path(sys.executable).parent / "resfrag-mcp")
    entry = {
        "command": mcp_bin,
        "env": {"RESFRAG_DB_PATH": str(resolved_db)},
    }
    if dry_run:
        typer.echo(json.dumps({"mcpServers": {"resfrag-atlas": entry}}, indent=2))
        return
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    data.setdefault("mcpServers", {})["resfrag-atlas"] = entry
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    console.print(f"[bold green]Registered resfrag-atlas MCP server[/bold green] -> {config_path}")
    console.print(f"  command: {mcp_bin}\n  RESFRAG_DB_PATH: {resolved_db}")


@app.command("export-pages")
def export_pages(
    db: Optional[Path] = typer.Option(None, "--db"),
    out_dir: Path = typer.Option(Path("docs"), "--out-dir", "-o"),
    top_per_bucket: int = typer.Option(120, "--top-per-bucket"),
    min_clusters: int = typer.Option(2, "--min-clusters"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Export database into a serverless static GitHub Pages website (docs/)."""
    _setup_logging(verbose)
    from resfrag.web.static_export import export_static_pages

    resolved_db = db or _default_db()
    summary = export_static_pages(
        db_path=resolved_db,
        out_dir=out_dir,
        top_per_bucket=top_per_bucket,
        min_clusters_default=min_clusters,
    )
    console.print(
        f"[bold green]Exported static GitHub Pages site[/bold green] -> {summary['out_dir']}\n"
        f"  Single-AA entries: {summary['aa_rows']:,} | Pair bridges: {summary['pair_rows']:,} | "
        f"Total size: {summary['total_mb']:.2f} MB"
    )


@app.command()
def serve(
    db: Optional[Path] = typer.Option(None, "--db"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Start the interactive CADD 20-Amino-Acid Fragment Dictionary web server."""
    import uvicorn
    from resfrag.web.app import create_app

    resolved_db = db or _default_db()
    console.print(f"[bold green]Starting ResFrag Atlas Web Dictionary[/bold green] ({resolved_db}) -> http://{host}:{port}")
    uvicorn.run(create_app(resolved_db), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
