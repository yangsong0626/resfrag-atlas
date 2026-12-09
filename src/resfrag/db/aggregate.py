"""DuckDB-powered cluster-deduplicated aggregation, PMI enrichment, and SQLite DB builder."""

from __future__ import annotations

import datetime as dt
import logging
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import duckdb
from scipy.stats import fisher_exact

from resfrag.config import PipelineConfig
from resfrag.db.schema import SCHEMA_SQL
from resfrag.etl.fragmentation import compute_fragment_properties

logger = logging.getLogger(__name__)


@dataclass
class BuildDBSummary:
    db_path: Path
    total_raw_rows: int
    unique_pdbs: int
    unique_clusters: int
    unique_fragments: int
    stat_buckets: int
    pair_buckets: int
    exemplars_saved: int


def build_sqlite_database(cfg: PipelineConfig, prior_strength: float = 5.0) -> BuildDBSummary:
    """Aggregate Parquet ETL shards via DuckDB into the serving SQLite database."""
    parquet_files = sorted(cfg.paths.parquet_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {cfg.paths.parquet_dir}")

    glob_pattern = str(cfg.paths.parquet_dir / "*.parquet")
    logger.info("Aggregating %d Parquet shard(s) via DuckDB...", len(parquet_files))

    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW raw_rows AS SELECT * FROM read_parquet('{glob_pattern}')")

    # Overview counts
    total_raw_rows, unique_pdbs, unique_clusters = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT pdb_id), COUNT(DISTINCT cluster_id) FROM raw_rows"
    ).fetchone()
    logger.info(
        "Loaded %d raw rows across %d PDBs and %d 30%%-sequence clusters",
        total_raw_rows, unique_pdbs, unique_clusters,
    )

    # 1. Unique fragments + dominant attachment_smiles + cofactor fraction
    frag_rows = con.execute("""
        WITH attach_rank AS (
            SELECT
                frag_id,
                frag_level,
                frag_smiles,
                attachment_smiles,
                n_exit_vectors,
                COUNT(*) AS cnt,
                ROW_NUMBER() OVER (PARTITION BY frag_id ORDER BY COUNT(*) DESC, attachment_smiles ASC) AS rn
            FROM raw_rows
            GROUP BY frag_id, frag_level, frag_smiles, attachment_smiles, n_exit_vectors
        ),
        cof_stats AS (
            SELECT
                frag_id,
                AVG(CASE WHEN is_cofactor THEN 1.0 ELSE 0.0 END) AS cof_frac
            FROM raw_rows
            GROUP BY frag_id
        )
        SELECT
            a.frag_id,
            a.frag_level,
            a.frag_smiles,
            a.attachment_smiles,
            a.n_exit_vectors,
            c.cof_frac
        FROM attach_rank a
        JOIN cof_stats c USING (frag_id)
        WHERE a.rn = 1
    """).fetchall()

    logger.info("Computing RDKit medicinal chemistry properties for %d unique fragments...", len(frag_rows))
    fragment_records: list[tuple] = []
    for frag_id, frag_level, smiles, attach_smiles, n_exit, cof_frac in frag_rows:
        props = compute_fragment_properties(smiles)
        if props is None:
            continue
        fragment_records.append((
            frag_id,
            frag_level,
            smiles,
            attach_smiles,
            int(n_exit),
            props.mw,
            props.heavy_atoms,
            props.clogp,
            props.tpsa,
            props.hbd,
            props.hba,
            props.rot_bonds,
            props.fsp3,
            props.qed,
            props.sa_score,
            int(props.pains_flag),
            int(cof_frac > 0.5),
        ))

    # 2. Cluster-deduplicated statistics per (residue, part, interaction_type, frag_level, frag_id)
    # Count distinct (cluster_id, frag_id) per bucket, plus background totals per (part, frag_level)
    bucket_agg = con.execute("""
        WITH best_attach AS (
            SELECT
                residue, part, interaction_type, frag_level, frag_id,
                attachment_smiles, contact_atom_idxs,
                ROW_NUMBER() OVER (
                    PARTITION BY residue, part, interaction_type, frag_level, frag_id
                    ORDER BY COUNT(*) DESC, attachment_smiles ASC
                ) AS rn
            FROM raw_rows
            GROUP BY residue, part, interaction_type, frag_level, frag_id, attachment_smiles, contact_atom_idxs
        ),
        stats AS (
            SELECT
                residue,
                part,
                interaction_type,
                frag_level,
                frag_id,
                COUNT(*) AS raw_count,
                COUNT(DISTINCT cluster_id) AS nr_cluster_count,
                COUNT(DISTINCT CASE WHEN NOT is_cofactor THEN cluster_id END) AS nr_druglike_clusters,
                COUNT(DISTINCT ligand_ccd) AS unique_lig_count,
                MEDIAN(resolution) AS median_resolution,
                AVG(distance) AS mean_distance,
                AVG(angle) AS mean_angle
            FROM raw_rows
            GROUP BY residue, part, interaction_type, frag_level, frag_id
        ),
        bucket_totals AS (
            SELECT
                residue, part, interaction_type, frag_level,
                SUM(nr_cluster_count) AS bucket_nr_total
            FROM stats
            GROUP BY residue, part, interaction_type, frag_level
        ),
        frag_totals AS (
            SELECT
                part, frag_level, frag_id,
                SUM(nr_cluster_count) AS frag_nr_total
            FROM stats
            GROUP BY part, frag_level, frag_id
        ),
        global_totals AS (
            SELECT
                part, frag_level,
                SUM(nr_cluster_count) AS global_nr_total
            FROM stats
            GROUP BY part, frag_level
        )
        SELECT
            s.residue,
            s.part,
            s.interaction_type,
            s.frag_level,
            s.frag_id,
            b.attachment_smiles,
            b.contact_atom_idxs,
            s.raw_count,
            s.nr_cluster_count,
            s.nr_druglike_clusters,
            s.unique_lig_count,
            bt.bucket_nr_total,
            ft.frag_nr_total,
            gt.global_nr_total,
            s.median_resolution,
            s.mean_distance,
            s.mean_angle
        FROM stats s
        JOIN best_attach b
          ON s.residue = b.residue
         AND s.part = b.part
         AND s.interaction_type = b.interaction_type
         AND s.frag_level = b.frag_level
         AND s.frag_id = b.frag_id
         AND b.rn = 1
        JOIN bucket_totals bt
          ON s.residue = bt.residue
         AND s.part = bt.part
         AND s.interaction_type = bt.interaction_type
         AND s.frag_level = bt.frag_level
        JOIN frag_totals ft
          ON s.part = ft.part
         AND s.frag_level = ft.frag_level
         AND s.frag_id = ft.frag_id
        JOIN global_totals gt
          ON s.part = gt.part
         AND s.frag_level = gt.frag_level
    """).fetchall()

    valid_frag_ids = {r[0] for r in fragment_records}
    stat_records: list[tuple] = []
    for row in bucket_agg:
        (
            residue, part, itype, flevel, frag_id,
            best_attach, contact_idxs,
            raw_cnt, nr_cnt, nr_drug_cnt, uniq_lig,
            bucket_tot, frag_tot, global_tot,
            med_res, mean_d, mean_ang,
        ) = row
        if frag_id not in valid_frag_ids:
            continue

        c_rf = int(nr_cnt)
        n_r = max(1, int(bucket_tot))
        c_f = max(1, int(frag_tot))
        N = max(1, int(global_tot))

        freq_in_bucket = c_rf / n_r
        p_bg = c_f / N
        enrichment = freq_in_bucket / p_bg if p_bg > 0 else 1.0

        # Discounted PMI (Pantel & Lin shrinkage): prevents noisy singletons from outranking
        # multi-cluster validated motifs while preserving strong specificity enrichment.
        raw_pmi = math.log2(enrichment) if enrichment > 0 else 0.0
        discount = c_rf / (c_rf + prior_strength)
        pmi = raw_pmi * discount

        # Balanced ranking score: rewards both broad independent cluster support & high specificity
        balanced = math.log1p(c_rf) * max(0.15, pmi + 1.0)

        # Fisher's exact test (one-sided greater) for buckets with >= 2 cluster observations
        pval: float | None = None
        if c_rf >= 2 and N >= n_r:
            a = c_rf
            b = max(0, n_r - c_rf)
            c = max(0, c_f - c_rf)
            d = max(0, N - a - b - c)
            try:
                _, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
                pval = float(pval)
            except Exception:
                pval = None

        stat_records.append((
            residue,
            part,
            itype,
            flevel,
            frag_id,
            best_attach,
            contact_idxs,
            int(raw_cnt),
            c_rf,
            int(nr_drug_cnt),
            int(uniq_lig),
            round(freq_in_bucket, 6),
            round(enrichment, 4),
            round(pmi, 4),
            round(balanced, 4),
            pval,
            round(float(med_res), 3) if med_res is not None else None,
            round(float(mean_d), 3) if mean_d is not None else None,
            round(float(mean_ang), 2) if mean_ang is not None else None,
        ))

    # 3. Top-K best-resolution distinct-cluster exemplars per (residue, part, itype, frag_level, frag_id)
    max_ex = cfg.etl.max_exemplars_per_bucket
    exemplar_rows = con.execute(f"""
        WITH per_cluster AS (
            SELECT
                residue, part, interaction_type, frag_level, frag_id,
                pdb_id, chain_id, res_seq, cluster_id,
                ligand_ccd, ligand_smiles, is_cofactor,
                resolution, distance, angle, canonical_3d_mol,
                ROW_NUMBER() OVER (
                    PARTITION BY residue, part, interaction_type, frag_level, frag_id, cluster_id
                    ORDER BY COALESCE(resolution, 99.0) ASC, distance ASC
                ) AS cluster_rn
            FROM raw_rows
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY residue, part, interaction_type, frag_level, frag_id
                    ORDER BY is_cofactor ASC, COALESCE(resolution, 99.0) ASC, distance ASC
                ) AS bucket_rn
            FROM per_cluster
            WHERE cluster_rn = 1
        )
        SELECT
            residue, part, interaction_type, frag_level, frag_id,
            pdb_id, chain_id, res_seq, cluster_id,
            ligand_ccd, ligand_smiles, is_cofactor,
            resolution, distance, angle, canonical_3d_mol
        FROM ranked
        WHERE bucket_rn <= {max_ex}
    """).fetchall()

    # 4. Dual-residue bridging fragments (same physical building_block contacting two distinct residues)
    has_span = any(
        col[0] == "ligand_atom_span"
        for col in con.execute("DESCRIBE raw_rows").fetchall()
    )
    pair_rows: list[tuple] = []
    if has_span:
        pair_rows = con.execute("""
            WITH bb AS (
                SELECT
                    pdb_id, ligand_ccd, cluster_id, chain_id, res_seq,
                    residue, part, interaction_type, frag_id, attachment_smiles,
                    ligand_atom_span, is_cofactor, resolution
                FROM raw_rows
                WHERE frag_level = 'building_block'
                  AND ligand_atom_span IS NOT NULL
                  AND ligand_atom_span <> ''
            ),
            pairs AS (
                SELECT
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN a.residue ELSE b.residue
                    END AS res1,
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN a.part ELSE b.part
                    END AS part1,
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN a.interaction_type ELSE b.interaction_type
                    END AS itype1,
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN b.residue ELSE a.residue
                    END AS res2,
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN b.part ELSE a.part
                    END AS part2,
                    CASE
                        WHEN (a.residue, a.part, a.interaction_type) <= (b.residue, b.part, b.interaction_type)
                        THEN b.interaction_type ELSE a.interaction_type
                    END AS itype2,
                    a.frag_id,
                    a.attachment_smiles,
                    a.cluster_id,
                    a.is_cofactor,
                    a.resolution,
                    a.pdb_id,
                    a.ligand_ccd
                FROM bb a
                JOIN bb b
                  ON a.pdb_id = b.pdb_id
                 AND a.ligand_ccd = b.ligand_ccd
                 AND a.frag_id = b.frag_id
                 AND a.ligand_atom_span = b.ligand_atom_span
                 AND (a.chain_id, a.res_seq) < (b.chain_id, b.res_seq)
            ),
            best_ex AS (
                SELECT
                    res1, part1, itype1, res2, part2, itype2, frag_id,
                    attachment_smiles, pdb_id, ligand_ccd,
                    ROW_NUMBER() OVER (
                        PARTITION BY res1, part1, itype1, res2, part2, itype2, frag_id
                        ORDER BY is_cofactor ASC, COALESCE(resolution, 99.0) ASC
                    ) AS rn
                FROM pairs
            )
            SELECT
                p.res1, p.part1, p.itype1,
                p.res2, p.part2, p.itype2,
                p.frag_id,
                e.attachment_smiles,
                COUNT(*) AS raw_count,
                COUNT(DISTINCT p.cluster_id) AS nr_cluster_count,
                COUNT(DISTINCT CASE WHEN NOT p.is_cofactor THEN p.cluster_id END) AS nr_druglike_clusters,
                MEDIAN(p.resolution) AS median_resolution,
                e.pdb_id,
                e.ligand_ccd
            FROM pairs p
            JOIN best_ex e
              ON p.res1 = e.res1 AND p.part1 = e.part1 AND p.itype1 = e.itype1
             AND p.res2 = e.res2 AND p.part2 = e.part2 AND p.itype2 = e.itype2
             AND p.frag_id = e.frag_id AND e.rn = 1
            GROUP BY
                p.res1, p.part1, p.itype1, p.res2, p.part2, p.itype2,
                p.frag_id, e.attachment_smiles, e.pdb_id, e.ligand_ccd
        """).fetchall()

    con.close()

    # Write fresh SQLite DB atomically
    db_path = cfg.paths.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    sq = sqlite3.connect(str(tmp_db))
    try:
        sq.executescript(SCHEMA_SQL)
        sq.executemany(
            """
            INSERT INTO fragments (
                frag_id, frag_level, smiles, attachment_smiles, n_exit_vectors,
                mw, heavy_atoms, clogp, tpsa, hbd, hba, rot_bonds,
                fsp3, qed, sa_score, pains_flag, is_cofactor_like
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fragment_records,
        )
        sq.executemany(
            """
            INSERT INTO residue_fragment_stats (
                residue, part, interaction_type, frag_level, frag_id,
                best_attachment_smiles, contact_atom_idxs,
                raw_count, nr_cluster_count, nr_druglike_clusters, unique_lig_count,
                freq_in_bucket, enrichment_ratio, pmi_score, balanced_score,
                fisher_pvalue, median_resolution, mean_distance, mean_angle
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            stat_records,
        )
        sq.executemany(
            """
            INSERT INTO interaction_exemplars (
                residue, part, interaction_type, frag_level, frag_id,
                pdb_id, chain_id, res_seq, cluster_id,
                ligand_ccd, ligand_smiles, is_cofactor,
                resolution, distance, angle, canonical_3d_mol
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r[0], r[1], r[2], r[3], r[4],
                    r[5], r[6], int(r[7]), int(r[8]),
                    r[9], r[10], int(bool(r[11])),
                    float(r[12]) if r[12] is not None else None,
                    float(r[13]) if r[13] is not None else None,
                    float(r[14]) if r[14] is not None else None,
                    r[15],
                )
                for r in exemplar_rows
                if r[4] in valid_frag_ids
            ],
        )
        valid_pair_rows = [
            (
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                int(r[8]), int(r[9]), int(r[10]),
                round(float(r[11]), 3) if r[11] is not None else None,
                r[12], r[13],
            )
            for r in pair_rows
            if r[6] in valid_frag_ids
        ]
        sq.executemany(
            """
            INSERT INTO residue_pair_fragment_stats (
                res1, part1, itype1, res2, part2, itype2, frag_id,
                best_attachment_smiles, raw_count, nr_cluster_count,
                nr_druglike_clusters, median_resolution, exemplar_pdb, exemplar_ccd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            valid_pair_rows,
        )
        meta = [
            ("pipeline_name", cfg.name),
            ("built_at_utc", dt.datetime.now(dt.timezone.utc).isoformat()),
            ("total_raw_rows", str(total_raw_rows)),
            ("unique_pdbs", str(unique_pdbs)),
            ("unique_clusters", str(unique_clusters)),
            ("unique_fragments", str(len(fragment_records))),
            ("stat_buckets", str(len(stat_records))),
            ("pair_buckets", str(len(valid_pair_rows))),
            ("exemplars_saved", str(len(exemplar_rows))),
            ("cluster_identity_pct", str(cfg.fetch.cluster_identity)),
            ("max_resolution", str(cfg.fetch.max_resolution)),
        ]
        sq.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", meta)
        sq.commit()
    finally:
        sq.close()

    tmp_db.replace(db_path)
    logger.info(
        "Built SQLite database at %s (%d fragments, %d residue stats, %d pair-bridging stats, %d exemplars)",
        db_path, len(fragment_records), len(stat_records), len(valid_pair_rows), len(exemplar_rows),
    )
    return BuildDBSummary(
        db_path=db_path,
        total_raw_rows=int(total_raw_rows),
        unique_pdbs=int(unique_pdbs),
        unique_clusters=int(unique_clusters),
        unique_fragments=len(fragment_records),
        stat_buckets=len(stat_records),
        pair_buckets=len(valid_pair_rows),
        exemplars_saved=len(exemplar_rows),
    )
