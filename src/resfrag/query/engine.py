"""Structured query engine backing both the CADD dictionary CLI and AI Agent MCP tools."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from resfrag.data.amino_acids import normalize_residue_name

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def _canonicalize_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Remove any dummy atoms if user passed attachment SMILES
    rw = Chem.RWMol(mol)
    for idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw.RemoveAtom(idx)
    clean = rw.GetMol()
    if clean.GetNumHeavyAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(clean)
    except Exception:
        pass
    return Chem.MolToSmiles(clean, canonical=True, isomericSmiles=False)


def _morgan_fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _MORGAN_GEN.GetFingerprint(mol)


class ResFragQueryEngine:
    """Read-only SQLite query engine for ResFrag Atlas."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"ResFrag database not found at: {self.db_path}")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def get_overview(self) -> dict[str, Any]:
        with self._connect() as con:
            meta = dict(con.execute("SELECT key, value FROM metadata").fetchall())
            aa_rows = con.execute("""
                SELECT
                    residue,
                    COUNT(DISTINCT frag_id) AS unique_building_blocks,
                    SUM(CASE WHEN part = 'sidechain' THEN nr_druglike_clusters ELSE 0 END) AS sidechain_hits,
                    SUM(CASE WHEN part IN ('backbone_N', 'backbone_O') THEN nr_druglike_clusters ELSE 0 END) AS backbone_hits,
                    SUM(nr_druglike_clusters) AS druglike_cluster_hits
                FROM residue_fragment_stats
                WHERE frag_level = 'building_block'
                GROUP BY residue
                ORDER BY residue
            """).fetchall()
            bb_row = con.execute("""
                SELECT
                    COUNT(DISTINCT frag_id) AS unique_building_blocks,
                    SUM(nr_druglike_clusters) AS druglike_cluster_hits
                FROM residue_fragment_stats
                WHERE part IN ('backbone_N', 'backbone_O') AND frag_level = 'building_block'
            """).fetchone()
            itype_rows = con.execute("""
                SELECT
                    interaction_type,
                    COUNT(*) AS bucket_count,
                    SUM(nr_druglike_clusters) AS druglike_cluster_hits
                FROM residue_fragment_stats
                WHERE frag_level = 'building_block'
                GROUP BY interaction_type
                ORDER BY druglike_cluster_hits DESC
            """).fetchall()
        return {
            "metadata": meta,
            "amino_acids": [dict(r) for r in aa_rows],
            "backbone_summary": dict(bb_row) if bb_row else {"unique_building_blocks": 0, "druglike_cluster_hits": 0},
            "interaction_types": [dict(r) for r in itype_rows],
        }

    def lookup_backbone_fragments(
        self,
        part: str = "backbone",
        interaction_types: Optional[list[str]] = None,
        frag_level: str = "building_block",
        sort_by: str = "balanced",
        exclude_cofactors: bool = True,
        exclude_pains: bool = True,
        mw_max: Optional[float] = None,
        clogp_min: Optional[float] = None,
        clogp_max: Optional[float] = None,
        tpsa_max: Optional[float] = None,
        min_nr_clusters: int = 1,
        has_exit_vector: bool = False,
        top_k: int = 20,
        include_exemplars: int = 2,
    ) -> list[dict[str, Any]]:
        """Lookup residue-independent peptide backbone (N-H / C=O) fragments pooled across all 20 AAs."""
        parts = ["backbone_N", "backbone_O"] if part in ("backbone", "all", "sidechain") else [part]
        nr_expr = "s.nr_druglike_clusters" if exclude_cofactors else "s.nr_cluster_count"

        where = [
            f"s.part IN ({','.join('?' for _ in parts)})",
            "s.frag_level = ?",
        ]
        params: list[Any] = [*parts, frag_level]
        if interaction_types:
            where.append(f"s.interaction_type IN ({','.join('?' for _ in interaction_types)})")
            params.extend(interaction_types)
        if exclude_cofactors:
            where.append("f.is_cofactor_like = 0")
        if exclude_pains:
            where.append("f.pains_flag = 0")
        if mw_max is not None:
            where.append("f.mw <= ?")
            params.append(float(mw_max))
        if clogp_min is not None:
            where.append("f.clogp >= ?")
            params.append(float(clogp_min))
        if clogp_max is not None:
            where.append("f.clogp <= ?")
            params.append(float(clogp_max))
        if tpsa_max is not None:
            where.append("f.tpsa <= ?")
            params.append(float(tpsa_max))
        if has_exit_vector:
            where.append("f.n_exit_vectors >= 1")

        sql = f"""
            SELECT
                'BACKBONE' AS residue,
                s.part,
                s.interaction_type,
                s.frag_level,
                s.frag_id,
                f.smiles,
                f.attachment_smiles,
                MAX(s.contact_atom_idxs) AS contact_atom_idxs,
                f.n_exit_vectors,
                SUM({nr_expr}) AS nr_count,
                SUM(s.nr_cluster_count) AS nr_cluster_count,
                SUM(s.nr_druglike_clusters) AS nr_druglike_clusters,
                SUM(s.raw_count) AS raw_count,
                COUNT(DISTINCT s.residue) AS residue_span,
                AVG(s.enrichment_ratio) AS enrichment_ratio,
                AVG(s.pmi_score) AS pmi_score,
                MIN(s.median_resolution) AS median_resolution,
                AVG(s.mean_distance) AS mean_distance,
                f.mw, f.heavy_atoms, f.clogp, f.tpsa, f.hbd, f.hba,
                f.fsp3, f.qed, f.sa_score, f.pains_flag, f.is_cofactor_like
            FROM residue_fragment_stats s
            JOIN fragments f ON s.frag_id = f.frag_id
            WHERE {' AND '.join(where)}
            GROUP BY s.part, s.interaction_type, s.frag_level, s.frag_id
            HAVING SUM({nr_expr}) >= ?
            ORDER BY nr_count DESC
            LIMIT ?
        """
        params.extend([int(min_nr_clusters), int(max(top_k * 5, 250))])

        with self._connect() as con:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]
            for row in rows:
                row["contact_atom_idxs"] = json.loads(row["contact_atom_idxs"] or "[]")
                row["pains_flag"] = bool(row["pains_flag"])
                row["is_cofactor_like"] = bool(row["is_cofactor_like"])
                row["enrichment_ratio"] = round(float(row["enrichment_ratio"]), 2)
                row["pmi_score"] = round(float(row["pmi_score"]), 2)
                row["balanced_score"] = round(
                    math.log1p(int(row["nr_count"])) * max(0.15, float(row["pmi_score"]) + 1.0), 3
                )

            if sort_by == "pmi":
                rows.sort(key=lambda r: (r["pmi_score"], r["nr_count"]), reverse=True)
            elif sort_by == "enrichment":
                rows.sort(key=lambda r: (r["enrichment_ratio"], r["nr_count"]), reverse=True)
            elif sort_by in ("frequency", "nr_count"):
                rows.sort(key=lambda r: (r["nr_count"], r["pmi_score"]), reverse=True)
            else:
                rows.sort(key=lambda r: (r["balanced_score"], r["nr_count"]), reverse=True)
            rows = rows[: int(top_k)]

            if include_exemplars > 0:
                for row in rows:
                    ex_rows = con.execute(
                        """
                        SELECT pdb_id, chain_id, res_seq, residue, ligand_ccd, resolution, distance, angle
                        FROM interaction_exemplars
                        WHERE part = ? AND interaction_type = ? AND frag_level = ? AND frag_id = ?
                          AND (? = 0 OR is_cofactor = 0)
                        ORDER BY COALESCE(resolution, 99.0) ASC, distance ASC
                        LIMIT ?
                        """,
                        (
                            row["part"], row["interaction_type"], frag_level, row["frag_id"],
                            int(exclude_cofactors), int(include_exemplars),
                        ),
                    ).fetchall()
                    row["exemplars"] = [dict(e) for e in ex_rows]
        return rows

    def lookup_residue_fragments(
        self,
        residue: str,
        part: str = "sidechain",
        interaction_types: Optional[list[str]] = None,
        frag_level: str = "building_block",
        sort_by: str = "balanced",
        exclude_cofactors: bool = True,
        exclude_pains: bool = True,
        mw_max: Optional[float] = None,
        clogp_min: Optional[float] = None,
        clogp_max: Optional[float] = None,
        tpsa_max: Optional[float] = None,
        min_nr_clusters: int = 1,
        has_exit_vector: bool = False,
        top_k: int = 20,
        include_exemplars: int = 2,
    ) -> list[dict[str, Any]]:
        """Lookup ranked PDB-validated fragments interacting with a specific amino acid (or pooled BACKBONE)."""
        res3 = normalize_residue_name(residue)
        if res3 == "BACKBONE":
            return self.lookup_backbone_fragments(
                part=part,
                interaction_types=interaction_types,
                frag_level=frag_level,
                sort_by=sort_by,
                exclude_cofactors=exclude_cofactors,
                exclude_pains=exclude_pains,
                mw_max=mw_max,
                clogp_min=clogp_min,
                clogp_max=clogp_max,
                tpsa_max=tpsa_max,
                min_nr_clusters=min_nr_clusters,
                has_exit_vector=has_exit_vector,
                top_k=top_k,
                include_exemplars=include_exemplars,
            )

        sort_col_map = {
            "balanced": "s.balanced_score DESC, nr_count DESC",
            "pmi": "s.pmi_score DESC, nr_count DESC",
            "enrichment": "s.enrichment_ratio DESC, nr_count DESC",
            "frequency": "nr_count DESC, s.pmi_score DESC",
            "nr_count": "nr_count DESC, s.balanced_score DESC",
        }
        order_clause = sort_col_map.get(sort_by, sort_col_map["balanced"])
        nr_expr = "s.nr_druglike_clusters" if exclude_cofactors else "s.nr_cluster_count"

        if part == "all":
            parts_list = ["sidechain", "backbone_N", "backbone_O"]
        elif part == "backbone":
            parts_list = ["backbone_N", "backbone_O"]
        else:
            parts_list = [part]

        where = [
            "s.residue = ?",
            f"s.part IN ({','.join('?' for _ in parts_list)})",
            "s.frag_level = ?",
            f"{nr_expr} >= ?",
        ]
        params: list[Any] = [res3, *parts_list, frag_level, int(min_nr_clusters)]

        if interaction_types:
            placeholders = ",".join("?" for _ in interaction_types)
            where.append(f"s.interaction_type IN ({placeholders})")
            params.extend(interaction_types)
        if exclude_cofactors:
            where.append("f.is_cofactor_like = 0")
        if exclude_pains:
            where.append("f.pains_flag = 0")
        if mw_max is not None:
            where.append("f.mw <= ?")
            params.append(float(mw_max))
        if clogp_min is not None:
            where.append("f.clogp >= ?")
            params.append(float(clogp_min))
        if clogp_max is not None:
            where.append("f.clogp <= ?")
            params.append(float(clogp_max))
        if tpsa_max is not None:
            where.append("f.tpsa <= ?")
            params.append(float(tpsa_max))
        if has_exit_vector:
            where.append("f.n_exit_vectors >= 1")

        sql = f"""
            SELECT
                s.residue,
                s.part,
                s.interaction_type,
                s.frag_level,
                s.frag_id,
                f.smiles,
                s.best_attachment_smiles AS attachment_smiles,
                s.contact_atom_idxs,
                f.n_exit_vectors,
                {nr_expr} AS nr_count,
                s.nr_cluster_count,
                s.nr_druglike_clusters,
                s.raw_count,
                s.unique_lig_count,
                s.freq_in_bucket,
                s.enrichment_ratio,
                s.pmi_score,
                s.balanced_score,
                s.fisher_pvalue,
                s.median_resolution,
                s.mean_distance,
                s.mean_angle,
                f.mw,
                f.heavy_atoms,
                f.clogp,
                f.tpsa,
                f.hbd,
                f.hba,
                f.fsp3,
                f.qed,
                f.sa_score,
                f.pains_flag,
                f.is_cofactor_like
            FROM residue_fragment_stats s
            JOIN fragments f ON s.frag_id = f.frag_id
            WHERE {' AND '.join(where)}
            ORDER BY {order_clause}
            LIMIT ?
        """
        params.append(int(top_k))

        with self._connect() as con:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]
            for row in rows:
                row["contact_atom_idxs"] = json.loads(row["contact_atom_idxs"] or "[]")
                row["pains_flag"] = bool(row["pains_flag"])
                row["is_cofactor_like"] = bool(row["is_cofactor_like"])
                if include_exemplars > 0:
                    ex_rows = con.execute(
                        """
                        SELECT pdb_id, chain_id, res_seq, residue, ligand_ccd, resolution, distance, angle
                        FROM interaction_exemplars
                        WHERE residue = ? AND part = ? AND interaction_type = ?
                          AND frag_level = ? AND frag_id = ?
                          AND (? = 0 OR is_cofactor = 0)
                        ORDER BY COALESCE(resolution, 99.0) ASC, distance ASC
                        LIMIT ?
                        """,
                        (
                            res3, row["part"], row["interaction_type"], frag_level, row["frag_id"],
                            int(exclude_cofactors), int(include_exemplars),
                        ),
                    ).fetchall()
                    row["exemplars"] = [dict(e) for e in ex_rows]
        return rows

    def find_interaction_bioisosteres(
        self,
        query_smiles: str,
        residue: str,
        part: str = "sidechain",
        interaction_type: Optional[str] = None,
        frag_level: str = "building_block",
        max_tanimoto: float = 0.50,
        mw_max: Optional[float] = None,
        clogp_min: Optional[float] = None,
        clogp_max: Optional[float] = None,
        tpsa_max: Optional[float] = None,
        exclude_cofactors: bool = True,
        min_nr_clusters: int = 1,
        top_k: int = 15,
    ) -> dict[str, Any]:
        """Find chemically distinct PDB-validated replacements preserving the same residue interaction."""
        canon = _canonicalize_smiles(query_smiles)
        if canon is None:
            raise ValueError(f"Invalid query SMILES: {query_smiles}")
        q_fp = _morgan_fp(canon)
        if q_fp is None:
            raise ValueError(f"Could not fingerprint SMILES: {query_smiles}")

        candidates = self.lookup_residue_fragments(
            residue=residue,
            part=part,
            interaction_types=[interaction_type] if interaction_type else None,
            frag_level=frag_level,
            sort_by="balanced",
            exclude_cofactors=exclude_cofactors,
            exclude_pains=True,
            mw_max=mw_max,
            clogp_min=clogp_min,
            clogp_max=clogp_max,
            tpsa_max=tpsa_max,
            min_nr_clusters=min_nr_clusters,
            top_k=max(top_k * 8, 120),
            include_exemplars=2,
        )

        selected: list[dict[str, Any]] = []
        seen_smiles: set[str] = {canon}
        for item in candidates:
            sm = item["smiles"]
            if sm in seen_smiles:
                continue
            fp = _morgan_fp(sm)
            if fp is None:
                continue
            sim = float(DataStructs.TanimotoSimilarity(q_fp, fp))
            if sim <= max_tanimoto:
                item["tanimoto_to_query"] = round(sim, 3)
                selected.append(item)
                seen_smiles.add(sm)
                if len(selected) >= top_k:
                    break

        return {
            "query_smiles": canon,
            "target_residue": normalize_residue_name(residue),
            "part": part,
            "interaction_type": interaction_type or "ANY",
            "max_tanimoto": max_tanimoto,
            "replacements": selected,
        }

    def suggest_fragments_for_pocket(
        self,
        hotspots: list[dict[str, Any]],
        top_k_per_hotspot: int = 8,
        exclude_cofactors: bool = True,
        mw_max: Optional[float] = 250.0,
        min_nr_clusters: int = 1,
    ) -> dict[str, Any]:
        """Recommend ranked anchor fragments for a list of binding-pocket hotspot residues.

        Each hotspot dict supports:
            - residue (required): 1- or 3-letter amino acid code, e.g. 'ASP' or 'D'
            - part (optional): 'sidechain' | 'backbone_N' | 'backbone_O' (default 'sidechain')
            - interaction_types (optional): list of desired interaction types
            - label (optional): residue number/name label like 'ASP113'
        """
        per_hotspot: list[dict[str, Any]] = []
        frag_coverage: dict[str, set[str]] = {}
        frag_meta: dict[str, dict[str, Any]] = {}

        for hs in hotspots:
            res3 = normalize_residue_name(hs["residue"])
            part = hs.get("part", "sidechain")
            itypes = hs.get("interaction_types")
            if isinstance(itypes, str):
                itypes = [itypes]
            label = hs.get("label") or f"{res3}({part})"

            hits = self.lookup_residue_fragments(
                residue=res3,
                part=part,
                interaction_types=itypes,
                frag_level="building_block",
                sort_by="balanced",
                exclude_cofactors=exclude_cofactors,
                exclude_pains=True,
                mw_max=mw_max,
                min_nr_clusters=min_nr_clusters,
                top_k=top_k_per_hotspot,
                include_exemplars=1,
            )
            per_hotspot.append({
                "hotspot": label,
                "residue": res3,
                "part": part,
                "interaction_types": itypes or "ANY",
                "candidates": hits,
            })
            for h in hits:
                fid = h["frag_id"]
                frag_coverage.setdefault(fid, set()).add(label)
                frag_meta[fid] = {
                    "frag_id": fid,
                    "smiles": h["smiles"],
                    "attachment_smiles": h["attachment_smiles"],
                    "mw": h["mw"],
                    "clogp": h["clogp"],
                }

        multi_hotspot = [
            {**frag_meta[fid], "matched_hotspots": sorted(labels)}
            for fid, labels in frag_coverage.items()
            if len(labels) >= 2
        ]
        multi_hotspot.sort(key=lambda x: len(x["matched_hotspots"]), reverse=True)

        return {
            "hotspot_recommendations": per_hotspot,
            "multi_hotspot_versatile_fragments": multi_hotspot[:10],
        }

    def get_3d_exemplars(
        self,
        residue: str,
        frag_id: str,
        part: str = "sidechain",
        interaction_type: Optional[str] = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve best-resolution PDB exemplars and canonical local-frame 3D MolBlocks."""
        res3 = normalize_residue_name(residue)
        where = ["frag_id = ?"]
        params: list[Any] = [frag_id]
        if res3 != "BACKBONE":
            where.append("residue = ?")
            params.append(res3)
        if part == "backbone":
            where.append("part IN ('backbone_N', 'backbone_O')")
        elif part != "all":
            where.append("part = ?")
            params.append(part)
        if interaction_type:
            where.append("interaction_type = ?")
            params.append(interaction_type)
        sql = f"""
            SELECT
                pdb_id, chain_id, res_seq, residue, part, interaction_type,
                frag_level, frag_id, ligand_ccd, ligand_smiles, is_cofactor,
                resolution, distance, angle, canonical_3d_mol
            FROM interaction_exemplars
            WHERE {' AND '.join(where)}
            ORDER BY is_cofactor ASC, COALESCE(resolution, 99.0) ASC, distance ASC
            LIMIT ?
        """
        params.append(int(top_k))
        with self._connect() as con:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]
        for r in rows:
            r["is_cofactor"] = bool(r["is_cofactor"])
        return rows

    def explain_fragment_preference(
        self,
        smiles: str,
        frag_level: Optional[str] = None,
        exclude_cofactors: bool = True,
        top_k: int = 15,
    ) -> dict[str, Any]:
        """Reverse lookup: given a fragment SMILES, reveal which amino acids prefer it in PDB."""
        canon = _canonicalize_smiles(smiles)
        if canon is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        nr_expr = "s.nr_druglike_clusters" if exclude_cofactors else "s.nr_cluster_count"
        where = ["f.smiles = ?", f"{nr_expr} >= 1"]
        params: list[Any] = [canon]
        if frag_level:
            where.append("s.frag_level = ?")
            params.append(frag_level)

        sql = f"""
            SELECT
                s.residue,
                s.part,
                s.interaction_type,
                s.frag_level,
                s.frag_id,
                f.smiles,
                s.best_attachment_smiles AS attachment_smiles,
                {nr_expr} AS nr_count,
                s.enrichment_ratio,
                s.pmi_score,
                s.balanced_score,
                s.mean_distance
            FROM residue_fragment_stats s
            JOIN fragments f ON s.frag_id = f.frag_id
            WHERE {' AND '.join(where)}
            ORDER BY s.balanced_score DESC, nr_count DESC
            LIMIT ?
        """
        params.append(int(top_k))

        with self._connect() as con:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]

        return {
            "query_smiles": canon,
            "exact_match_count": len(rows),
            "preferred_residues": rows,
        }

    def lookup_residue_pair_fragments(
        self,
        res1: str,
        res2: str,
        part1: Optional[str] = None,
        part2: Optional[str] = None,
        itype1: Optional[str] = None,
        itype2: Optional[str] = None,
        exclude_cofactors: bool = True,
        exclude_pains: bool = True,
        mw_max: Optional[float] = None,
        min_nr_clusters: int = 1,
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        """Lookup PDB-validated building-block fragments bridging two residues simultaneously."""
        r1 = normalize_residue_name(res1)
        r2 = normalize_residue_name(res2)
        nr_expr = "p.nr_druglike_clusters" if exclude_cofactors else "p.nr_cluster_count"

        # Match either orientation (res1, res2) or (res2, res1)
        cond_a = ["p.res1 = ?", "p.res2 = ?"]
        params_a: list[Any] = [r1, r2]
        if part1:
            cond_a.append("p.part1 = ?")
            params_a.append(part1)
        if part2:
            cond_a.append("p.part2 = ?")
            params_a.append(part2)
        if itype1:
            cond_a.append("p.itype1 = ?")
            params_a.append(itype1)
        if itype2:
            cond_a.append("p.itype2 = ?")
            params_a.append(itype2)

        cond_b = ["p.res1 = ?", "p.res2 = ?"]
        params_b: list[Any] = [r2, r1]
        if part1:
            cond_b.append("p.part2 = ?")
            params_b.append(part1)
        if part2:
            cond_b.append("p.part1 = ?")
            params_b.append(part2)
        if itype1:
            cond_b.append("p.itype2 = ?")
            params_b.append(itype1)
        if itype2:
            cond_b.append("p.itype1 = ?")
            params_b.append(itype2)

        extra_where = [f"{nr_expr} >= ?"]
        extra_params: list[Any] = [int(min_nr_clusters)]
        if exclude_cofactors:
            extra_where.append("f.is_cofactor_like = 0")
        if exclude_pains:
            extra_where.append("f.pains_flag = 0")
        if mw_max is not None:
            extra_where.append("f.mw <= ?")
            extra_params.append(float(mw_max))

        sql = f"""
            SELECT
                p.res1, p.part1, p.itype1,
                p.res2, p.part2, p.itype2,
                p.frag_id,
                f.smiles,
                p.best_attachment_smiles AS attachment_smiles,
                f.n_exit_vectors,
                {nr_expr} AS nr_count,
                p.nr_cluster_count,
                p.raw_count,
                p.median_resolution,
                p.exemplar_pdb,
                p.exemplar_ccd,
                f.mw, f.heavy_atoms, f.clogp, f.tpsa, f.fsp3, f.qed, f.sa_score
            FROM residue_pair_fragment_stats p
            JOIN fragments f ON p.frag_id = f.frag_id
            WHERE (({' AND '.join(cond_a)}) OR ({' AND '.join(cond_b)}))
              AND {' AND '.join(extra_where)}
            ORDER BY nr_count DESC, p.raw_count DESC, COALESCE(p.median_resolution, 99.0) ASC
            LIMIT ?
        """
        params = params_a + params_b + extra_params + [int(top_k)]
        with self._connect() as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
