"""Pocket 3D Seeder: project PDB-validated ResFrag fragments directly into any target pocket.

Given a target protein structure (local PDB/mmCIF file or 4-letter RCSB PDB ID) and a pocket
definition (reference ligand CCD, 3D center+radius, or explicit residue list):
  1. Identifies key pocket hotspot residues (prioritizing polar, charged, aromatic, and sulfur-bearing).
  2. Retrieves top non-redundant, PMI-enriched fragments with canonical local-frame 3D templates
     from ResFrag Atlas (`resfrag_full.sqlite`).
  3. Inverts each residue's canonical local coordinate frame (`x_world = x_local @ R + origin`)
     — testing C2-symmetric flips for ASP/GLU/ARG/PHE/TYR — to place fragments directly in the pocket.
  4. Filters out steric clashes against the protein wall, scores open `[*]` exit vectors for
     fragment growing, and exports a clean, property-annotated 3D `.sdf` fragment cloud.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import gemmi
import httpx
import numpy as np
from rdkit import Chem

from resfrag.data.amino_acids import AMINO_ACID_CHEM
from resfrag.data.artifacts import is_artifact_ccd
from resfrag.etl.interactions import build_residue_local_frame
from resfrag.etl.structure_prep import ProteinResidue3D, _residue_heavy_atoms
from resfrag.fetch.rcsb_client import RCSB_MMCIF_URL
from resfrag.query.engine import ResFragQueryEngine
from resfrag.web.complex3d import _residues_to_pdb_block

logger = logging.getLogger(__name__)

# Sidechains with C2 symmetry around their functional plane (swapping a1 <-> a2 is chemically equivalent)
_C2_SYMMETRIC_AAS: frozenset[str] = frozenset({"ASP", "GLU", "ARG", "PHE", "TYR"})

# Priority weights for ranking pocket residues as pharmacophore hotspots
_HOTSPOT_PRIORITY: dict[str, float] = {
    "ASP": 3.0, "GLU": 3.0, "ARG": 3.0, "LYS": 2.8, "HIS": 2.9,
    "TRP": 2.8, "TYR": 2.7, "PHE": 2.4, "MET": 2.3, "CYS": 2.2,
    "ASN": 2.2, "GLN": 2.2, "SER": 2.0, "THR": 2.0,
    "LEU": 1.2, "ILE": 1.2, "VAL": 1.1, "PRO": 1.0, "ALA": 0.8, "GLY": 0.5,
}

# MedChem Clean exclusion SMARTS (filters endogenous phosphates, polyols/sugars, permanent quats)
_PHOSPHATE_SMARTS = Chem.MolFromSmarts("[P](=[O])([O-,OH])")
_POLYOL_SMARTS = Chem.MolFromSmarts("[CX4]([OH])[CX4]([OH])[CX4]([OH])")
_QUAT_N_SMARTS = Chem.MolFromSmarts("[N+;H0;X4]")


def is_medchem_clean(smiles: str, min_heavy_atoms: int = 4) -> bool:
    """Filter out endogenous phosphates, multi-OH sugars, permanent quats, and tiny stubs."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < min_heavy_atoms:
        return False
    if mol.HasSubstructMatch(_PHOSPHATE_SMARTS):
        return False
    if mol.HasSubstructMatch(_POLYOL_SMARTS):
        return False
    if mol.HasSubstructMatch(_QUAT_N_SMARTS):
        return False
    return True


def _build_local_frame_from_atoms(
    atoms: dict[str, np.ndarray],
    a0: str,
    a1: str,
    a2: str,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if a0 not in atoms or a1 not in atoms or a2 not in atoms:
        return None, None
    p0, p1, p2 = atoms[a0], atoms[a1], atoms[a2]
    v1 = p1 - p0
    n1 = np.linalg.norm(v1)
    if n1 < 1e-6:
        return None, None
    ex = v1 / n1
    ez = np.cross(ex, p2 - p0)
    nz = np.linalg.norm(ez)
    if nz < 1e-6:
        return None, None
    ez = ez / nz
    ey = np.cross(ez, ex)
    return p0, np.stack([ex, ey, ez], axis=0)


def _candidate_frames_for_residue(res: ProteinResidue3D) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 1 (or 2 for C2-symmetric sidechains) orthonormal local frames for a residue."""
    chem = AMINO_ACID_CHEM[res.res_name]
    a0, a1, a2 = chem.frame_atoms
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    o1, r1 = _build_local_frame_from_atoms(res.atoms, a0, a1, a2)
    if o1 is not None and r1 is not None:
        frames.append((o1, r1))
    if res.res_name in _C2_SYMMETRIC_AAS:
        o2, r2 = _build_local_frame_from_atoms(res.atoms, a0, a2, a1)
        if o2 is not None and r2 is not None:
            frames.append((o2, r2))
    return frames


@dataclass
class PlacedFragment:
    frag_id: str
    smiles: str
    attachment_smiles: str
    anchor_chain: str
    anchor_res_name: str
    anchor_res_seq: int
    interaction_type: str
    nr_clusters: int
    pmi_score: float
    balanced_score: float
    mw: float
    clogp: float
    tpsa: float
    sa_score: float
    exemplar_pdb: str
    exemplar_ccd: str
    min_protein_dist: float
    anchor_dist: float
    pocket_center_dist: float
    open_exit_vectors: int
    total_exit_vectors: int
    placed_mol_block: str  # 3D SDF MolBlock in target protein world coordinates!
    centroid: tuple[float, float, float]


def _load_structure(
    structure_path: Optional[Path] = None,
    pdb_id: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> tuple[gemmi.Structure, str]:
    if structure_path is not None:
        st = gemmi.read_structure(str(structure_path))
        name = (st.name or structure_path.stem.split(".")[0]).upper()
        return st, name

    if not pdb_id:
        raise ValueError("Provide either `structure_path` or `pdb_id`.")

    pdb_u = pdb_id.strip().upper()
    cdir = cache_dir or Path("data/full/mmcif")
    cdir.mkdir(parents=True, exist_ok=True)
    cif_path = cdir / f"{pdb_u}.cif.gz"
    if not cif_path.exists():
        url = RCSB_MMCIF_URL.format(pdb_id=pdb_u)
        with httpx.Client(timeout=35.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            tmp = cif_path.with_suffix(".gz.tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(cif_path)
    st = gemmi.read_structure(str(cif_path))
    return st, pdb_u


def list_ligands_in_structure(st: gemmi.Structure) -> list[dict[str, Any]]:
    """List non-artifact small-molecule ligands present in Model 0 of a structure."""
    if len(st) == 0:
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for ch in st[0]:
        for res in ch:
            if res.het_flag != "H":
                continue
            code = res.name.strip().upper()
            if is_artifact_ccd(code):
                continue
            obs = _residue_heavy_atoms(res)
            if len(obs) < 6 or len(obs) > 85:
                continue
            key = (ch.name, code, int(res.seqid.num))
            if key in seen:
                continue
            seen.add(key)
            pts = np.stack([v[0] for v in obs.values()], axis=0)
            c = pts.mean(axis=0)
            out.append({
                "chain_id": ch.name,
                "ccd": code,
                "res_seq": int(res.seqid.num),
                "heavy_atoms": len(obs),
                "center": [round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2)],
            })
    return out


def analyze_and_seed_pocket(
    db_path: str | Path,
    structure_path: Optional[str | Path] = None,
    pdb_id: Optional[str] = None,
    ligand_ccd: Optional[str] = None,
    center: Optional[tuple[float, float, float]] = None,
    pocket_radius: float = 6.5,
    hotspot_residues: Optional[list[str]] = None,  # e.g. ["A:189", "A:215"]
    max_hotspots: int = 8,
    fragments_per_hotspot: int = 12,
    max_total_placed: int = 35,
    clash_cutoff: float = 2.35,
    anchor_clash_cutoff: float = 2.10,
    min_nr_clusters: int = 3,
    mw_max: float = 240.0,
    medchem_clean: bool = True,
    mmcif_cache_dir: Optional[Path] = None,
    output_sdf_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Analyze a target protein pocket and project clash-free 3D PDB-validated fragments into it."""
    st, target_name = _load_structure(
        structure_path=Path(structure_path) if structure_path else None,
        pdb_id=pdb_id,
        cache_dir=mmcif_cache_dir,
    )
    if len(st) == 0:
        raise ValueError("Structure contains no models.")
    model = st[0]

    # Collect all standard protein residues & heavy-atom coordinates
    all_prot_res: list[tuple[ProteinResidue3D, gemmi.Residue, np.ndarray]] = []
    for ch in model:
        for res in ch:
            rname = res.name.strip().upper()
            if rname not in AMINO_ACID_CHEM:
                continue
            obs = _residue_heavy_atoms(res)
            if "CA" not in obs or len(obs) < 4:
                continue
            coords = {k: v[0] for k, v in obs.items()}
            pts = np.stack(list(coords.values()), axis=0)
            pr = ProteinResidue3D(
                chain_id=ch.name,
                entity_id=str(getattr(res, "entity_id", "")),
                res_name=rname,
                res_seq=int(res.seqid.num),
                icode=str(res.seqid.icode).strip(),
                atoms=coords,
            )
            all_prot_res.append((pr, res, pts))

    if not all_prot_res:
        raise ValueError("No standard amino acid residues found in target structure.")

    # 1. Resolve pocket center & reference ligand (if any)
    ref_lig_pts: Optional[np.ndarray] = None
    ref_lig_pdb: Optional[str] = None
    detected_ligands = list_ligands_in_structure(st)
    used_ligand_label: Optional[str] = None

    if center is not None:
        pocket_center = np.array(center, dtype=np.float64)
    elif hotspot_residues:
        # Compute centroid of specified hotspot residues
        wanted = set()
        for tok in hotspot_residues:
            parts = tok.strip().split(":")
            if len(parts) == 2:
                wanted.add((parts[0].strip(), int(parts[1].strip())))
        sel_pts = [
            pts for pr, _, pts in all_prot_res if (pr.chain_id, pr.res_seq) in wanted
        ]
        if not sel_pts:
            raise ValueError(f"None of the specified hotspot residues {hotspot_residues} were found.")
        pocket_center = np.concatenate(sel_pts, axis=0).mean(axis=0)
    else:
        # Auto-pick requested ligand_ccd or the largest drug-like ligand in the structure
        chosen_lig_code = ligand_ccd.strip().upper() if ligand_ccd else None
        if not chosen_lig_code and detected_ligands:
            chosen_lig_code = max(detected_ligands, key=lambda x: x["heavy_atoms"])["ccd"]
        if not chosen_lig_code:
            raise ValueError(
                "No small-molecule ligand found in structure to define pocket. "
                "Please provide `center=(x,y,z)` or `hotspot_residues=['A:189', ...]`."
            )
        for ch in model:
            for res in ch:
                if res.het_flag == "H" and res.name.strip().upper() == chosen_lig_code:
                    obs = _residue_heavy_atoms(res)
                    if obs:
                        ref_lig_pts = np.stack([v[0] for v in obs.values()], axis=0)
                        pocket_center = ref_lig_pts.mean(axis=0)
                        used_ligand_label = f"{ch.name}:{chosen_lig_code}:{int(res.seqid.num)}"
                        ref_lig_pdb = _residues_to_pdb_block([(ch.name, res)])
                        break
            if ref_lig_pts is not None:
                break
        if ref_lig_pts is None:
            raise ValueError(f"Reference ligand '{chosen_lig_code}' not found in structure.")

    # 2. Identify pocket residues & surrounding protein collision cloud (within 15 A of pocket center)
    pocket_candidates: list[tuple[float, ProteinResidue3D, gemmi.Residue, np.ndarray]] = []
    collision_blocks: list[tuple[tuple[str, int], np.ndarray]] = []
    pocket_visual_items: list[tuple[str, gemmi.Residue]] = []

    wanted_hotspots: set[tuple[str, int]] = set()
    if hotspot_residues:
        for tok in hotspot_residues:
            parts = tok.strip().split(":")
            if len(parts) == 2:
                wanted_hotspots.add((parts[0].strip(), int(parts[1].strip())))

    for pr, gres, pts in all_prot_res:
        c_dist = float(np.linalg.norm(pts.mean(axis=0) - pocket_center))
        if c_dist <= 16.0:
            collision_blocks.append(((pr.chain_id, pr.res_seq), pts))
        if ref_lig_pts is not None:
            min_d = float(np.linalg.norm(pts[:, None, :] - ref_lig_pts[None, :, :], axis=-1).min())
            in_pocket = min_d <= min(5.5, pocket_radius)
        else:
            min_d = float(np.linalg.norm(pts - pocket_center, axis=1).min())
            in_pocket = min_d <= pocket_radius

        if in_pocket:
            pocket_visual_items.append((pr.chain_id, gres))
            if wanted_hotspots and (pr.chain_id, pr.res_seq) not in wanted_hotspots:
                continue
            # Score hotspot priority: chemical richness + proximity to pocket center
            score = _HOTSPOT_PRIORITY.get(pr.res_name, 1.0) - 0.12 * min_d
            pocket_candidates.append((score, pr, gres, pts))

    pocket_candidates.sort(key=lambda x: x[0], reverse=True)
    selected_hotspots = pocket_candidates[:max_hotspots]

    # 3. Query ResFrag Atlas & project 3D local-frame templates into target pocket
    eng = ResFragQueryEngine(db_path)
    placed_all: list[PlacedFragment] = []
    hotspot_summaries: list[dict[str, Any]] = []

    for _, pr, _, _ in selected_hotspots:
        frames = _candidate_frames_for_residue(pr)
        if not frames:
            continue

        # Partition collision cloud into anchor residue vs. rest of protein wall
        anchor_key = (pr.chain_id, pr.res_seq)
        other_pts_list = [pts for k, pts in collision_blocks if k != anchor_key]
        other_prot_pts = np.concatenate(other_pts_list, axis=0) if other_pts_list else np.zeros((0, 3))
        anchor_pts = np.stack(list(pr.atoms.values()), axis=0)

        # Fetch top building-block fragments for this residue's sidechain
        candidates = eng.lookup_residue_fragments(
            residue=pr.res_name,
            part="sidechain",
            frag_level="building_block",
            sort_by="balanced",
            exclude_cofactors=True,
            exclude_pains=True,
            mw_max=mw_max,
            min_nr_clusters=min_nr_clusters,
            has_exit_vector=True,
            top_k=fragments_per_hotspot * 4,
            include_exemplars=0,
        )

        placed_for_hs = 0
        seen_frag_ids_for_hs: set[str] = set()

        for cand in candidates:
            if placed_for_hs >= fragments_per_hotspot:
                break
            fid = cand["frag_id"]
            if fid in seen_frag_ids_for_hs:
                continue
            if medchem_clean and not is_medchem_clean(cand["smiles"]):
                continue

            exemplars = eng.get_3d_exemplars(
                residue=pr.res_name,
                frag_id=fid,
                part="sidechain",
                interaction_type=cand["interaction_type"],
                top_k=3,
            )

            best_placement: Optional[PlacedFragment] = None
            for ex in exemplars:
                mol_block = ex.get("canonical_3d_mol")
                if not mol_block:
                    continue
                mol = Chem.MolFromMolBlock(mol_block, sanitize=False, removeHs=False)
                if mol is None or mol.GetNumConformers() == 0:
                    continue

                conf = mol.GetConformer()
                n_atoms = mol.GetNumAtoms()
                local_coords = np.array(
                    [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_atoms)],
                    dtype=np.float64,
                )
                heavy_mask = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() > 0 for i in range(n_atoms)], dtype=bool)
                dummy_mask = ~heavy_mask
                if not heavy_mask.any():
                    continue

                for origin, rot in frames:
                    # Exact inverse transform: local -> target protein world coordinates
                    world_coords = local_coords @ rot + origin
                    heavy_world = world_coords[heavy_mask]

                    # 1. Must sit inside or near the binding pocket cavity
                    frag_cent = heavy_world.mean(axis=0)
                    dist_to_center = float(np.linalg.norm(frag_cent - pocket_center))
                    if dist_to_center > pocket_radius + 3.0:
                        continue

                    # 2. Steric clash check against anchor residue & rest of protein
                    anchor_d = float(np.linalg.norm(heavy_world[:, None, :] - anchor_pts[None, :, :], axis=-1).min())
                    if anchor_d < anchor_clash_cutoff:
                        continue

                    if len(other_prot_pts) > 0:
                        wall_d = float(np.linalg.norm(heavy_world[:, None, :] - other_prot_pts[None, :, :], axis=-1).min())
                        if wall_d < clash_cutoff:
                            continue
                    else:
                        wall_d = 9.9

                    # 3. Count open [*] exit vectors (pointing into cavity, not into protein wall)
                    total_exits = int(dummy_mask.sum())
                    open_exits = 0
                    if total_exits > 0:
                        dummy_world = world_coords[dummy_mask]
                        all_wall = np.concatenate([anchor_pts, other_prot_pts], axis=0) if len(other_prot_pts) else anchor_pts
                        d_ex = np.linalg.norm(dummy_world[:, None, :] - all_wall[None, :, :], axis=-1).min(axis=1)
                        open_exits = int((d_ex >= 2.0).sum())

                    # Write placed 3D SDF MolBlock
                    placed_mol = Chem.Mol(mol)
                    pconf = Chem.Conformer(n_atoms)
                    for i in range(n_atoms):
                        pconf.SetAtomPosition(i, (float(world_coords[i, 0]), float(world_coords[i, 1]), float(world_coords[i, 2])))
                    placed_mol.RemoveAllConformers()
                    placed_mol.AddConformer(pconf, assignId=True)
                    placed_mol.SetProp("_Name", f"{pr.res_name}{pr.res_seq}_{fid[:8]}")
                    try:
                        placed_block = Chem.MolToMolBlock(placed_mol, kekulize=False)
                    except Exception:
                        continue

                    pf = PlacedFragment(
                        frag_id=fid,
                        smiles=cand["smiles"],
                        attachment_smiles=cand["attachment_smiles"],
                        anchor_chain=pr.chain_id,
                        anchor_res_name=pr.res_name,
                        anchor_res_seq=pr.res_seq,
                        interaction_type=cand["interaction_type"],
                        nr_clusters=int(cand["nr_count"]),
                        pmi_score=float(cand["pmi_score"]),
                        balanced_score=float(cand["balanced_score"]),
                        mw=float(cand["mw"]),
                        clogp=float(cand["clogp"]),
                        tpsa=float(cand["tpsa"]),
                        sa_score=float(cand["sa_score"]),
                        exemplar_pdb=ex["pdb_id"],
                        exemplar_ccd=ex["ligand_ccd"],
                        min_protein_dist=round(wall_d, 2),
                        anchor_dist=round(anchor_d, 2),
                        pocket_center_dist=round(dist_to_center, 2),
                        open_exit_vectors=open_exits,
                        total_exit_vectors=total_exits,
                        placed_mol_block=placed_block,
                        centroid=(round(float(frag_cent[0]), 3), round(float(frag_cent[1]), 3), round(float(frag_cent[2]), 3)),
                    )
                    # Prefer deeper pocket placement with open exit vectors
                    if best_placement is None or (pf.open_exit_vectors, -pf.pocket_center_dist) > (
                        best_placement.open_exit_vectors, -best_placement.pocket_center_dist
                    ):
                        best_placement = pf

            if best_placement is not None:
                seen_frag_ids_for_hs.add(fid)
                placed_all.append(best_placement)
                placed_for_hs += 1

        hotspot_summaries.append({
            "chain_id": pr.chain_id,
            "res_name": pr.res_name,
            "res_seq": pr.res_seq,
            "label": f"{pr.res_name} {pr.res_seq} ({pr.chain_id})",
            "placed_count": placed_for_hs,
        })

    # 4. Global ranking + spatial deduplication (avoid stacking identical fragments on the exact same spot)
    placed_all.sort(
        key=lambda x: (x.balanced_score + 0.35 * x.open_exit_vectors - 0.15 * x.pocket_center_dist),
        reverse=True,
    )
    final_placed: list[PlacedFragment] = []
    for pf in placed_all:
        dup = False
        c_new = np.array(pf.centroid)
        for kept in final_placed:
            if kept.frag_id == pf.frag_id and float(np.linalg.norm(c_new - np.array(kept.centroid))) < 1.8:
                dup = True
                break
        if not dup:
            final_placed.append(pf)
            if len(final_placed) >= max_total_placed:
                break

    # 5. Build combined annotated SDF text
    sdf_chunks: list[str] = []
    for pf in final_placed:
        props = [
            f"> <FRAG_ID>\n{pf.frag_id}",
            f"> <ANCHOR_RESIDUE>\n{pf.anchor_res_name} {pf.anchor_res_seq} ({pf.anchor_chain})",
            f"> <INTERACTION_TYPE>\n{pf.interaction_type}",
            f"> <SMILES>\n{pf.smiles}",
            f"> <ATTACHMENT_SMILES>\n{pf.attachment_smiles}",
            f"> <NR_CLUSTERS>\n{pf.nr_clusters}",
            f"> <PMI_SCORE>\n{pf.pmi_score:.2f}",
            f"> <BALANCED_SCORE>\n{pf.balanced_score:.3f}",
            f"> <MW>\n{pf.mw:.1f}",
            f"> <CLOGP>\n{pf.clogp:.2f}",
            f"> <SA_SCORE>\n{pf.sa_score:.2f}",
            f"> <MIN_PROTEIN_DIST_A>\n{pf.min_protein_dist:.2f}",
            f"> <OPEN_EXIT_VECTORS>\n{pf.open_exit_vectors}/{pf.total_exit_vectors}",
            f"> <EXEMPLAR_PDB>\n{pf.exemplar_pdb}:{pf.exemplar_ccd}",
        ]
        sdf_chunks.append(pf.placed_mol_block.rstrip() + "\n" + "\n\n".join(props) + "\n\n$$$$\n")
    combined_sdf = "".join(sdf_chunks)

    if output_sdf_path is not None:
        out_p = Path(output_sdf_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(combined_sdf, encoding="utf-8")

    return {
        "target_name": target_name,
        "pocket_center": [round(float(x), 3) for x in pocket_center],
        "pocket_radius": pocket_radius,
        "reference_ligand": used_ligand_label,
        "detected_ligands": detected_ligands,
        "hotspots": hotspot_summaries,
        "placed_count": len(final_placed),
        "pocket_pdb": _residues_to_pdb_block(pocket_visual_items) if pocket_visual_items else "",
        "hotspot_pdb": _residues_to_pdb_block([(pr.chain_id, gres) for _, pr, gres, _ in selected_hotspots]) if selected_hotspots else "",
        "reference_ligand_pdb": ref_lig_pdb,
        "placed_fragments": [
            {
                "frag_id": pf.frag_id,
                "smiles": pf.smiles,
                "attachment_smiles": pf.attachment_smiles,
                "anchor_label": f"{pf.anchor_res_name} {pf.anchor_res_seq} ({pf.anchor_chain})",
                "anchor_res_name": pf.anchor_res_name,
                "anchor_res_seq": pf.anchor_res_seq,
                "anchor_chain": pf.anchor_chain,
                "interaction_type": pf.interaction_type,
                "nr_clusters": pf.nr_clusters,
                "pmi_score": round(pf.pmi_score, 2),
                "balanced_score": round(pf.balanced_score, 3),
                "mw": round(pf.mw, 1),
                "clogp": round(pf.clogp, 2),
                "tpsa": round(pf.tpsa, 1),
                "sa_score": round(pf.sa_score, 2),
                "exemplar_pdb": pf.exemplar_pdb,
                "exemplar_ccd": pf.exemplar_ccd,
                "min_protein_dist": pf.min_protein_dist,
                "anchor_dist": pf.anchor_dist,
                "pocket_center_dist": pf.pocket_center_dist,
                "open_exit_vectors": pf.open_exit_vectors,
                "total_exit_vectors": pf.total_exit_vectors,
                "mol_block": pf.placed_mol_block,
            }
            for pf in final_placed
        ],
        "sdf_text": combined_sdf,
    }


def match_exit_vector_3d(
    db_path: str | Path,
    core_exit_xyz: tuple[float, float, float],
    anchor_residue: str,  # e.g. "A:189"
    structure_path: Optional[str | Path] = None,
    pdb_id: Optional[str] = None,
    core_dir_xyz: Optional[tuple[float, float, float]] = None,
    min_link_dist: float = 0.0,
    max_link_dist: float = 3.2,
    clash_cutoff: float = 2.30,
    min_nr_clusters: int = 3,
    mw_max: float = 240.0,
    medchem_clean: bool = True,
    top_k: int = 15,
    mmcif_cache_dir: Optional[Path] = None,
    output_sdf_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Find clash-free 3D PDB-validated fragments at `anchor_residue` whose [*] exit vector aligns with `core_exit_xyz`.

    Designed for structure-based Fragment Growing: given the 3D coordinate of a lead core's growth
    atom (`core_exit_xyz`) and optional unit growth direction (`core_dir_xyz`), projects fragments
    from ResFrag Atlas into the target residue's local frame and ranks them by geometric linkability
    (distance between fragment [*] dummy atom and `core_exit_xyz`, plus vector alignment angle).
    """
    st, target_name = _load_structure(
        structure_path=Path(structure_path) if structure_path else None,
        pdb_id=pdb_id,
        cache_dir=mmcif_cache_dir,
    )
    if len(st) == 0:
        raise ValueError("Structure contains no models.")
    model = st[0]

    parts = anchor_residue.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"anchor_residue must be 'CHAIN:RESSEQ' (e.g. 'A:189'), got '{anchor_residue}'")
    target_chain, target_seq = parts[0].strip(), int(parts[1].strip())

    core_pt = np.array(core_exit_xyz, dtype=np.float64)
    core_dir: Optional[np.ndarray] = None
    if core_dir_xyz is not None:
        v = np.array(core_dir_xyz, dtype=np.float64)
        nv = np.linalg.norm(v)
        if nv > 1e-6:
            core_dir = v / nv

    anchor_pr: Optional[ProteinResidue3D] = None
    other_pts_list: list[np.ndarray] = []
    for ch in model:
        for res in ch:
            rname = res.name.strip().upper()
            if rname not in AMINO_ACID_CHEM:
                continue
            obs = _residue_heavy_atoms(res)
            if "CA" not in obs:
                continue
            coords = {k: v[0] for k, v in obs.items()}
            pts = np.stack(list(coords.values()), axis=0)
            if ch.name == target_chain and int(res.seqid.num) == target_seq:
                anchor_pr = ProteinResidue3D(
                    chain_id=ch.name,
                    entity_id=str(getattr(res, "entity_id", "")),
                    res_name=rname,
                    res_seq=int(res.seqid.num),
                    icode=str(res.seqid.icode).strip(),
                    atoms=coords,
                )
            elif float(np.linalg.norm(pts.mean(axis=0) - core_pt)) <= 16.0:
                other_pts_list.append(pts)

    if anchor_pr is None:
        raise ValueError(f"Anchor residue {anchor_residue} not found in {target_name}.")

    frames = _candidate_frames_for_residue(anchor_pr)
    if not frames:
        raise ValueError(f"Could not build 3D local frame for {anchor_residue}.")

    anchor_pts = np.stack(list(anchor_pr.atoms.values()), axis=0)
    other_prot_pts = np.concatenate(other_pts_list, axis=0) if other_pts_list else np.zeros((0, 3))

    eng = ResFragQueryEngine(db_path)
    candidates = eng.lookup_residue_fragments(
        residue=anchor_pr.res_name,
        part="sidechain",
        frag_level="building_block",
        sort_by="balanced",
        exclude_cofactors=True,
        exclude_pains=True,
        mw_max=mw_max,
        min_nr_clusters=min_nr_clusters,
        has_exit_vector=True,
        top_k=max(top_k * 6, 80),
        include_exemplars=0,
    )

    matches: list[dict[str, Any]] = []
    sdf_chunks: list[str] = []

    for cand in candidates:
        if medchem_clean and not is_medchem_clean(cand["smiles"]):
            continue
        exemplars = eng.get_3d_exemplars(
            residue=anchor_pr.res_name,
            frag_id=cand["frag_id"],
            part="sidechain",
            interaction_type=cand["interaction_type"],
            top_k=3,
        )
        best_hit: Optional[dict[str, Any]] = None
        for ex in exemplars:
            mol_block = ex.get("canonical_3d_mol")
            if not mol_block:
                continue
            mol = Chem.MolFromMolBlock(mol_block, sanitize=False, removeHs=False)
            if mol is None or mol.GetNumConformers() == 0:
                continue
            conf = mol.GetConformer()
            n_atoms = mol.GetNumAtoms()
            local_coords = np.array(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_atoms)],
                dtype=np.float64,
            )
            heavy_mask = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() > 0 for i in range(n_atoms)], dtype=bool)
            dummy_idxs = [i for i in range(n_atoms) if not heavy_mask[i]]
            if not dummy_idxs or not heavy_mask.any():
                continue

            for origin, rot in frames:
                world_coords = local_coords @ rot + origin
                heavy_world = world_coords[heavy_mask]

                anchor_d = float(np.linalg.norm(heavy_world[:, None, :] - anchor_pts[None, :, :], axis=-1).min())
                if anchor_d < 2.10:
                    continue
                if len(other_prot_pts) > 0:
                    wall_d = float(np.linalg.norm(heavy_world[:, None, :] - other_prot_pts[None, :, :], axis=-1).min())
                    if wall_d < clash_cutoff:
                        continue
                else:
                    wall_d = 9.9

                # Check each [*] dummy exit vector against core_exit_xyz & core_dir
                for d_idx in dummy_idxs:
                    d_pt = world_coords[d_idx]
                    link_dist = float(np.linalg.norm(d_pt - core_pt))
                    if not (min_link_dist <= link_dist <= max_link_dist):
                        continue

                    align_angle: Optional[float] = None
                    if core_dir is not None:
                        nbrs = list(mol.GetAtomWithIdx(d_idx).GetNeighbors())
                        if nbrs:
                            attach_pt = world_coords[nbrs[0].GetIdx()]
                            # Fragment exit vector points from fragment -> dummy; ideally opposes core_dir
                            frag_vec = d_pt - attach_pt
                            nf = np.linalg.norm(frag_vec)
                            if nf > 1e-6:
                                cos_a = float(np.clip(np.dot(frag_vec / nf, -core_dir), -1.0, 1.0))
                                align_angle = round(float(np.degrees(np.arccos(cos_a))), 1)

                    score = float(cand["balanced_score"]) - 0.8 * abs(link_dist - 1.5) - (
                        0.02 * align_angle if align_angle is not None else 0.0
                    )
                    if best_hit is None or score > best_hit["_score"]:
                        pmol = Chem.Mol(mol)
                        pconf = Chem.Conformer(n_atoms)
                        for i in range(n_atoms):
                            pconf.SetAtomPosition(i, (float(world_coords[i, 0]), float(world_coords[i, 1]), float(world_coords[i, 2])))
                        pmol.RemoveAllConformers()
                        pmol.AddConformer(pconf, assignId=True)
                        pmol.SetProp("_Name", f"vec_{cand['frag_id'][:8]}")
                        try:
                            mb = Chem.MolToMolBlock(pmol, kekulize=False)
                        except Exception:
                            continue
                        best_hit = {
                            "_score": score,
                            "frag_id": cand["frag_id"],
                            "smiles": cand["smiles"],
                            "attachment_smiles": cand["attachment_smiles"],
                            "interaction_type": cand["interaction_type"],
                            "nr_clusters": int(cand["nr_count"]),
                            "pmi_score": round(float(cand["pmi_score"]), 2),
                            "link_dist_angstrom": round(link_dist, 2),
                            "vector_align_deg": align_angle,
                            "min_protein_dist": round(wall_d, 2),
                            "mw": round(float(cand["mw"]), 1),
                            "clogp": round(float(cand["clogp"]), 2),
                            "sa_score": round(float(cand["sa_score"]), 2),
                            "exemplar": f"{ex['pdb_id']}:{ex['ligand_ccd']}",
                            "_mol_block": mb,
                        }
        if best_hit is not None:
            matches.append(best_hit)

    matches.sort(key=lambda x: x["_score"], reverse=True)
    matches = matches[:top_k]

    for m in matches:
        mb = m.pop("_mol_block")
        m.pop("_score", None)
        if output_sdf_path is not None:
            sdf_chunks.append(
                mb.rstrip()
                + f"\n> <ATTACHMENT_SMILES>\n{m['attachment_smiles']}\n\n"
                + f"> <LINK_DIST_A>\n{m['link_dist_angstrom']}\n\n"
                + f"> <VECTOR_ALIGN_DEG>\n{m['vector_align_deg']}\n\n$$$$\n"
            )
    if output_sdf_path is not None and sdf_chunks:
        out_p = Path(output_sdf_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("".join(sdf_chunks), encoding="utf-8")

    return {
        "target_name": target_name,
        "anchor_residue": f"{anchor_pr.res_name} {anchor_pr.res_seq} ({anchor_pr.chain_id})",
        "core_exit_xyz": list(core_exit_xyz),
        "match_count": len(matches),
        "output_sdf_path": str(output_sdf_path) if output_sdf_path else None,
        "matches": matches,
    }
