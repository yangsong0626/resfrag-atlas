"""Protein-ligand interaction detection & residue local-frame 3D canonicalization.

Detects directional, chemically typed interactions aligned with PLIP/ProLIF cutoffs:
  - SaltBridge_Pos / SaltBridge_Neg
  - HBD (ligand donor -> residue acceptor) / HBA (ligand acceptor <- residue donor)
  - PiStacking_Parallel / PiStacking_TShaped
  - CationPi_LigCation / CationPi_ResCation
  - HalogenBond (sigma-hole angle >= 120 deg)
  - SulfurPi (Met/Cys S <-> ligand aromatic ring)
  - Hydrophobic

Separates `sidechain`, `backbone_N`, and `backbone_O` strictly for all 20 standard amino acids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from rdkit import Chem

from resfrag.config import ETLConfig
from resfrag.data.amino_acids import AMINO_ACID_CHEM
from resfrag.etl.structure_prep import PreparedComplex, ProteinResidue3D


@dataclass
class DetectedInteraction:
    residue: str
    chain_id: str
    entity_id: str
    res_seq: int
    part: str  # 'sidechain' | 'backbone_N' | 'backbone_O'
    interaction_type: str
    ligand_atom_idxs: tuple[int, ...]
    distance: float
    angle: Optional[float]  # degrees when applicable (pi-stacking, halogen, cation-pi)
    frame_origin: Optional[np.ndarray] = None
    frame_rot: Optional[np.ndarray] = None  # 3x3 rotation matrix mapping world -> residue local frame


@dataclass
class LigandFeatures:
    coords: np.ndarray  # (N_atoms, 3)
    hbd_idxs: set[int]
    hba_idxs: set[int]
    pos_idxs: set[int]
    neg_idxs: set[int]
    hydrophobe_idxs: set[int]
    halogen_bonds: list[tuple[int, int]]  # (carbon_idx, halogen_idx)
    aromatic_rings: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]]  # (atoms, centroid, normal)


# SMARTS for ligand pharmacophore perception (post pH 7.4 normalization)
_HBA_SMARTS = Chem.MolFromSmarts(
    "[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=!@[O,N,P,S])]),"
    "$([nH0,o,s;+0]),$([F;-0;!$(F-C(F)(F))])]"
)
_HBD_SMARTS = Chem.MolFromSmarts("[!#6;!H0]")
_HYDROPHOBE_SMARTS = Chem.MolFromSmarts(
    "[#6;+0;!$([#6]~[#7,#8,#9]);!$([#6]=O)]"
)


def _ring_plane(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute centroid and unit normal vector of a planar ring via SVD."""
    centroid = coords.mean(axis=0)
    centered = coords - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    norm = np.linalg.norm(normal)
    if norm > 1e-8:
        normal = normal / norm
    return centroid, normal


def extract_ligand_features(mol: Chem.Mol) -> LigandFeatures:
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
        dtype=np.float64,
    )

    hbd_idxs = {m[0] for m in mol.GetSubstructMatches(_HBD_SMARTS)}
    hba_idxs = {m[0] for m in mol.GetSubstructMatches(_HBA_SMARTS)}
    hydrophobe_idxs = {m[0] for m in mol.GetSubstructMatches(_HYDROPHOBE_SMARTS)}

    pos_idxs: set[int] = set()
    neg_idxs: set[int] = set()
    halogen_bonds: list[tuple[int, int]] = []

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        fc = atom.GetFormalCharge()
        anum = atom.GetAtomicNum()
        if fc > 0:
            pos_idxs.add(idx)
            hba_idxs.discard(idx)
        elif fc < 0:
            neg_idxs.add(idx)
            # Also include resonance-equivalent carboxylate/sulfonate/phosphonate oxygens
            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() in (6, 15, 16):
                    for nbr2 in nbr.GetNeighbors():
                        if nbr2.GetAtomicNum() == 8 and nbr2.GetIdx() != idx:
                            neg_idxs.add(nbr2.GetIdx())
        if anum in (17, 35, 53):  # Cl, Br, I
            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() == 6:
                    halogen_bonds.append((nbr.GetIdx(), idx))
                    hydrophobe_idxs.add(idx)
                    break

    # Aromatic rings
    aromatic_rings: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]] = []
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) in (5, 6) and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            r_coords = coords[list(ring)]
            c, nvec = _ring_plane(r_coords)
            aromatic_rings.append((tuple(ring), c, nvec))

    return LigandFeatures(
        coords=coords,
        hbd_idxs=hbd_idxs,
        hba_idxs=hba_idxs,
        pos_idxs=pos_idxs,
        neg_idxs=neg_idxs,
        hydrophobe_idxs=hydrophobe_idxs,
        halogen_bonds=halogen_bonds,
        aromatic_rings=aromatic_rings,
    )


def build_residue_local_frame(
    res: ProteinResidue3D,
    part: str = "sidechain",
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build a right-handed orthonormal local coordinate frame (origin, 3x3 rot) for sidechain or backbone."""
    if part == "backbone_N":
        a0, a1, a2 = "N", "CA", "C"
    elif part == "backbone_O":
        a0, a1, a2 = "O", "C", "CA"
    else:
        chem = AMINO_ACID_CHEM[res.res_name]
        a0, a1, a2 = chem.frame_atoms
    if a0 not in res.atoms or a1 not in res.atoms or a2 not in res.atoms:
        return None, None
    p0, p1, p2 = res.atoms[a0], res.atoms[a1], res.atoms[a2]
    v1 = p1 - p0
    n1 = np.linalg.norm(v1)
    if n1 < 1e-6:
        return None, None
    ex = v1 / n1
    v2 = p2 - p0
    ez = np.cross(ex, v2)
    nz = np.linalg.norm(ez)
    if nz < 1e-6:
        return None, None
    ez = ez / nz
    ey = np.cross(ez, ex)
    rot = np.stack([ex, ey, ez], axis=0)  # rows are basis vectors; local = (world - p0) @ rot.T
    return p0, rot


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def detect_interactions(
    cpx: PreparedComplex,
    etl_cfg: ETLConfig,
) -> list[DetectedInteraction]:
    """Detect all non-covalent interactions between the ligand and nearby standard amino acids."""
    lig_feat = extract_ligand_features(cpx.ligand_mol)
    coords = lig_feat.coords
    results: list[DetectedInteraction] = []

    for res in cpx.nearby_residues:
        chem = AMINO_ACID_CHEM[res.res_name]
        sc_origin, sc_rot = build_residue_local_frame(res, "sidechain")
        bbn_origin, bbn_rot = build_residue_local_frame(res, "backbone_N")
        bbo_origin, bbo_rot = build_residue_local_frame(res, "backbone_O")

        def _add(part: str, itype: str, atom_idxs: tuple[int, ...], dist: float, angle: Optional[float] = None) -> None:
            if part == "backbone_N":
                fo, fr = bbn_origin, bbn_rot
            elif part == "backbone_O":
                fo, fr = bbo_origin, bbo_rot
            else:
                fo, fr = sc_origin, sc_rot
            results.append(
                DetectedInteraction(
                    residue=res.res_name,
                    chain_id=res.chain_id,
                    entity_id=res.entity_id,
                    res_seq=res.res_seq,
                    part=part,
                    interaction_type=itype,
                    ligand_atom_idxs=tuple(sorted(set(atom_idxs))),
                    distance=round(float(dist), 3),
                    angle=round(float(angle), 2) if angle is not None else None,
                    frame_origin=fo,
                    frame_rot=fr,
                )
            )

        # --- 1. Backbone interactions (strictly separated from sidechain) ---
        if chem.backbone_n_is_hbd and "N" in res.atoms and lig_feat.hba_idxs:
            n_pos = res.atoms["N"]
            best = None
            for idx in lig_feat.hba_idxs:
                d = float(np.linalg.norm(coords[idx] - n_pos))
                if d <= etl_cfg.hbond_dist_max and (best is None or d < best[0]):
                    best = (d, idx)
            if best is not None:
                _add("backbone_N", "HBA", (best[1],), best[0])

        if "O" in res.atoms and lig_feat.hbd_idxs:
            o_pos = res.atoms["O"]
            best = None
            for idx in lig_feat.hbd_idxs:
                d = float(np.linalg.norm(coords[idx] - o_pos))
                if d <= etl_cfg.hbond_dist_max and (best is None or d < best[0]):
                    best = (d, idx)
            if best is not None:
                _add("backbone_O", "HBD", (best[1],), best[0])

        # Backbone O as halogen-bond acceptor
        if "O" in res.atoms and lig_feat.halogen_bonds:
            o_pos = res.atoms["O"]
            for c_idx, x_idx in lig_feat.halogen_bonds:
                d = float(np.linalg.norm(coords[x_idx] - o_pos))
                if d <= etl_cfg.halogen_dist_max:
                    ang = _angle_deg(coords[c_idx] - coords[x_idx], o_pos - coords[x_idx])
                    if ang >= etl_cfg.halogen_angle_min:
                        _add("backbone_O", "HalogenBond", (c_idx, x_idx), d, ang)

        # --- 2. Sidechain Salt Bridges ---
        sb_lig_atoms_pos: list[int] = []
        sb_min_d_pos = 1e9
        if chem.neg_atoms and lig_feat.pos_idxs:
            for r_aname in chem.neg_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for idx in lig_feat.pos_idxs:
                    d = float(np.linalg.norm(coords[idx] - rp))
                    if d <= etl_cfg.salt_bridge_dist_max:
                        sb_lig_atoms_pos.append(idx)
                        sb_min_d_pos = min(sb_min_d_pos, d)
        if sb_lig_atoms_pos:
            _add("sidechain", "SaltBridge_Pos", tuple(sb_lig_atoms_pos), sb_min_d_pos)

        sb_lig_atoms_neg: list[int] = []
        sb_min_d_neg = 1e9
        if chem.pos_atoms and lig_feat.neg_idxs:
            for r_aname in chem.pos_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for idx in lig_feat.neg_idxs:
                    d = float(np.linalg.norm(coords[idx] - rp))
                    if d <= etl_cfg.salt_bridge_dist_max:
                        sb_lig_atoms_neg.append(idx)
                        sb_min_d_neg = min(sb_min_d_neg, d)
        if sb_lig_atoms_neg:
            _add("sidechain", "SaltBridge_Neg", tuple(sb_lig_atoms_neg), sb_min_d_neg)

        # --- 3. Sidechain Hydrogen Bonds (directional) ---
        hbd_hits: list[int] = []
        hbd_min_d = 1e9
        if chem.hba_atoms and lig_feat.hbd_idxs:
            for r_aname in chem.hba_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for idx in lig_feat.hbd_idxs:
                    d = float(np.linalg.norm(coords[idx] - rp))
                    if d <= etl_cfg.hbond_dist_max:
                        hbd_hits.append(idx)
                        hbd_min_d = min(hbd_min_d, d)
        if hbd_hits:
            _add("sidechain", "HBD", tuple(hbd_hits), hbd_min_d)

        hba_hits: list[int] = []
        hba_min_d = 1e9
        if chem.hbd_atoms and lig_feat.hba_idxs:
            for r_aname in chem.hbd_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for idx in lig_feat.hba_idxs:
                    d = float(np.linalg.norm(coords[idx] - rp))
                    if d <= etl_cfg.hbond_dist_max:
                        hba_hits.append(idx)
                        hba_min_d = min(hba_min_d, d)
        if hba_hits:
            _add("sidechain", "HBA", tuple(hba_hits), hba_min_d)

        # --- 4. Sidechain Aromatic Rings: Pi-Stacking & Cation-Pi (Ligand Cation) ---
        res_rings: list[tuple[np.ndarray, np.ndarray]] = []
        for ring_names in chem.aromatic_rings:
            if all(an in res.atoms for an in ring_names):
                r_coords = np.stack([res.atoms[an] for an in ring_names], axis=0)
                res_rings.append(_ring_plane(r_coords))

        if res_rings and lig_feat.aromatic_rings:
            best_par = None
            best_t = None
            for r_cent, r_norm in res_rings:
                for l_atoms, l_cent, l_norm in lig_feat.aromatic_rings:
                    vec = l_cent - r_cent
                    d = float(np.linalg.norm(vec))
                    if d > etl_cfg.pi_stacking_dist_max or d < 2.5:
                        continue
                    ang = _angle_deg(r_norm, l_norm)
                    ang = min(ang, 180.0 - ang)  # fold into [0, 90]
                    # Lateral offset projection onto residue ring plane
                    proj = abs(float(np.dot(vec, r_norm)))
                    offset = float(np.sqrt(max(0.0, d * d - proj * proj)))
                    if ang <= 30.0 and offset <= 2.2:
                        if best_par is None or d < best_par[0]:
                            best_par = (d, ang, l_atoms)
                    elif 60.0 <= ang <= 90.0:
                        if best_t is None or d < best_t[0]:
                            best_t = (d, ang, l_atoms)
            if best_par is not None:
                _add("sidechain", "PiStacking_Parallel", best_par[2], best_par[0], best_par[1])
            if best_t is not None:
                _add("sidechain", "PiStacking_TShaped", best_t[2], best_t[0], best_t[1])

        if res_rings and lig_feat.pos_idxs:
            best_cp = None
            for r_cent, r_norm in res_rings:
                for idx in lig_feat.pos_idxs:
                    vec = coords[idx] - r_cent
                    d = float(np.linalg.norm(vec))
                    if d <= etl_cfg.cation_pi_dist_max:
                        cone = _angle_deg(vec, r_norm)
                        cone = min(cone, 180.0 - cone)
                        if cone <= 40.0 and (best_cp is None or d < best_cp[0]):
                            best_cp = (d, cone, (idx,))
            if best_cp is not None:
                _add("sidechain", "CationPi_LigCation", best_cp[2], best_cp[0], best_cp[1])

        # --- 5. Cation-Pi (Residue Cation ARG/LYS/HIS <-> Ligand Aromatic Ring) ---
        if chem.pos_atoms and lig_feat.aromatic_rings:
            best_rcp = None
            for r_aname in chem.pos_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for l_atoms, l_cent, l_norm in lig_feat.aromatic_rings:
                    vec = rp - l_cent
                    d = float(np.linalg.norm(vec))
                    if d <= etl_cfg.cation_pi_dist_max:
                        cone = _angle_deg(vec, l_norm)
                        cone = min(cone, 180.0 - cone)
                        if cone <= 40.0 and (best_rcp is None or d < best_rcp[0]):
                            best_rcp = (d, cone, l_atoms)
            if best_rcp is not None:
                _add("sidechain", "CationPi_ResCation", best_rcp[2], best_rcp[0], best_rcp[1])

        # --- 6. Sidechain Halogen Bond (C-X ... O/N/S) ---
        if chem.hba_atoms and lig_feat.halogen_bonds:
            best_xb = None
            for r_aname in chem.hba_atoms:
                if r_aname not in res.atoms:
                    continue
                rp = res.atoms[r_aname]
                for c_idx, x_idx in lig_feat.halogen_bonds:
                    d = float(np.linalg.norm(coords[x_idx] - rp))
                    if d <= etl_cfg.halogen_dist_max:
                        ang = _angle_deg(coords[c_idx] - coords[x_idx], rp - coords[x_idx])
                        if ang >= etl_cfg.halogen_angle_min:
                            if best_xb is None or d < best_xb[0]:
                                best_xb = (d, ang, (c_idx, x_idx))
            if best_xb is not None:
                _add("sidechain", "HalogenBond", best_xb[2], best_xb[0], best_xb[1])

        # --- 7. Sulfur-Pi (MET/CYS sulfur <-> ligand aromatic ring) ---
        if chem.sulfur_atoms and lig_feat.aromatic_rings:
            best_sp = None
            for r_aname in chem.sulfur_atoms:
                if r_aname not in res.atoms:
                    continue
                sp = res.atoms[r_aname]
                for l_atoms, l_cent, l_norm in lig_feat.aromatic_rings:
                    vec = sp - l_cent
                    d = float(np.linalg.norm(vec))
                    if d <= etl_cfg.sulfur_pi_dist_max:
                        ang = _angle_deg(vec, l_norm)
                        ang = min(ang, 180.0 - ang)
                        if ang <= 60.0 and (best_sp is None or d < best_sp[0]):
                            best_sp = (d, ang, l_atoms)
            if best_sp is not None:
                _add("sidechain", "SulfurPi", best_sp[2], best_sp[0], best_sp[1])

        # --- 8. Sidechain Hydrophobic Contact (collapsed per residue) ---
        if chem.hydrophobic_atoms and lig_feat.hydrophobe_idxs:
            r_hpts = [res.atoms[an] for an in chem.hydrophobic_atoms if an in res.atoms]
            if r_hpts:
                r_arr = np.stack(r_hpts, axis=0)
                l_idxs = sorted(lig_feat.hydrophobe_idxs)
                l_arr = coords[l_idxs]
                dmat = np.linalg.norm(l_arr[:, None, :] - r_arr[None, :, :], axis=-1)
                min_per_lig = dmat.min(axis=1)
                hit_pos = np.where(min_per_lig <= etl_cfg.hydrophobic_dist_max)[0]
                if len(hit_pos) > 0:
                    hit_atoms = tuple(l_idxs[int(i)] for i in hit_pos)
                    _add("sidechain", "Hydrophobic", hit_atoms, float(min_per_lig[hit_pos].min()))

        # --- 9. V2: Conserved Water-Mediated H-Bond Bridges (WaterBridged) ---
        if etl_cfg.include_water_bridges and cpx.nearby_waters:
            res_polar_names = set(chem.hbd_atoms) | set(chem.hba_atoms)
            res_polar_pts = [res.atoms[an] for an in res_polar_names if an in res.atoms]
            lig_polar_idxs = sorted(lig_feat.hbd_idxs | lig_feat.hba_idxs)
            if res_polar_pts and lig_polar_idxs:
                r_pol_arr = np.stack(res_polar_pts, axis=0)
                l_pol_arr = coords[lig_polar_idxs]
                best_wb: Optional[tuple[float, int]] = None
                for wp in cpx.nearby_waters:
                    d_res = float(np.linalg.norm(r_pol_arr - wp, axis=1).min())
                    if d_res <= etl_cfg.water_bridge_dist_max:
                        d_lig_all = np.linalg.norm(l_pol_arr - wp, axis=1)
                        min_i = int(np.argmin(d_lig_all))
                        d_lig = float(d_lig_all[min_i])
                        if d_lig <= etl_cfg.water_bridge_dist_max:
                            tot_d = d_res + d_lig
                            if best_wb is None or tot_d < best_wb[0]:
                                best_wb = (tot_d, lig_polar_idxs[min_i])
                if best_wb is not None:
                    _add("sidechain", "WaterBridged", (best_wb[1],), best_wb[0] * 0.5)

        # --- 10. V2: Covalent Attachment (CYS/LYS/SER/TYR/HIS) ---
        if etl_cfg.record_covalent and cpx.is_covalent and res.res_name in ("CYS", "LYS", "SER", "TYR", "HIS"):
            nuc_atoms = {
                "CYS": ("SG",), "LYS": ("NZ",), "SER": ("OG",), "TYR": ("OH",), "HIS": ("ND1", "NE2")
            }[res.res_name]
            best_cov: Optional[tuple[float, int]] = None
            for an in nuc_atoms:
                if an not in res.atoms:
                    continue
                d_all = np.linalg.norm(coords - res.atoms[an], axis=1)
                min_i = int(np.argmin(d_all))
                min_d = float(d_all[min_i])
                if min_d < etl_cfg.covalent_cutoff_angstrom and (best_cov is None or min_d < best_cov[0]):
                    best_cov = (min_d, min_i)
            if best_cov is not None:
                _add("sidechain", "Covalent", (best_cov[1],), best_cov[0])

    # --- 11. V2: Catalytic Metal Coordination (ZN, MG, FE, MN, CU) ---
    if etl_cfg.include_metals and cpx.nearby_metals:
        donor_idxs = [
            a.GetIdx() for a in cpx.ligand_mol.GetAtoms() if a.GetAtomicNum() in (7, 8, 16)
        ]
        if donor_idxs:
            d_coords = coords[donor_idxs]
            for m_ion in cpx.nearby_metals:
                dists = np.linalg.norm(d_coords - m_ion.coord, axis=1)
                hits = np.where(dists <= etl_cfg.metal_coord_dist_max)[0]
                if len(hits) > 0:
                    hit_atoms = tuple(sorted(donor_idxs[int(i)] for i in hits))
                    results.append(
                        DetectedInteraction(
                            residue=m_ion.metal_code,
                            chain_id=m_ion.chain_id,
                            entity_id="",
                            res_seq=m_ion.res_seq,
                            part="metal",
                            interaction_type="MetalCoord",
                            ligand_atom_idxs=hit_atoms,
                            distance=round(float(dists[hits].min()), 3),
                            angle=None,
                            frame_origin=m_ion.coord,
                            frame_rot=np.eye(3, dtype=np.float64),
                        )
                    )

    return results
