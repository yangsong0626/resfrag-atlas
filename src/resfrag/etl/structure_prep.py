"""mmCIF structure parsing, ligand QC, CCD 3D mapping, and pH 7.4 ionization normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from resfrag.config import ETLConfig, FetchConfig
from resfrag.data.amino_acids import AMINO_ACID_CHEM, CATALYTIC_METALS
from resfrag.data.artifacts import is_artifact_ccd, is_cofactor_ccd
from resfrag.fetch.ccd_cache import CCDCache

# Deterministic pH ~7.4 ionization SMARTS reactions (applied sequentially to small-molecule ligands)
_IONIZATION_REACTIONS: list[AllChem.ChemicalReaction] = [
    # Carboxylic acid -> carboxylate
    AllChem.ReactionFromSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]"),
    # Sulfonic / sulfinic acid -> deprotonated
    AllChem.ReactionFromSmarts("[S:1](=[O:2])(=[O:3])[OH:4]>>[S:1](=[O:2])(=[O:3])[O-:4]"),
    # Phosphonic / phosphoric acid -> deprotonated
    AllChem.ReactionFromSmarts("[P:1](=[O:2])[OH:3]>>[P:1](=[O:2])[O-:3]"),
    # Tetrazole -> deprotonated
    AllChem.ReactionFromSmarts("[nH:1]1[n:2][n:3][n:4][c:5]1>>[n-:1]1[n:2][n:3][n:4][c:5]1"),
    # Aliphatic primary amine (not amide/sulfonamide/aniline/enolamine) -> protonated
    AllChem.ReactionFromSmarts("[NH2;X3;!$(NC=[O,S,N]);!$(NS=O);!$(Nc):1]>>[NH3+:1]"),
    # Aliphatic secondary amine -> protonated
    AllChem.ReactionFromSmarts("[NH1;X3;!$(NC=[O,S,N]);!$(NS=O);!$(Nc):1]>>[NH2+:1]"),
    # Aliphatic tertiary amine -> protonated
    AllChem.ReactionFromSmarts("[N;X3;H0;!$(NC=[O,S,N]);!$(NS=O);!$(Nc);!$([N+](=O)):1]>>[NH+:1]"),
    # Amidine / guanidine imine nitrogen -> protonated
    AllChem.ReactionFromSmarts("[N;X2;H1:1]=[C:2]([N:3])>>[NH2+:1]=[C:2]([N:3])"),
]


def normalize_ligand_ph74(mol: Chem.Mol) -> Chem.Mol:
    """Apply lightweight deterministic pH ~7.4 protonation/deprotonation rules while keeping 3D coords."""
    # Store original atom order & conformer
    has_conf = mol.GetNumConformers() > 0
    if has_conf:
        conf = mol.GetConformer()
        orig_coords = [
            (conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
            for i in range(mol.GetNumAtoms())
        ]
    else:
        orig_coords = []

    work = Chem.RWMol(mol)
    # Apply formal charge updates in-place via SMARTS matching (preserves atom indices & 3D conf!)
    # 1. Deprotonate carboxylic acids
    for pat in (
        Chem.MolFromSmarts("[C](=O)[OH1;X2;+0]"),
        Chem.MolFromSmarts("[S](=O)(=O)[OH1;X2;+0]"),
        Chem.MolFromSmarts("[P](=O)[OH1;X2;+0]"),
    ):
        for match in work.GetSubstructMatches(pat):
            o_atom = work.GetAtomWithIdx(match[-1])
            o_atom.SetFormalCharge(-1)

    # 2. Deprotonate acidic tetrazole NH
    tet_pat = Chem.MolFromSmarts("[nH1;+0]1nnnc1")
    for match in work.GetSubstructMatches(tet_pat):
        work.GetAtomWithIdx(match[0]).SetFormalCharge(-1)

    # 3. Protonate basic aliphatic amines (exclude amides, sulfonamides, anilines, conjugated N)
    amine_pat = Chem.MolFromSmarts(
        "[N;X3;+0;!a;!$(N[C,S,P]=[O,S,N]);!$(Nc);!$(N=*);!$(N#*)]"
    )
    for match in work.GetSubstructMatches(amine_pat):
        work.GetAtomWithIdx(match[0]).SetFormalCharge(1)

    # 4. Protonate amidine / guanidine sp2 N
    amid_pat = Chem.MolFromSmarts("[N;X2;H1;+0]=[C]([N;X3])")
    for match in work.GetSubstructMatches(amid_pat):
        work.GetAtomWithIdx(match[0]).SetFormalCharge(1)

    out = work.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        # Revert if any rare valence edge case occurs
        return mol

    if has_conf and out.GetNumConformers() == 0:
        new_conf = Chem.Conformer(out.GetNumAtoms())
        for i, (x, y, z) in enumerate(orig_coords):
            new_conf.SetAtomPosition(i, (x, y, z))
        out.AddConformer(new_conf, assignId=True)
    return out


@dataclass
class ProteinResidue3D:
    chain_id: str
    entity_id: str
    res_name: str
    res_seq: int
    icode: str
    atoms: dict[str, np.ndarray]  # atom_name -> xyz (3,)


@dataclass
class MetalIon3D:
    chain_id: str
    metal_code: str
    res_seq: int
    coord: np.ndarray  # (3,)


@dataclass
class PreparedComplex:
    pdb_id: str
    resolution: Optional[float]
    chain_id: str
    ligand_ccd: str
    ligand_res_seq: int
    is_cofactor: bool
    ligand_mol: Chem.Mol  # RDKit Mol with exact 3D conformer & pH 7.4 formal charges
    ligand_smiles: str
    nearby_residues: list[ProteinResidue3D]
    nearby_metals: list[MetalIon3D] = field(default_factory=list)
    nearby_waters: list[np.ndarray] = field(default_factory=list)
    is_covalent: bool = False


def _residue_heavy_atoms(res: gemmi.Residue) -> dict[str, tuple[np.ndarray, float]]:
    """Return heavy atom coordinates & occupancy, keeping only primary altloc."""
    atoms: dict[str, tuple[np.ndarray, float]] = {}
    for atom in res:
        if atom.is_hydrogen():
            continue
        alt = atom.altloc
        name = atom.name.strip()
        if name in atoms:
            # Prefer blank altloc or higher occupancy
            if alt in ("", " ", "\x00"):
                atoms[name] = (
                    np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                    float(atom.occ),
                )
            elif atom.occ > atoms[name][1]:
                atoms[name] = (
                    np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                    float(atom.occ),
                )
        else:
            if alt in ("", " ", "\x00", "A"):
                atoms[name] = (
                    np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                    float(atom.occ),
                )
    return atoms


def _map_ccd_to_3d(
    ccd_mol: Chem.Mol,
    obs_atoms: dict[str, tuple[np.ndarray, float]],
    min_match_fraction: float = 0.85,
) -> Optional[Chem.Mol]:
    """Map observed 3D heavy-atom coordinates from gemmi onto the exact CCD RDKit Mol."""
    n_ccd = ccd_mol.GetNumAtoms()
    if n_ccd == 0:
        return None

    matched_coords: dict[int, np.ndarray] = {}
    missing_indices: list[int] = []
    for idx in range(n_ccd):
        atom = ccd_mol.GetAtomWithIdx(idx)
        aid = atom.GetProp("ccd_atom_id") if atom.HasProp("ccd_atom_id") else ""
        if aid in obs_atoms:
            matched_coords[idx] = obs_atoms[aid][0]
        else:
            missing_indices.append(idx)

    if len(matched_coords) / n_ccd < min_match_fraction:
        return None

    if missing_indices:
        rw = Chem.RWMol(ccd_mol)
        # Keep coordinate mapping via atom property before removing missing atoms
        for idx, xyz in matched_coords.items():
            rw.GetAtomWithIdx(idx).SetProp("_xyz", f"{xyz[0]},{xyz[1]},{xyz[2]}")
        for idx in sorted(missing_indices, reverse=True):
            rw.RemoveAtom(idx)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            x, y, z = map(float, mol.GetAtomWithIdx(i).GetProp("_xyz").split(","))
            conf.SetAtomPosition(i, (x, y, z))
            mol.GetAtomWithIdx(i).ClearProp("_xyz")
        mol.AddConformer(conf, assignId=True)
        return mol

    mol = Chem.Mol(ccd_mol)
    conf = Chem.Conformer(n_ccd)
    for idx, xyz in matched_coords.items():
        conf.SetAtomPosition(idx, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def scan_ligand_ccds_in_mmcif(cif_path: Path, fetch_cfg: FetchConfig) -> set[str]:
    """Fast pre-scan of candidate non-artifact ligand CCD codes in an mmCIF file."""
    ccds: set[str] = set()
    try:
        st = gemmi.read_structure(str(cif_path))
    except Exception:
        return ccds
    if len(st) == 0:
        return ccds
    model = st[0]
    for chain in model:
        for res in chain:
            if res.het_flag != "H":
                continue
            name = res.name.strip().upper()
            if is_artifact_ccd(name):
                continue
            heavy = sum(1 for a in res if not a.is_hydrogen() and a.altloc in ("", " ", "\x00", "A"))
            if fetch_cfg.min_ligand_heavy_atoms <= heavy <= fetch_cfg.max_ligand_heavy_atoms:
                ccds.add(name)
    return ccds


def extract_complexes_from_mmcif(
    cif_path: Path,
    ccd_cache: CCDCache,
    fetch_cfg: FetchConfig,
    etl_cfg: ETLConfig,
    pocket_radius: float = 7.0,
) -> list[PreparedComplex]:
    """Parse one mmCIF file and extract all QC-passed non-covalent ligand complexes."""
    try:
        st = gemmi.read_structure(str(cif_path))
    except Exception:
        return []
    if len(st) == 0:
        return []

    pdb_id = (st.name or cif_path.name.split(".")[0]).upper()
    resolution = float(st.resolution) if st.resolution and st.resolution > 0 else None
    if resolution is not None and resolution > fetch_cfg.max_resolution + 0.05:
        return []

    model = st[0]

    # Collect all standard protein residues once for fast spatial lookup
    protein_residues: list[ProteinResidue3D] = []
    prot_centroids: list[np.ndarray] = []
    prot_all_coords: list[np.ndarray] = []

    for chain in model:
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in AMINO_ACID_CHEM:
                continue
            atom_map = _residue_heavy_atoms(res)
            if "CA" not in atom_map or len(atom_map) < 4:
                continue
            coords_only = {k: v[0] for k, v in atom_map.items()}
            pts = np.stack(list(coords_only.values()), axis=0)
            entity_id = res.entity_id if hasattr(res, "entity_id") and res.entity_id else ""
            protein_residues.append(
                ProteinResidue3D(
                    chain_id=chain.name,
                    entity_id=str(entity_id),
                    res_name=rname,
                    res_seq=int(res.seqid.num),
                    icode=str(res.seqid.icode).strip(),
                    atoms=coords_only,
                )
            )
            prot_centroids.append(pts.mean(axis=0))
            prot_all_coords.append(pts)

    if not protein_residues:
        return []

    prot_centroids_arr = np.stack(prot_centroids, axis=0)  # (N_res, 3)

    # Optionally collect catalytic metal ions and ordered crystallographic waters
    all_metals: list[MetalIon3D] = []
    all_waters: list[np.ndarray] = []
    if etl_cfg.include_metals or etl_cfg.include_water_bridges:
        for ch in model:
            for res in ch:
                if res.het_flag != "H":
                    continue
                rname = res.name.strip().upper()
                if etl_cfg.include_metals and rname in CATALYTIC_METALS:
                    for atom in res:
                        if atom.altloc in ("", " ", "\x00", "A") and atom.occ >= etl_cfg.min_occupancy:
                            all_metals.append(
                                MetalIon3D(
                                    chain_id=ch.name,
                                    metal_code=rname,
                                    res_seq=int(res.seqid.num),
                                    coord=np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64),
                                )
                            )
                            break
                elif etl_cfg.include_water_bridges and rname in ("HOH", "WAT"):
                    for atom in res:
                        if not atom.is_hydrogen() and atom.altloc in ("", " ", "\x00", "A") and atom.occ >= etl_cfg.min_occupancy:
                            all_waters.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64))
                            break

    # Keep all valid ligand instances, downstream cluster-level dedup removes redundancy cleanly!
    complexes: list[PreparedComplex] = []
    seen_lig_ccd_in_pdb: set[str] = set()

    for chain in model:
        for res in chain:
            if res.het_flag != "H":
                continue
            ccd_id = res.name.strip().upper()
            if etl_cfg.exclude_artifacts and is_artifact_ccd(ccd_id):
                continue
            # Keep at most one best-occupancy copy per CCD per PDB to avoid homomer inflation
            if ccd_id in seen_lig_ccd_in_pdb:
                continue

            obs_atoms = _residue_heavy_atoms(res)
            n_heavy = len(obs_atoms)
            if not (fetch_cfg.min_ligand_heavy_atoms <= n_heavy <= fetch_cfg.max_ligand_heavy_atoms):
                continue

            mean_occ = float(np.mean([v[1] for v in obs_atoms.values()]))
            if mean_occ < etl_cfg.min_occupancy:
                continue

            lig_pts = np.stack([v[0] for v in obs_atoms.values()], axis=0)
            lig_center = lig_pts.mean(axis=0)
            lig_radius = float(np.max(np.linalg.norm(lig_pts - lig_center, axis=1)))

            # Broad-phase residue search (centroid distance <= lig_radius + pocket_radius + 6 A)
            coarse_dists = np.linalg.norm(prot_centroids_arr - lig_center, axis=1)
            cand_idxs = np.where(coarse_dists <= lig_radius + pocket_radius + 6.0)[0]
            if len(cand_idxs) == 0:
                continue

            # Fine-phase contact & covalent bond check
            nearby: list[ProteinResidue3D] = []
            is_covalent = False
            for ridx in cand_idxs:
                rpts = prot_all_coords[ridx]
                # Pairwise distance matrix (N_lig, N_res_atom)
                dmat = np.linalg.norm(lig_pts[:, None, :] - rpts[None, :, :], axis=-1)
                min_d = float(dmat.min())
                if min_d < etl_cfg.covalent_cutoff_angstrom:
                    is_covalent = True
                    break
                if min_d <= pocket_radius:
                    nearby.append(protein_residues[ridx])

            if is_covalent and etl_cfg.exclude_covalent and not etl_cfg.record_covalent:
                continue
            if len(nearby) < 2:
                # Ignore surface-floating ligands with fewer than 2 protein residues nearby
                continue

            nearby_metals: list[MetalIon3D] = []
            if etl_cfg.include_metals and all_metals:
                for m_ion in all_metals:
                    if float(np.linalg.norm(lig_pts - m_ion.coord, axis=1).min()) <= etl_cfg.metal_coord_dist_max + 0.5:
                        nearby_metals.append(m_ion)

            nearby_waters: list[np.ndarray] = []
            if etl_cfg.include_water_bridges and all_waters:
                for wp in all_waters:
                    if float(np.linalg.norm(lig_pts - wp, axis=1).min()) <= etl_cfg.water_bridge_dist_max + 0.2:
                        nearby_waters.append(wp)

            ccd_mol = ccd_cache.get_mol(ccd_id, fetch_if_missing=False)
            if ccd_mol is None:
                continue
            lig_mol = _map_ccd_to_3d(ccd_mol, obs_atoms)
            if lig_mol is None:
                continue

            lig_mol = normalize_ligand_ph74(lig_mol)
            try:
                lig_smiles = Chem.MolToSmiles(lig_mol, canonical=True)
            except Exception:
                continue

            seen_lig_ccd_in_pdb.add(ccd_id)
            complexes.append(
                PreparedComplex(
                    pdb_id=pdb_id,
                    resolution=resolution,
                    chain_id=chain.name,
                    ligand_ccd=ccd_id,
                    ligand_res_seq=int(res.seqid.num),
                    is_cofactor=is_cofactor_ccd(ccd_id),
                    ligand_mol=lig_mol,
                    ligand_smiles=lig_smiles,
                    nearby_residues=nearby,
                    nearby_metals=nearby_metals,
                    nearby_waters=nearby_waters,
                    is_covalent=is_covalent,
                )
            )

    return complexes
