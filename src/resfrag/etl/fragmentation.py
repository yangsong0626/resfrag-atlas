"""Atom-anchored 3-level molecular fragmentation & RDKit medicinal chemistry profiling.

Given a ligand Mol and the specific atom indices contacting a protein residue, extracts:
  1. `motif`: minimal interacting functional group / ring-plus-exocyclic-group unit
  2. `building_block`: BRICS / ring-linker MedChem fragment WITH [*] exit vectors
  3. `ring_core`: minimal ring system core (if contact atoms touch a ring)

Also produces canonical 3D MolBlocks aligned into the target residue's local coordinate frame.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors, FilterCatalog, QED, rdMolDescriptors

# Initialize PAINS filter catalog once per process
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)


@dataclass(frozen=True)
class FragmentRecord:
    frag_id: str
    frag_level: str  # 'motif' | 'building_block' | 'ring_core'
    smiles: str  # Clean neutral/display canonical SMILES (without dummy atoms)
    attachment_smiles: str  # Canonical SMILES preserving [*] exit vectors
    contact_atom_idxs: tuple[int, ...]  # Atom indices in the fragment
    n_exit_vectors: int
    ligand_atom_span: str = ""  # Sorted ligand heavy-atom indices identifying this physical fragment instance
    canonical_3d_mol: Optional[str] = None


@dataclass(frozen=True)
class FragmentProperties:
    mw: float
    heavy_atoms: int
    clogp: float
    tpsa: float
    hbd: int
    hba: int
    rot_bonds: int
    fsp3: float
    qed: float
    sa_score: float
    pains_flag: bool


def _frag_hash(frag_level: str, smiles: str) -> str:
    return hashlib.sha1(f"{frag_level}|{smiles}".encode("utf-8")).hexdigest()[:16]


def _estimate_sa_score(mol: Chem.Mol) -> float:
    """Fast, deterministic synthetic accessibility estimate in [1.0 (easy), 10.0 (hard)].

    Uses ring complexity, spiro/bridgehead atoms, stereo centers, macrocycles, and size —
    closely correlated with Ertl SA score without external pickle files.
    """
    n_atoms = mol.GetNumHeavyAtoms()
    if n_atoms == 0:
        return 1.0
    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    macrocycles = sum(1 for r in mol.GetRingInfo().AtomRings() if len(r) > 8)
    size_pen = max(0.0, (n_atoms - 12) * 0.06)
    score = 1.5 + 0.35 * max(0, n_rings - 1) + 0.7 * n_spiro + 0.9 * n_bridge + 0.45 * n_stereo + 1.2 * macrocycles + size_pen
    return round(float(min(10.0, max(1.0, score))), 2)


def compute_fragment_properties(smiles: str) -> Optional[FragmentProperties]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    return FragmentProperties(
        mw=round(float(Descriptors.MolWt(mol)), 2),
        heavy_atoms=int(mol.GetNumHeavyAtoms()),
        clogp=round(float(Descriptors.MolLogP(mol)), 2),
        tpsa=round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        hbd=int(rdMolDescriptors.CalcNumHBD(mol)),
        hba=int(rdMolDescriptors.CalcNumHBA(mol)),
        rot_bonds=int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        fsp3=round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3),
        qed=round(float(QED.qed(mol)), 3),
        sa_score=_estimate_sa_score(mol),
        pains_flag=bool(_PAINS_CATALOG.HasMatch(mol)),
    )


def _strip_dummies_to_smiles(frag_mol: Chem.Mol) -> Optional[str]:
    """Replace [*] dummy atoms with hydrogens and return clean canonical SMILES.

    Converting dummy atoms (atomic num 0) to explicit H (atomic num 1) before calling
    Chem.RemoveHs preserves aromatic [nH] valences on cleaved indoles, imidazoles, and purines.
    """
    rw = Chem.RWMol(frag_mol)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(1)
            atom.SetIsotope(0)
            atom.SetFormalCharge(0)
    try:
        clean = rw.GetMol()
        Chem.SanitizeMol(clean)
        clean = Chem.RemoveHs(clean)
        if clean.GetNumHeavyAtoms() == 0:
            return None
        return Chem.MolToSmiles(clean, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def _extract_submol_with_dummies(
    mol: Chem.Mol,
    keep_atoms: set[int],
    contact_atoms: set[int],
    frame_origin: Optional[np.ndarray] = None,
    frame_rot: Optional[np.ndarray] = None,
    include_3d: bool = False,
) -> Optional[tuple[str, str, tuple[int, ...], int, Optional[str]]]:
    """Build a connected sub-molecule from `keep_atoms`, adding [*] dummy atoms at cut bonds."""
    if not keep_atoms:
        return None

    rw = Chem.RWMol()
    old_to_new: dict[int, int] = {}
    has_conf = include_3d and mol.GetNumConformers() > 0
    src_conf = mol.GetConformer() if has_conf else None
    new_coords: list[np.ndarray] = []

    for old_idx in sorted(keep_atoms):
        a = mol.GetAtomWithIdx(old_idx)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        na.SetIsAromatic(a.GetIsAromatic())
        if a.GetIsAromatic() and a.GetAtomicNum() in (7, 15, 5):
            na.SetNumExplicitHs(a.GetTotalNumHs())
        na.SetNoImplicit(False)
        new_idx = rw.AddAtom(na)
        old_to_new[old_idx] = new_idx
        if has_conf and src_conf is not None:
            p = src_conf.GetAtomPosition(old_idx)
            new_coords.append(np.array([p.x, p.y, p.z], dtype=np.float64))

    n_exit = 0
    for old_idx in sorted(keep_atoms):
        atom = mol.GetAtomWithIdx(old_idx)
        for bond in atom.GetBonds():
            nbr_idx = bond.GetOtherAtomIdx(old_idx)
            if nbr_idx in keep_atoms:
                if old_idx < nbr_idx:
                    rw.AddBond(old_to_new[old_idx], old_to_new[nbr_idx], bond.GetBondType())
            else:
                # Cut bond -> add [*] dummy exit vector!
                dummy = Chem.Atom(0)
                d_idx = rw.AddAtom(dummy)
                rw.AddBond(old_to_new[old_idx], d_idx, bond.GetBondType())
                n_exit += 1
                if has_conf and src_conf is not None:
                    p = src_conf.GetAtomPosition(nbr_idx)
                    new_coords.append(np.array([p.x, p.y, p.z], dtype=np.float64))

    sub = rw.GetMol()
    # Keep only the connected component containing contact atoms (safety against disconnected selections)
    frags = Chem.GetMolFrags(sub, asMols=False)
    if len(frags) > 1:
        contact_new = {old_to_new[i] for i in contact_atoms if i in old_to_new}
        best_comp = max(frags, key=lambda comp: len(set(comp) & contact_new))
        # Rebuild only for single best component
        best_old = {old_i for old_i, new_i in old_to_new.items() if new_i in best_comp}
        if len(best_old) < len(keep_atoms):
            return _extract_submol_with_dummies(
                mol, best_old, contact_atoms, frame_origin, frame_rot, include_3d=include_3d
            )

    try:
        Chem.SanitizeMol(sub)
    except Exception:
        try:
            Chem.SanitizeMol(
                sub,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )
            Chem.SetAromaticity(sub)
        except Exception:
            return None

    clean_smiles = _strip_dummies_to_smiles(sub)
    if not clean_smiles:
        return None

    # Canonicalize attachment SMILES cleanly (replace isotope labels if any with bare [*])
    attach_smiles = Chem.MolToSmiles(sub, canonical=True, isomericSmiles=False)

    # Map contact atoms to canonical SMILES atom order using RDKit _smilesAtomOutputOrder
    contact_new_set = {old_to_new[i] for i in contact_atoms if i in old_to_new}
    order_prop = sub.GetProp("_smilesAtomOutputOrder") if sub.HasProp("_smilesAtomOutputOrder") else ""
    if order_prop:
        order = [int(x) for x in order_prop.strip("[] ").split(",") if x.strip()]
        mapped_contacts = tuple(
            pos for pos, aidx in enumerate(order) if aidx in contact_new_set
        )
    else:
        mapped_contacts = tuple(sorted(contact_new_set))

    mol_3d_block: Optional[str] = None
    if has_conf and frame_origin is not None and frame_rot is not None and len(new_coords) == sub.GetNumAtoms():
        conf = Chem.Conformer(sub.GetNumAtoms())
        for i, pt in enumerate(new_coords):
            local = (pt - frame_origin) @ frame_rot.T
            conf.SetAtomPosition(i, (float(local[0]), float(local[1]), float(local[2])))
        sub.AddConformer(conf, assignId=True)
        try:
            mol_3d_block = Chem.MolToMolBlock(sub)
        except Exception:
            mol_3d_block = None

    return clean_smiles, attach_smiles, mapped_contacts, n_exit, mol_3d_block


def _find_cleavable_bonds(mol: Chem.Mol) -> set[tuple[int, int]]:
    """Find MedChem-meaningful cleavable bonds (BRICS + inter-ring single bonds)."""
    cut_bonds: set[tuple[int, int]] = set()
    for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
        cut_bonds.add((min(a1, a2), max(a1, a2)))

    # Also cleave acyclic single bonds connecting two ring atoms (e.g., biaryl / ring-ring linkers)
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if a1.IsInRing() and a2.IsInRing():
            cut_bonds.add((min(a1.GetIdx(), a2.GetIdx()), max(a1.GetIdx(), a2.GetIdx())))
    return cut_bonds


def _connected_component_without_cuts(
    mol: Chem.Mol,
    seed_atoms: set[int],
    cut_bonds: set[tuple[int, int]],
) -> set[int]:
    """Flood-fill from seed_atoms without crossing cut_bonds."""
    visited = set(seed_atoms)
    stack = list(seed_atoms)
    while stack:
        cur = stack.pop()
        for nbr in mol.GetAtomWithIdx(cur).GetNeighbors():
            ni = nbr.GetIdx()
            if ni in visited:
                continue
            edge = (min(cur, ni), max(cur, ni))
            if edge in cut_bonds:
                continue
            visited.add(ni)
            stack.append(ni)
    return visited


def _expand_rings(mol: Chem.Mol, atoms: set[int]) -> set[int]:
    """Include all fused/spiro ring atoms for any ring touched by `atoms`."""
    out = set(atoms)
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    changed = True
    while changed:
        changed = False
        for r in rings:
            if r & out and not r.issubset(out):
                out |= r
                changed = True
    return out


def extract_anchored_fragments(
    mol: Chem.Mol,
    contact_atom_idxs: tuple[int, ...],
    frame_origin: Optional[np.ndarray] = None,
    frame_rot: Optional[np.ndarray] = None,
    include_3d: bool = False,
) -> list[FragmentRecord]:
    """Extract 3-level atom-anchored fragments for one residue-ligand interaction."""
    contact_set = {i for i in contact_atom_idxs if 0 <= i < mol.GetNumAtoms()}
    if not contact_set:
        return []

    records: list[FragmentRecord] = []

    # --- Level 1: Functional Motif (contact atoms + touched ring + directly bonded polar/multiple-bond groups) ---
    motif_atoms = _expand_rings(mol, contact_set)
    # Include directly attached heteroatoms, carbonyl/sulfonyl/nitro/CF3 neighbors of contact atoms
    extra: set[int] = set()
    for idx in list(motif_atoms):
        atom = mol.GetAtomWithIdx(idx)
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            ni = nbr.GetIdx()
            if ni in motif_atoms:
                continue
            # Always include double/triple-bonded exocyclic partners (e.g., =O, =N, #N)
            if bond.GetBondType() != Chem.BondType.SINGLE:
                extra.add(ni)
            # If contact atom itself is a heteroatom or halogen, include its carbon anchor + heteroatom partners
            elif idx in contact_set and (
                atom.GetAtomicNum() != 6 or nbr.GetAtomicNum() != 6
            ):
                extra.add(ni)
                # Also grab sibling double-bonded/hetero atoms on that carbon (e.g., C(=O)O, CF3, SO2)
                for b2 in nbr.GetBonds():
                    n2 = b2.GetOtherAtom(nbr)
                    if n2.GetAtomicNum() != 6 and not n2.IsInRing():
                        extra.add(n2.GetIdx())
    motif_atoms |= extra
    motif_atoms = _expand_rings(mol, motif_atoms)

    # Cap motif size to avoid capturing entire giant non-ring macromolecules
    if 1 <= len(motif_atoms) <= 22:
        res1 = _extract_submol_with_dummies(
            mol, motif_atoms, contact_set, frame_origin, frame_rot, include_3d=include_3d
        )
        if res1 is not None:
            sm, asm, cidxs, n_exit, m3d = res1
            records.append(
                FragmentRecord(
                    frag_id=_frag_hash("motif", sm),
                    frag_level="motif",
                    smiles=sm,
                    attachment_smiles=asm,
                    contact_atom_idxs=cidxs,
                    n_exit_vectors=n_exit,
                    ligand_atom_span=",".join(str(i) for i in sorted(motif_atoms)),
                    canonical_3d_mol=m3d,
                )
            )

    # --- Level 2: MedChem Building Block (BRICS + inter-ring cuts, with [*] exit vectors) ---
    cut_bonds = _find_cleavable_bonds(mol)
    bb_atoms = _connected_component_without_cuts(mol, contact_set, cut_bonds)
    # If BRICS fragment is too tiny (1-2 heavy atoms, e.g. lone -OH/-NH2 cleaved from ring),
    # merge with its immediate ring neighbor so the building block is medchem-actionable
    if len(bb_atoms) <= 2:
        expanded = set(bb_atoms)
        for idx in list(bb_atoms):
            for nbr in mol.GetAtomWithIdx(idx).GetNeighbors():
                expanded.add(nbr.GetIdx())
        bb_atoms = _expand_rings(mol, expanded)

    if 2 <= len(bb_atoms) <= 32:
        res2 = _extract_submol_with_dummies(
            mol, bb_atoms, contact_set, frame_origin, frame_rot, include_3d=include_3d
        )
        if res2 is not None:
            sm, asm, cidxs, n_exit, m3d = res2
            records.append(
                FragmentRecord(
                    frag_id=_frag_hash("building_block", sm),
                    frag_level="building_block",
                    smiles=sm,
                    attachment_smiles=asm,
                    contact_atom_idxs=cidxs,
                    n_exit_vectors=n_exit,
                    ligand_atom_span=",".join(str(i) for i in sorted(bb_atoms)),
                    canonical_3d_mol=m3d,
                )
            )

    # --- Level 3: Ring Core (minimal fused ring system touching or directly attached to contact atoms) ---
    ring_seeds = {i for i in contact_set if mol.GetAtomWithIdx(i).IsInRing()}
    if not ring_seeds:
        for i in contact_set:
            for nbr in mol.GetAtomWithIdx(i).GetNeighbors():
                if nbr.IsInRing():
                    ring_seeds.add(nbr.GetIdx())
    if ring_seeds:
        ring_atoms = _expand_rings(mol, ring_seeds)
        if 3 <= len(ring_atoms) <= 24:
            res3 = _extract_submol_with_dummies(
                mol, ring_atoms, contact_set & ring_atoms or ring_seeds, frame_origin, frame_rot, include_3d=False
            )
            if res3 is not None:
                sm, asm, cidxs, n_exit, _ = res3
                records.append(
                    FragmentRecord(
                        frag_id=_frag_hash("ring_core", sm),
                        frag_level="ring_core",
                        smiles=sm,
                        attachment_smiles=asm,
                        contact_atom_idxs=cidxs,
                        n_exit_vectors=n_exit,
                        ligand_atom_span=",".join(str(i) for i in sorted(ring_atoms)),
                        canonical_3d_mol=None,
                    )
                )

    return records
