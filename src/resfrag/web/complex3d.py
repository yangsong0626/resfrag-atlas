"""Extract real PDB 3D interaction scenes (target residue + ligand + pocket + dashed bonds)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import gemmi
import httpx
import numpy as np
from rdkit import Chem

from resfrag.data.amino_acids import AMINO_ACID_CHEM, BACKBONE_ATOMS
from resfrag.etl.structure_prep import _map_ccd_to_3d, _residue_heavy_atoms, normalize_ligand_ph74
from resfrag.fetch.ccd_cache import CCDCache
from resfrag.fetch.rcsb_client import RCSB_MMCIF_URL

_INTERACTION_COLORS: dict[str, str] = {
    "HBD": "#facc15",               # yellow
    "HBA": "#facc15",               # yellow
    "SaltBridge_Pos": "#f472b6",    # pink/magenta
    "SaltBridge_Neg": "#f472b6",    # pink/magenta
    "PiStacking_Parallel": "#c084fc",  # purple
    "PiStacking_TShaped": "#c084fc",   # purple
    "CationPi_LigCation": "#a78bfa",   # violet
    "CationPi_ResCation": "#a78bfa",   # violet
    "HalogenBond": "#22d3ee",       # cyan
    "SulfurPi": "#fbbf24",          # amber
    "Hydrophobic": "#fb923c",       # orange
}


def _safe_pdb_chain(chain_name: str, fallback: str = "A") -> str:
    """PDB format restricts chain IDs to 1 character; map multi-char mmCIF chains safely."""
    s = (chain_name or "").strip()
    if len(s) == 1 and s.isalnum():
        return s
    return fallback


def _residue_to_pdb_block(chain_name: str, res: gemmi.Residue) -> str:
    """Serialize a single gemmi Residue (primary altloc heavy atoms) to a minimal PDB block."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain(_safe_pdb_chain(chain_name, "A"))
    new_res = gemmi.Residue()
    new_res.name = res.name
    new_res.seqid = res.seqid
    new_res.het_flag = res.het_flag
    seen: set[str] = set()
    for atom in res:
        if atom.is_hydrogen():
            continue
        if atom.altloc not in ("", " ", "\x00", "A"):
            continue
        aname = atom.name.strip()
        if aname in seen:
            continue
        seen.add(aname)
        a_copy = atom.clone()
        a_copy.altloc = "\x00"
        new_res.add_atom(a_copy)
    ch.add_residue(new_res)
    model.add_chain(ch)
    st.add_model(model)
    return st.make_minimal_pdb()


def _residues_to_pdb_block(items: list[tuple[str, gemmi.Residue]]) -> str:
    st = gemmi.Structure()
    model = gemmi.Model("1")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    chain_map: dict[str, str] = {}
    chains: dict[str, gemmi.Chain] = {}
    for ch_name, res in items:
        if ch_name not in chain_map:
            pdb_ch = _safe_pdb_chain(ch_name, alphabet[len(chain_map) % len(alphabet)])
            if pdb_ch in chains:
                pdb_ch = alphabet[len(chains) % len(alphabet)]
            chain_map[ch_name] = pdb_ch
        key = chain_map[ch_name]
        if key not in chains:
            chains[key] = gemmi.Chain(key)
        new_res = gemmi.Residue()
        new_res.name = res.name
        new_res.seqid = res.seqid
        new_res.het_flag = res.het_flag
        seen: set[str] = set()
        for atom in res:
            if atom.is_hydrogen() or atom.altloc not in ("", " ", "\x00", "A"):
                continue
            aname = atom.name.strip()
            if aname in seen:
                continue
            seen.add(aname)
            a_copy = atom.clone()
            a_copy.altloc = "\x00"
            new_res.add_atom(a_copy)
        chains[key].add_residue(new_res)
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    return st.make_minimal_pdb()


def _find_fragment_atom_indices(lig_mol: Chem.Mol, frag_smiles: str, target_pts: np.ndarray) -> set[int]:
    """Identify which atoms of the full ligand belong to the matched fragment nearest target residue."""
    frag_q = Chem.MolFromSmiles(frag_smiles)
    if frag_q is None:
        return set(range(lig_mol.GetNumAtoms()))
    matches = lig_mol.GetSubstructMatches(frag_q)
    if not matches:
        # Fallback: try matching without formal charges/aromatic strictness via stripped dummy SMILES
        return set(range(lig_mol.GetNumAtoms()))
    conf = lig_mol.GetConformer()
    best_match = matches[0]
    best_dist = 1e9
    for match in matches:
        pts = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in match],
            dtype=np.float64,
        )
        d = float(np.linalg.norm(pts[:, None, :] - target_pts[None, :, :], axis=-1).min())
        if d < best_dist:
            best_dist = d
            best_match = match
    return set(best_match)


def _compute_interaction_lines(
    res_name: str,
    res_atoms: dict[str, np.ndarray],
    part: str,
    itype: str,
    lig_mol: Optional[Chem.Mol],
    lig_obs_atoms: dict[str, tuple[np.ndarray, float]],
    frag_atom_idxs: set[int],
) -> list[dict[str, Any]]:
    """Compute real 3D start/end coordinates for dashed interaction lines between residue & fragment."""
    chem = AMINO_ACID_CHEM.get(res_name)
    if chem is None:
        return []

    # Candidate residue anchor points (atom_name -> xyz)
    res_anchors: list[tuple[str, np.ndarray]] = []
    if part == "backbone_N" and "N" in res_atoms:
        res_anchors.append(("N", res_atoms["N"]))
    elif part == "backbone_O" and "O" in res_atoms:
        res_anchors.append(("O", res_atoms["O"]))
    else:
        if itype in ("PiStacking_Parallel", "PiStacking_TShaped", "CationPi_LigCation"):
            for ring in chem.aromatic_rings:
                if all(a in res_atoms for a in ring):
                    cent = np.mean([res_atoms[a] for a in ring], axis=0)
                    res_anchors.append(("Ring", cent))
        elif itype == "SaltBridge_Pos":
            for a in chem.neg_atoms:
                if a in res_atoms and a not in ("CG", "CD"):
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "SaltBridge_Neg":
            for a in chem.pos_atoms:
                if a in res_atoms and a not in ("CZ", "CE1"):
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "HBD":
            for a in chem.hba_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "HBA":
            for a in chem.hbd_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "CationPi_ResCation":
            for a in chem.pos_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "HalogenBond":
            for a in chem.hba_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "SulfurPi":
            for a in chem.sulfur_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))
        elif itype == "Hydrophobic":
            for a in chem.hydrophobic_atoms:
                if a in res_atoms:
                    res_anchors.append((a, res_atoms[a]))

    if not res_anchors:
        for k, v in res_atoms.items():
            if k not in BACKBONE_ATOMS:
                res_anchors.append((k, v))

    # Candidate ligand anchor points inside the fragment
    lig_anchors: list[tuple[str, np.ndarray]] = []
    if lig_mol is not None and lig_mol.GetNumConformers() > 0:
        conf = lig_mol.GetConformer()
        if itype in ("PiStacking_Parallel", "PiStacking_TShaped", "CationPi_ResCation", "SulfurPi"):
            for ring in lig_mol.GetRingInfo().AtomRings():
                if len(ring) in (5, 6) and all(lig_mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    if set(ring) & frag_atom_idxs:
                        cent = np.mean(
                            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in ring],
                            axis=0,
                        )
                        lig_anchors.append(("LigRing", cent))
        if not lig_anchors:
            for idx in sorted(frag_atom_idxs):
                atom = lig_mol.GetAtomWithIdx(idx)
                anum = atom.GetAtomicNum()
                p = conf.GetAtomPosition(idx)
                xyz = np.array([p.x, p.y, p.z], dtype=np.float64)
                if itype in ("HBD", "HBA", "SaltBridge_Pos", "SaltBridge_Neg", "CationPi_LigCation"):
                    if anum in (7, 8, 9, 16):
                        lig_anchors.append((atom.GetSymbol(), xyz))
                elif itype == "HalogenBond":
                    if anum in (17, 35, 53):
                        lig_anchors.append((atom.GetSymbol(), xyz))
                else:
                    if anum in (6, 16, 17, 35, 53):
                        lig_anchors.append((atom.GetSymbol(), xyz))

    if not lig_anchors:
        lig_anchors = [(k, v[0]) for k, v in lig_obs_atoms.items()]

    # Pick closest 1–2 chemically sensible contact vectors within cutoff
    cutoff = 5.8 if "Pi" in itype else (4.6 if "SaltBridge" in itype else 4.1)
    pairs: list[tuple[float, str, np.ndarray, str, np.ndarray]] = []
    for r_lbl, rp in res_anchors:
        for l_lbl, lp in lig_anchors:
            d = float(np.linalg.norm(rp - lp))
            if d <= cutoff:
                pairs.append((d, r_lbl, rp, l_lbl, lp))
    pairs.sort(key=lambda x: x[0])

    max_lines = 2 if itype in ("SaltBridge_Pos", "SaltBridge_Neg", "HBD", "HBA") else 1
    chosen: list[dict[str, Any]] = []
    used_r: set[str] = set()
    color = _INTERACTION_COLORS.get(itype, "#facc15")
    for d, r_lbl, rp, l_lbl, lp in pairs:
        if len(chosen) >= max_lines:
            break
        if len(chosen) > 0 and r_lbl in used_r and d > pairs[0][0] + 0.5:
            continue
        used_r.add(r_lbl)
        chosen.append({
            "start": [round(float(rp[0]), 3), round(float(rp[1]), 3), round(float(rp[2]), 3)],
            "end": [round(float(lp[0]), 3), round(float(lp[1]), 3), round(float(lp[2]), 3)],
            "distance": round(d, 2),
            "label": f"{d:.2f} A",
            "res_atom": r_lbl,
            "lig_atom": l_lbl,
            "color": color,
        })
    return chosen


def build_real_pdb_3d_scene(
    pdb_id: str,
    chain_id: str,
    res_seq: int,
    ligand_ccd: str,
    frag_smiles: str,
    part: str,
    itype: str,
    mmcif_dir: Path,
    ccd_dir: Path,
    ccd_index_db: Optional[Path] = None,
    pocket_radius: float = 5.5,
    fetch_if_missing: bool = True,
) -> Optional[dict[str, Any]]:
    """Extract real crystal coordinates for target residue, ligand (with fragment highlight), pocket, and dashes.

    If `{PDB_ID}.cif.gz` is not cached locally (e.g. when using a standalone Colab-built `resfrag_full.sqlite`),
    lazily fetches that single structure (~100 KB) from RCSB and caches it into `mmcif_dir`.
    """
    pdb_u = pdb_id.upper()
    cif_path = mmcif_dir / f"{pdb_u}.cif.gz"
    if not cif_path.exists():
        alt_cif = mmcif_dir / f"{pdb_u}.cif"
        if alt_cif.exists():
            cif_path = alt_cif
        elif fetch_if_missing:
            try:
                mmcif_dir.mkdir(parents=True, exist_ok=True)
                url = RCSB_MMCIF_URL.format(pdb_id=pdb_u)
                with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                    resp = client.get(url)
                    if resp.status_code == 200 and len(resp.content) > 256:
                        tmp = cif_path.with_suffix(".gz.tmp")
                        tmp.write_bytes(resp.content)
                        tmp.replace(cif_path)
            except Exception:
                return None
        if not cif_path.exists():
            return None

    try:
        st = gemmi.read_structure(str(cif_path))
    except Exception:
        return None
    if len(st) == 0:
        return None
    model = st[0]

    # 1. Locate target residue
    target_res: Optional[gemmi.Residue] = None
    target_chain_name = chain_id
    for ch in model:
        if ch.name != chain_id:
            continue
        for res in ch:
            if int(res.seqid.num) == int(res_seq) and res.name.strip().upper() in AMINO_ACID_CHEM:
                target_res = res
                break
        if target_res is not None:
            break
    if target_res is None:
        return None

    target_atom_map = _residue_heavy_atoms(target_res)
    target_coords = {k: v[0] for k, v in target_atom_map.items()}
    target_pts = np.stack(list(target_coords.values()), axis=0)
    target_center = target_pts.mean(axis=0)

    # 2. Locate the nearest copy of `ligand_ccd` to `target_res`
    best_lig: Optional[tuple[float, str, gemmi.Residue, dict[str, tuple[np.ndarray, float]]]] = None
    for ch in model:
        for res in ch:
            if res.name.strip().upper() != ligand_ccd.upper():
                continue
            obs = _residue_heavy_atoms(res)
            if not obs:
                continue
            lpts = np.stack([v[0] for v in obs.values()], axis=0)
            d = float(np.linalg.norm(lpts[:, None, :] - target_pts[None, :, :], axis=-1).min())
            if best_lig is None or d < best_lig[0]:
                best_lig = (d, ch.name, res, obs)
    if best_lig is None:
        return None

    _, lig_chain, lig_res, lig_obs = best_lig
    lig_pts = np.stack([v[0] for v in lig_obs.values()], axis=0)

    # 3. Map ligand onto exact CCD RDKit Mol for crisp bond orders & fragment highlighting
    ccd_cache = CCDCache(ccd_dir, index_db=ccd_index_db)
    ccd_mol = ccd_cache.get_mol(ligand_ccd, fetch_if_missing=fetch_if_missing)
    lig_mol: Optional[Chem.Mol] = None
    ligand_sdf: Optional[str] = None
    frag_sdf: Optional[str] = None
    frag_atom_idxs: set[int] = set()

    if ccd_mol is not None:
        mapped = _map_ccd_to_3d(ccd_mol, lig_obs, min_match_fraction=0.75)
        if mapped is not None:
            lig_mol = normalize_ligand_ph74(mapped)
            ligand_sdf = Chem.MolToMolBlock(lig_mol)
            frag_atom_idxs = _find_fragment_atom_indices(lig_mol, frag_smiles, target_pts)
            # Extract fragment-only SDF in EXACT real PDB coordinates (no dummy atoms, clean overlay!)
            if frag_atom_idxs:
                rw = Chem.RWMol(lig_mol)
                conf = lig_mol.GetConformer()
                coords_keep: list[tuple[float, float, float]] = []
                for idx in range(lig_mol.GetNumAtoms()):
                    if idx in frag_atom_idxs:
                        p = conf.GetAtomPosition(idx)
                        coords_keep.append((p.x, p.y, p.z))
                for idx in sorted(set(range(lig_mol.GetNumAtoms())) - frag_atom_idxs, reverse=True):
                    rw.RemoveAtom(idx)
                fmol = rw.GetMol()
                try:
                    Chem.SanitizeMol(fmol)
                except Exception:
                    pass
                fconf = Chem.Conformer(fmol.GetNumAtoms())
                for i, xyz in enumerate(coords_keep):
                    fconf.SetAtomPosition(i, xyz)
                fmol.RemoveAllConformers()
                fmol.AddConformer(fconf, assignId=True)
                frag_sdf = Chem.MolToMolBlock(fmol)

    # Fallback to PDB block if CCD mapping unavailable
    ligand_pdb = _residue_to_pdb_block(lig_chain, lig_res)

    # 4. Collect surrounding pocket residues (within pocket_radius of ligand, excluding target_res)
    pocket_items: list[tuple[str, gemmi.Residue]] = []
    for ch in model:
        for res in ch:
            rname = res.name.strip().upper()
            if rname not in AMINO_ACID_CHEM:
                continue
            if ch.name == target_chain_name and int(res.seqid.num) == int(res_seq):
                continue
            obs = _residue_heavy_atoms(res)
            if not obs:
                continue
            rpts = np.stack([v[0] for v in obs.values()], axis=0)
            if float(np.linalg.norm(rpts.mean(axis=0) - lig_pts.mean(axis=0))) > 14.0:
                continue
            dmin = float(np.linalg.norm(rpts[:, None, :] - lig_pts[None, :, :], axis=-1).min())
            if dmin <= pocket_radius:
                pocket_items.append((ch.name, res))

    # 5. Compute exact dashed interaction lines
    dashes = _compute_interaction_lines(
        res_name=target_res.name.strip().upper(),
        res_atoms=target_coords,
        part=part,
        itype=itype,
        lig_mol=lig_mol,
        lig_obs_atoms=lig_obs,
        frag_atom_idxs=frag_atom_idxs,
    )

    # Center of view: midpoint between target residue and interacting fragment
    if dashes:
        mid = 0.5 * (np.array(dashes[0]["start"]) + np.array(dashes[0]["end"]))
    else:
        mid = 0.5 * (target_center + lig_pts.mean(axis=0))

    return {
        "pdb_id": pdb_u,
        "resolution": round(float(st.resolution), 2) if st.resolution and st.resolution > 0 else None,
        "chain_id": target_chain_name,
        "res_name": target_res.name.strip().upper(),
        "res_seq": int(res_seq),
        "ligand_ccd": ligand_ccd.upper(),
        "part": part,
        "interaction_type": itype,
        "target_residue_pdb": _residue_to_pdb_block(target_chain_name, target_res),
        "pocket_pdb": _residues_to_pdb_block(pocket_items) if pocket_items else "",
        "pocket_residue_count": len(pocket_items),
        "ligand_sdf": ligand_sdf,
        "ligand_pdb": ligand_pdb,
        "fragment_sdf": frag_sdf,
        "interactions": dashes,
        "focus_center": [round(float(mid[0]), 3), round(float(mid[1]), 3), round(float(mid[2]), 3)],
    }
