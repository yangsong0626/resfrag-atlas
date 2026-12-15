"""Extract real PDB 3D interaction scenes (single or dual target residues + ligand + pocket + dashes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import gemmi
import httpx
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdqueries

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


def _safe_pdb_resname(name: str) -> str:
    """PDB format restricts residue names to 3 chars; truncate 5-char extended CCD codes safely."""
    s = (name or "LIG").strip().upper()
    return s[:3] if len(s) > 3 else (s or "LIG")


def _safe_pdb_seqnum(num: int) -> int:
    """Clamp sequence numbers into classic 4-column PDB range [-999, 9999]."""
    return max(-999, min(9999, int(num)))


def _safe_mol_to_molblock(mol: Chem.Mol) -> Optional[str]:
    """Serialize RDKit Mol with 3D conformer to SDF MolBlock without failing on cleaved heterocycles."""
    try:
        return Chem.MolToMolBlock(mol, kekulize=True)
    except Exception:
        try:
            return Chem.MolToMolBlock(mol, kekulize=False)
        except Exception:
            return None


def _residue_to_pdb_block(chain_name: str, res: gemmi.Residue) -> str:
    """Serialize a single gemmi Residue (primary altloc heavy atoms) to a minimal PDB block."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain(_safe_pdb_chain(chain_name, "A"))
    new_res = gemmi.Residue()
    new_res.name = _safe_pdb_resname(res.name)
    new_res.seqid = gemmi.SeqId(_safe_pdb_seqnum(res.seqid.num), " ")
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
    used_seq_per_chain: dict[str, set[int]] = {}
    for idx_item, (ch_name, res) in enumerate(items, start=1):
        if ch_name not in chain_map:
            pdb_ch = _safe_pdb_chain(ch_name, alphabet[len(chain_map) % len(alphabet)])
            if pdb_ch in chains:
                pdb_ch = alphabet[len(chains) % len(alphabet)]
            chain_map[ch_name] = pdb_ch
        key = chain_map[ch_name]
        if key not in chains:
            chains[key] = gemmi.Chain(key)
            used_seq_per_chain[key] = set()
        new_res = gemmi.Residue()
        new_res.name = _safe_pdb_resname(res.name)
        snum = _safe_pdb_seqnum(res.seqid.num)
        if snum in used_seq_per_chain[key]:
            snum = _safe_pdb_seqnum(9000 + idx_item)
        used_seq_per_chain[key].add(snum)
        new_res.seqid = gemmi.SeqId(snum, " ")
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
    if not frag_smiles:
        return set(range(lig_mol.GetNumAtoms()))
    frag_q = Chem.MolFromSmiles(frag_smiles)
    if frag_q is None:
        return set(range(lig_mol.GetNumAtoms()))

    matches = lig_mol.GetSubstructMatches(frag_q)
    if not matches:
        # Fallback: element-only connectivity query (handles cleaved [nH] -> n-R and [NH3+] -> [NH2+]-R)
        qrw = Chem.RWMol()
        for atom in frag_q.GetAtoms():
            qa = rdqueries.AtomNumEqualsQueryAtom(atom.GetAtomicNum())
            qrw.AddAtom(qa)
        for bond in frag_q.GetBonds():
            qrw.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.UNSPECIFIED)
        matches = lig_mol.GetSubstructMatches(qrw.GetMol())

    if not matches:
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
    if not res_anchors:
        res_anchors = list(res_atoms.items())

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
            for idx in sorted(frag_atom_idxs):
                p = conf.GetAtomPosition(idx)
                lig_anchors.append((lig_mol.GetAtomWithIdx(idx).GetSymbol(), np.array([p.x, p.y, p.z], dtype=np.float64)))

    if not lig_anchors:
        lig_anchors = [(k, v[0]) for k, v in lig_obs_atoms.items()]

    cutoff = 6.2 if "Pi" in itype else (4.9 if "SaltBridge" in itype else 4.5)
    pairs: list[tuple[float, str, np.ndarray, str, np.ndarray]] = []
    for r_lbl, rp in res_anchors:
        for l_lbl, lp in lig_anchors:
            d = float(np.linalg.norm(rp - lp))
            pairs.append((d, r_lbl, rp, l_lbl, lp))
    pairs.sort(key=lambda x: x[0])

    # Keep closest contact(s) within cutoff, or guarantee at least the single closest contact
    in_cutoff = [p for p in pairs if p[0] <= cutoff]
    if not in_cutoff and pairs:
        in_cutoff = [pairs[0]]

    max_lines = 2 if itype in ("SaltBridge_Pos", "SaltBridge_Neg", "HBD", "HBA") else 1
    chosen: list[dict[str, Any]] = []
    used_r: set[str] = set()
    color = _INTERACTION_COLORS.get(itype, "#facc15")
    for d, r_lbl, rp, l_lbl, lp in in_cutoff:
        if len(chosen) >= max_lines:
            break
        if len(chosen) > 0 and r_lbl in used_r and d > in_cutoff[0][0] + 0.5:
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


def _find_closest_residue_of_type(
    model: gemmi.Model,
    res_type: str,
    ref_pts: np.ndarray,
    exclude_key: Optional[tuple[str, int]] = None,
) -> Optional[tuple[str, gemmi.Residue, dict[str, tuple[np.ndarray, float]]]]:
    best: Optional[tuple[float, str, gemmi.Residue, dict[str, tuple[np.ndarray, float]]]] = None
    rt = res_type.strip().upper()
    for ch in model:
        for res in ch:
            if res.name.strip().upper() != rt:
                continue
            if exclude_key and (ch.name, int(res.seqid.num)) == exclude_key:
                continue
            obs = _residue_heavy_atoms(res)
            if not obs:
                continue
            rpts = np.stack([v[0] for v in obs.values()], axis=0)
            d = float(np.linalg.norm(rpts[:, None, :] - ref_pts[None, :, :], axis=-1).min())
            if best is None or d < best[0]:
                best = (d, ch.name, res, obs)
    if best is None:
        return None
    return best[1], best[2], best[3]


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
    res_name_hint: Optional[str] = None,
    res2: Optional[str] = None,
    part2: Optional[str] = None,
    itype2: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Extract real crystal coordinates for target residue(s), ligand, highlighted fragment, pocket, and dashes."""
    pdb_u = pdb_id.strip().upper()
    if not pdb_u:
        return None
    cif_path = mmcif_dir / f"{pdb_u}.cif.gz"
    if not cif_path.exists():
        alt_cif = mmcif_dir / f"{pdb_u}.cif"
        if alt_cif.exists():
            cif_path = alt_cif
        elif fetch_if_missing:
            try:
                mmcif_dir.mkdir(parents=True, exist_ok=True)
                url = RCSB_MMCIF_URL.format(pdb_id=pdb_u)
                with httpx.Client(timeout=35.0, follow_redirects=True) as client:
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

    # 1. Locate target residue (by exact chain+res_seq if provided, or by res_name_hint closest to ligand)
    target_res: Optional[gemmi.Residue] = None
    target_chain_name = chain_id
    if chain_id and res_seq != 0:
        for ch in model:
            if ch.name != chain_id:
                continue
            for res in ch:
                if int(res.seqid.num) == int(res_seq) and res.name.strip().upper() in AMINO_ACID_CHEM:
                    if not res_name_hint or res.name.strip().upper() == res_name_hint.upper():
                        target_res = res
                        break
            if target_res is not None:
                break
        # Fallback if chain name differed
        if target_res is None:
            for ch in model:
                for res in ch:
                    if int(res.seqid.num) == int(res_seq) and (
                        not res_name_hint or res.name.strip().upper() == res_name_hint.upper()
                    ) and res.name.strip().upper() in AMINO_ACID_CHEM:
                        target_res = res
                        target_chain_name = ch.name
                        break
                if target_res is not None:
                    break

    # 2. Locate ligand copy (and resolve target_res if chain_id/res_seq wasn't specified, e.g. pair view)
    best_lig: Optional[tuple[float, str, gemmi.Residue, dict[str, tuple[np.ndarray, float]]]] = None
    if target_res is not None:
        target_atom_map = _residue_heavy_atoms(target_res)
        if not target_atom_map:
            return None
        target_pts = np.stack([v[0] for v in target_atom_map.values()], axis=0)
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
    elif res_name_hint:
        # Pair-bridge mode: find the ligand copy that has the closest (res1 + optional res2) contact!
        for ch in model:
            for res in ch:
                if res.name.strip().upper() != ligand_ccd.upper():
                    continue
                obs = _residue_heavy_atoms(res)
                if not obs:
                    continue
                lpts = np.stack([v[0] for v in obs.values()], axis=0)
                cand1 = _find_closest_residue_of_type(model, res_name_hint, lpts)
                if cand1 is None:
                    continue
                c1_pts = np.stack([v[0] for v in cand1[2].values()], axis=0)
                score = float(np.linalg.norm(lpts[:, None, :] - c1_pts[None, :, :], axis=-1).min())
                if res2:
                    cand2 = _find_closest_residue_of_type(
                        model, res2, lpts, exclude_key=(cand1[0], int(cand1[1].seqid.num))
                    )
                    if cand2 is not None:
                        c2_pts = np.stack([v[0] for v in cand2[2].values()], axis=0)
                        score += float(np.linalg.norm(lpts[:, None, :] - c2_pts[None, :, :], axis=-1).min())
                if best_lig is None or score < best_lig[0]:
                    best_lig = (score, ch.name, res, obs)
                    target_chain_name = cand1[0]
                    target_res = cand1[1]

    if best_lig is None or target_res is None:
        return None

    target_atom_map = _residue_heavy_atoms(target_res)
    if not target_atom_map:
        return None
    target_coords = {k: v[0] for k, v in target_atom_map.items()}
    target_pts = np.stack(list(target_coords.values()), axis=0)
    target_center = target_pts.mean(axis=0)
    actual_res_seq = int(target_res.seqid.num)

    _, lig_chain, lig_res, lig_obs = best_lig
    lig_pts = np.stack([v[0] for v in lig_obs.values()], axis=0)

    # Optional second bridging residue (for Dual-Residue Bridges!)
    second_res_info: Optional[dict[str, Any]] = None
    second_key: Optional[tuple[str, int]] = None
    if res2:
        cand2 = _find_closest_residue_of_type(
            model, res2, lig_pts, exclude_key=(target_chain_name, actual_res_seq)
        )
        if cand2 is not None:
            ch2, r2_obj, obs2 = cand2
            second_key = (ch2, int(r2_obj.seqid.num))
            second_res_info = {
                "chain_id": ch2,
                "res_name": r2_obj.name.strip().upper(),
                "res_seq": int(r2_obj.seqid.num),
                "pdb_block": _residue_to_pdb_block(ch2, r2_obj),
                "coords": {k: v[0] for k, v in obs2.items()},
            }

    # 3. Map ligand onto exact CCD RDKit Mol for crisp bond orders & fragment highlighting
    ccd_cache = CCDCache(ccd_dir, index_db=ccd_index_db)
    ccd_mol = ccd_cache.get_mol(ligand_ccd, fetch_if_missing=fetch_if_missing)
    lig_mol: Optional[Chem.Mol] = None
    ligand_sdf: Optional[str] = None
    frag_sdf: Optional[str] = None
    frag_atom_idxs: set[int] = set()

    if ccd_mol is not None:
        mapped = _map_ccd_to_3d(ccd_mol, lig_obs, min_match_fraction=0.65)
        if mapped is not None:
            lig_mol = normalize_ligand_ph74(mapped)
            ligand_sdf = _safe_mol_to_molblock(lig_mol)
            frag_atom_idxs = _find_fragment_atom_indices(lig_mol, frag_smiles, target_pts)
            if frag_atom_idxs:
                try:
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
                    fconf = Chem.Conformer(fmol.GetNumAtoms())
                    for i, xyz in enumerate(coords_keep):
                        fconf.SetAtomPosition(i, xyz)
                    fmol.RemoveAllConformers()
                    fmol.AddConformer(fconf, assignId=True)
                    frag_sdf = _safe_mol_to_molblock(fmol)
                except Exception:
                    frag_sdf = None

    ligand_pdb = _residue_to_pdb_block(lig_chain, lig_res)

    # 4. Collect surrounding pocket residues (excluding target residue 1 and optional target residue 2)
    pocket_items: list[tuple[str, gemmi.Residue]] = []
    for ch in model:
        for res in ch:
            rname = res.name.strip().upper()
            if rname not in AMINO_ACID_CHEM:
                continue
            rkey = (ch.name, int(res.seqid.num))
            if rkey == (target_chain_name, actual_res_seq) or (second_key and rkey == second_key):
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

    # 5. Compute exact dashed interaction lines for residue 1 (and residue 2 if pair bridge!)
    dashes = _compute_interaction_lines(
        res_name=target_res.name.strip().upper(),
        res_atoms=target_coords,
        part=part,
        itype=itype,
        lig_mol=lig_mol,
        lig_obs_atoms=lig_obs,
        frag_atom_idxs=frag_atom_idxs,
    )
    if second_res_info is not None:
        dashes2 = _compute_interaction_lines(
            res_name=second_res_info["res_name"],
            res_atoms=second_res_info["coords"],
            part=part2 or "sidechain",
            itype=itype2 or "HBD",
            lig_mol=lig_mol,
            lig_obs_atoms=lig_obs,
            frag_atom_idxs=frag_atom_idxs,
        )
        dashes.extend(dashes2)

    if dashes:
        mid = 0.5 * (np.array(dashes[0]["start"]) + np.array(dashes[0]["end"]))
    else:
        mid = 0.5 * (target_center + lig_pts.mean(axis=0))

    return {
        "pdb_id": pdb_u,
        "resolution": round(float(st.resolution), 2) if st.resolution and st.resolution > 0 else None,
        "chain_id": target_chain_name,
        "res_name": target_res.name.strip().upper(),
        "res_seq": actual_res_seq,
        "second_residue": {
            "chain_id": second_res_info["chain_id"],
            "res_name": second_res_info["res_name"],
            "res_seq": second_res_info["res_seq"],
            "pdb_block": second_res_info["pdb_block"],
        } if second_res_info is not None else None,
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
