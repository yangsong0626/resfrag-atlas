"""End-to-end AI Agent Molecular Design Evaluation Benchmark for ResFrag Atlas.

Exercises the full structure-based design loop an AI Agent performs with ResFrag Atlas:
  1. Pocket-guided anchor selection (ASP + TRP / TYR subpockets)
  2. Exit-vector-guided RDKit fragment assembly (connecting [*] anchors via linkers)
  3. Interaction-preserving bioisostere replacement (swapping carboxylate @ ARG)
  4. Dual-residue bridging motif discovery (single fragment engaging two residues)
  5. 3D canonical local-frame template validation
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdMolDescriptors

from resfrag.query.engine import ResFragQueryEngine

_PAINS_P = FilterCatalog.FilterCatalogParams()
_PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS = FilterCatalog.FilterCatalog(_PAINS_P)


def connect_fragments_via_exit_vector(
    frag1_attach: str,
    frag2_attach: str,
    linker_smiles: str = "[*]C(=O)N[*]",
) -> Optional[str]:
    """Assemble two [*]-labeled building blocks across a bifunctional linker using RDKit."""
    m1 = Chem.MolFromSmiles(frag1_attach)
    m2 = Chem.MolFromSmiles(frag2_attach)
    lk = Chem.MolFromSmiles(linker_smiles)
    if m1 is None or m2 is None or lk is None:
        return None

    def _join_two(mol_a: Chem.Mol, mol_b: Chem.Mol) -> Optional[Chem.Mol]:
        combo = Chem.CombineMols(mol_a, mol_b)
        rw = Chem.RWMol(combo)
        offset = mol_a.GetNumAtoms()
        d1 = next((a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() == 0), None)
        d2 = next((a.GetIdx() + offset for a in mol_b.GetAtoms() if a.GetAtomicNum() == 0), None)
        if d1 is None or d2 is None:
            return None
        n1_list = list(rw.GetAtomWithIdx(d1).GetNeighbors())
        n2_list = list(rw.GetAtomWithIdx(d2).GetNeighbors())
        if not n1_list or not n2_list:
            return None
        a1, a2 = n1_list[0].GetIdx(), n2_list[0].GetIdx()
        rw.AddBond(a1, a2, Chem.BondType.SINGLE)
        for idx in sorted([d1, d2], reverse=True):
            rw.RemoveAtom(idx)
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
            return out
        except Exception:
            return None

    step1 = _join_two(m1, lk)
    if step1 is None:
        return None
    step2 = _join_two(step1, m2)
    if step2 is None:
        return None
    # Cap any remaining [*] exit vectors with H
    rw = Chem.RWMol(step2)
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(1)
            atom.SetIsotope(0)
    try:
        final = Chem.RemoveHs(rw.GetMol())
        Chem.SanitizeMol(final)
        return Chem.MolToSmiles(final, canonical=True)
    except Exception:
        return None


def run_benchmark(db_path: Path) -> None:
    eng = ResFragQueryEngine(db_path)
    ov = eng.get_overview()
    print("=" * 72)
    print(f"ResFrag Atlas Agent Benchmark | DB: {db_path}")
    print(
        f"Coverage: {ov['metadata'].get('unique_pdbs')} PDBs | "
        f"{ov['metadata'].get('unique_clusters')} 30%-Clusters | "
        f"{ov['metadata'].get('unique_fragments')} Fragments | "
        f"{ov['metadata'].get('pair_buckets', 0)} Dual-Residue Bridges"
    )
    print("=" * 72)

    # Task 1: Pocket-guided assembly (ASP189 S1 anchor + TYR/TRP aromatic subpocket)
    print("\n[Task 1] Pocket-Guided De Novo Assembly (ASP189 + TYR228 via Amide/Methylene Linkers)")
    asp_frags = eng.lookup_residue_fragments(
        "ASP", part="sidechain", interaction_types=["SaltBridge_Pos", "HBD"],
        has_exit_vector=True, mw_max=180, min_nr_clusters=2, top_k=4,
    )
    tyr_frags = eng.lookup_residue_fragments(
        "TYR", part="sidechain", interaction_types=["PiStacking_Parallel", "PiStacking_TShaped", "Hydrophobic"],
        has_exit_vector=True, mw_max=180, min_nr_clusters=2, top_k=4,
    )
    assembled = []
    for af in asp_frags[:3]:
        for tf in tyr_frags[:3]:
            for linker in ("[*]CC[*]", "[*]C(=O)N[*]"):
                smi = connect_fragments_via_exit_vector(af["attachment_smiles"], tf["attachment_smiles"], linker)
                if smi:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        assembled.append({
                            "smiles": smi,
                            "asp_anchor": af["attachment_smiles"],
                            "tyr_anchor": tf["attachment_smiles"],
                            "mw": round(Descriptors.MolWt(mol), 1),
                            "clogp": round(Descriptors.MolLogP(mol), 2),
                            "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 1),
                            "qed": round(QED.qed(mol), 3),
                            "pains": _PAINS.HasMatch(mol),
                        })
    assembled.sort(key=lambda x: x["qed"], reverse=True)
    valid_ro5 = [
        x for x in assembled if x["mw"] <= 500 and x["clogp"] <= 5.0 and not x["pains"]
    ]
    print(f"  Generated {len(assembled)} valid assembled hybrids ({len(valid_ro5)} Ro5+PAINS-clean)")
    for item in valid_ro5[:5]:
        print(
            f"    QED={item['qed']:.3f} | MW={item['mw']:5.1f} | cLogP={item['clogp']:+5.2f} | "
            f"TPSA={item['tpsa']:5.1f} | {item['smiles']}"
        )

    # Task 2: Bioisostere replacement
    print("\n[Task 2] Interaction-Preserving Bioisostere Swap (Benzoate @ ARG SaltBridge_Neg)")
    iso = eng.find_interaction_bioisosteres(
        "O=C([O-])c1ccccc1", residue="ARG", interaction_type="SaltBridge_Neg",
        max_tanimoto=0.45, min_nr_clusters=2, top_k=5,
    )
    for r in iso["replacements"]:
        print(
            f"    {r['attachment_smiles']:35s} | sim={r['tanimoto_to_query']:.2f} | "
            f"cl={r['nr_count']:2d} | PMI={r['pmi_score']:+.2f} | TPSA={r['tpsa']:.0f}"
        )

    # Task 3: Dual-residue bridging discovery
    print("\n[Task 3] Dual-Residue Bridging Fragment Discovery")
    for r1, r2 in [("ARG", "TYR"), ("ASP", "TYR"), ("HIS", "TYR"), ("LEU", "PHE")]:
        bridges = eng.lookup_residue_pair_fragments(r1, r2, min_nr_clusters=1, top_k=3)
        if bridges:
            top_b = bridges[0]
            print(
                f"    {r1} + {r2} -> {top_b['attachment_smiles']} "
                f"[{top_b['res1']}({top_b['itype1']}) + {top_b['res2']}({top_b['itype2']}) | "
                f"cl={top_b['nr_count']} | {top_b['exemplar_pdb']}:{top_b['exemplar_ccd']}]"
            )

    # Task 4: 3D Local-Frame Template Integrity
    print("\n[Task 4] 3D Canonical Local-Frame Template Verification")
    n_3d_ok = 0
    for af in asp_frags[:3]:
        exs = eng.get_3d_exemplars("ASP", af["frag_id"], top_k=2)
        if exs and exs[0]["canonical_3d_mol"]:
            m3d = Chem.MolFromMolBlock(exs[0]["canonical_3d_mol"])
            if m3d is not None and m3d.GetNumConformers() == 1:
                n_3d_ok += 1
    print(f"  Verified {n_3d_ok}/{min(3, len(asp_frags))} top ASP anchors have valid parseable 3D MolBlock templates.")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("data/pilot/resfrag_pilot.sqlite"))
    args = parser.parse_args()
    run_benchmark(args.db)
