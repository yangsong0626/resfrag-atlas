"""Unit tests for ResFrag Atlas core chemistry, interactions, fragmentation, and querying."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from resfrag.config import ETLConfig
from resfrag.data.amino_acids import AMINO_ACID_CHEM, STANDARD_20_AAS, normalize_residue_name
from resfrag.data.artifacts import is_artifact_ccd, is_cofactor_ccd
from resfrag.etl.fragmentation import compute_fragment_properties, extract_anchored_fragments
from resfrag.etl.interactions import build_residue_local_frame, detect_interactions
from resfrag.etl.structure_prep import PreparedComplex, ProteinResidue3D, normalize_ligand_ph74


def test_amino_acid_definitions() -> None:
    assert len(STANDARD_20_AAS) == 20
    assert normalize_residue_name("d") == "ASP"
    assert normalize_residue_name("Trp") == "TRP"
    assert AMINO_ACID_CHEM["PRO"].backbone_n_is_hbd is False
    assert "OD1" in AMINO_ACID_CHEM["ASP"].neg_atoms


def test_artifact_and_cofactor_filters() -> None:
    assert is_artifact_ccd("GOL")
    assert is_artifact_ccd("SO4")
    assert is_artifact_ccd("HOH")
    assert not is_artifact_ccd("STI")
    assert is_cofactor_ccd("ATP")
    assert is_cofactor_ccd("NAD")
    assert not is_cofactor_ccd("BEN")


def test_ph74_normalization_preserves_conformer() -> None:
    mol = Chem.MolFromSmiles("NC(=N)c1ccc(C(=O)O)cc1")
    AllChem.EmbedMolecule(mol, randomSeed=42)
    norm = normalize_ligand_ph74(mol)
    assert norm.GetNumConformers() == 1
    charges = [a.GetFormalCharge() for a in norm.GetAtoms()]
    assert 1 in charges  # protonated amidine
    assert -1 in charges  # deprotonated carboxylate


def test_benzamidine_asp_salt_bridge_and_fragmentation() -> None:
    # Build synthetic benzamidine (classic trypsin Asp189 binder) at exact 3D coordinates
    mol = Chem.MolFromSmiles("NC(=N)c1ccccc1")
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol = normalize_ligand_ph74(mol)

    # Place an ASP sidechain ~2.9 A from the protonated amidine nitrogens
    conf = mol.GetConformer()
    n_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
    n0 = np.array(list(conf.GetAtomPosition(n_idxs[0])), dtype=np.float64)
    n1 = np.array(list(conf.GetAtomPosition(n_idxs[1])), dtype=np.float64)
    mid = 0.5 * (n0 + n1)
    # Direction away from ring center
    c_pos = np.mean([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], axis=0)
    axis = mid - c_pos
    axis = axis / np.linalg.norm(axis)

    od1 = n0 + axis * 2.85
    od2 = n1 + axis * 2.85
    cg = 0.5 * (od1 + od2) + axis * 1.25

    asp = ProteinResidue3D(
        chain_id="A",
        entity_id="1",
        res_name="ASP",
        res_seq=189,
        icode="",
        atoms={"CG": cg, "OD1": od1, "OD2": od2, "CA": cg + axis * 2.0},
    )
    cpx = PreparedComplex(
        pdb_id="TEST",
        resolution=1.5,
        chain_id="A",
        ligand_ccd="BEN",
        ligand_res_seq=301,
        is_cofactor=False,
        ligand_mol=mol,
        ligand_smiles=Chem.MolToSmiles(mol, canonical=True),
        nearby_residues=[asp],
    )

    inters = detect_interactions(cpx, ETLConfig())
    itypes = {i.interaction_type for i in inters}
    assert "SaltBridge_Pos" in itypes
    assert "HBD" in itypes

    origin, rot = build_residue_local_frame(asp)
    assert origin is not None and rot is not None

    sb = next(i for i in inters if i.interaction_type == "SaltBridge_Pos")
    frags = extract_anchored_fragments(
        mol, sb.ligand_atom_idxs, frame_origin=origin, frame_rot=rot, include_3d=True
    )
    levels = {f.frag_level for f in frags}
    assert "motif" in levels
    assert "building_block" in levels

    bb = next(f for f in frags if f.frag_level == "building_block")
    assert bb.canonical_3d_mol is not None
    props = compute_fragment_properties(bb.smiles)
    assert props is not None and props.mw > 40


def test_cleaved_heteroaromatic_nh_kekulizes_cleanly() -> None:
    # N-substituted indole (e.g., cut at the N-C bond) must yield valid kekulizable indole [nH]
    mol = Chem.MolFromSmiles("CCn1ccc2ccccc21")
    ring_atoms = tuple(a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic())
    frags = extract_anchored_fragments(mol, ring_atoms)
    assert frags
    for fr in frags:
        parsed = Chem.MolFromSmiles(fr.smiles)
        assert parsed is not None, f"Failed to parse/kekulize fragment SMILES: {fr.smiles}"
        props = compute_fragment_properties(fr.smiles)
        assert props is not None
        assert fr.ligand_atom_span != ""


def test_pilot_db_queries_and_web_api() -> None:
    from pathlib import Path
    from starlette.testclient import TestClient

    from resfrag.query.engine import ResFragQueryEngine
    from resfrag.web.app import create_app

    db = Path("data/pilot/resfrag_pilot.sqlite")
    if not db.exists():
        return

    eng = ResFragQueryEngine(db)
    ov = eng.get_overview()
    assert int(ov["metadata"]["unique_pdbs"]) > 0
    assert int(ov["metadata"].get("pair_buckets", 0)) > 0

    asp = eng.lookup_residue_fragments("ASP", min_nr_clusters=2, top_k=5)
    assert len(asp) > 0

    bb = eng.lookup_residue_fragments("BACKBONE", part="backbone", min_nr_clusters=1, top_k=5)
    assert len(bb) > 0
    assert all(r["part"] in ("backbone_N", "backbone_O") for r in bb)

    gly_all = eng.lookup_residue_fragments("GLY", part="all", min_nr_clusters=1, top_k=5)
    assert isinstance(gly_all, list)

    pairs = eng.lookup_residue_pair_fragments("ARG", "TYR", min_nr_clusters=1, top_k=5)
    assert isinstance(pairs, list)

    client = TestClient(create_app(db))
    assert client.get("/").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/lookup?residue=ASP&min_clusters=2&top=5").status_code == 200
    assert client.get("/api/pair?res1=ARG&res2=TYR&top=5").status_code == 200
    svg_resp = client.get("/api/svg?smiles=*C(=O)[O-]&contacts=1,2")
    assert svg_resp.status_code == 200
    assert "<svg" in svg_resp.text

    # Verify real PDB 3D complex endpoint for top ASP exemplar + multi-char mmCIF chain regression
    ex = asp[0]["exemplars"][0]
    c3d_resp = client.get(
        f"/api/complex3d?pdb_id={ex['pdb_id']}&chain_id={ex['chain_id']}&res_seq={ex['res_seq']}"
        f"&ligand_ccd={ex['ligand_ccd']}&frag_smiles={asp[0]['smiles']}&part=sidechain&itype={asp[0]['interaction_type']}"
    )
    assert c3d_resp.status_code == 200
    c3d = c3d_resp.json()
    assert "ATOM" in c3d["target_residue_pdb"]
    assert c3d["ligand_sdf"] is not None
    assert c3d["fragment_sdf"] is not None
    assert len(c3d["interactions"]) >= 1

    # Verify multi-character mmCIF chain IDs (e.g., 7AEY chain AAA) serialize cleanly to PDB blocks
    if Path("data/pilot/mmcif/7AEY.cif.gz").exists():
        r_multi = client.get(
            "/api/complex3d?pdb_id=7AEY&chain_id=AAA&res_seq=37&ligand_ccd=R8T"
            "&frag_smiles=O%3DC%5BO-%5D&part=sidechain&itype=SaltBridge_Neg"
        )
        assert r_multi.status_code == 200
        assert "ATOM" in r_multi.json()["target_residue_pdb"]

        # Verify POST /api/pocket-seed end-to-end on cached 7AEY structure
        pk_resp = client.post(
            "/api/pocket-seed",
            json={"pdb_id": "7AEY", "ligand_ccd": "R8T", "max_placed": 10, "medchem_clean": False},
        )
        assert pk_resp.status_code == 200
        pk_data = pk_resp.json()
        assert pk_data["target_name"] == "7AEY"
        assert len(pk_data["hotspots"]) >= 1
        assert pk_data["placed_count"] >= 1
        assert "$$$$" in pk_data["sdf_text"]

    # Verify SMILES Profiler, Bioisostere, and SDF Export endpoints
    ex_resp = client.get("/api/explain?smiles=c1ccccc1&top=5")
    assert ex_resp.status_code == 200
    assert ex_resp.json()["query_smiles"] == "c1ccccc1"

    iso_resp = client.get("/api/isostere?smiles=O%3DC(%5BO-%5D)c1ccccc1&residue=ARG&top=5")
    assert iso_resp.status_code == 200
    assert "replacements" in iso_resp.json()

    sdf_resp = client.get("/api/export-sdf?residue=ASP&min_clusters=2&top=5")
    assert sdf_resp.status_code == 200
    assert "$$$$" in sdf_resp.text


def test_v2_metal_water_and_covalent_detectors() -> None:
    from resfrag.etl.structure_prep import MetalIon3D

    # Build a sulfonamide ligand (carbonic anhydrase Zn binder) with 3D coordinates
    mol = Chem.MolFromSmiles("NS(=O)(=O)c1ccccc1")
    AllChem.EmbedMolecule(mol, randomSeed=11)
    conf = mol.GetConformer()
    n_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
    o_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    n_pt = np.array(list(conf.GetAtomPosition(n_idx)), dtype=np.float64)
    o_pt = np.array(list(conf.GetAtomPosition(o_idx)), dtype=np.float64)
    c_pt = np.array(list(conf.GetAtomPosition(c_idx)), dtype=np.float64)

    # 1. Place ZN 2.05 A from sulfonamide N -> MetalCoord
    zn = MetalIon3D(chain_id="A", metal_code="ZN", res_seq=301, coord=n_pt + np.array([2.05, 0.0, 0.0]))
    # 2. Place ordered water 2.8 A from O and 2.8 A from a THR OG1 -> WaterBridged
    water = o_pt + np.array([0.0, 2.8, 0.0])
    thr = ProteinResidue3D(
        chain_id="A", entity_id="1", res_name="THR", res_seq=199, icode="",
        atoms={"OG1": water + np.array([0.0, 2.8, 0.0]), "CB": water + np.array([1.2, 3.8, 0.0]), "CG2": water + np.array([-1.2, 3.8, 0.0])},
    )
    # 3. Place CYS SG 1.82 A from ligand carbon -> Covalent
    cys = ProteinResidue3D(
        chain_id="A", entity_id="1", res_name="CYS", res_seq=145, icode="",
        atoms={"SG": c_pt + np.array([0.0, 0.0, 1.82]), "CB": c_pt + np.array([0.0, 1.2, 3.0]), "CA": c_pt + np.array([1.2, 1.2, 3.8])},
    )

    cpx = PreparedComplex(
        pdb_id="V2T1", resolution=1.4, chain_id="A", ligand_ccd="SLF", ligand_res_seq=400,
        is_cofactor=False, ligand_mol=mol, ligand_smiles=Chem.MolToSmiles(mol),
        nearby_residues=[thr, cys], nearby_metals=[zn], nearby_waters=[water], is_covalent=True,
    )
    cfg = ETLConfig(include_metals=True, include_water_bridges=True, record_covalent=True)
    inters = detect_interactions(cpx, cfg)
    itypes = {(i.residue, i.interaction_type) for i in inters}
    assert ("ZN", "MetalCoord") in itypes
    assert ("THR", "WaterBridged") in itypes
    assert ("CYS", "Covalent") in itypes


def test_mcp_server_registers_all_8_tools() -> None:
    import resfrag.mcp_server as m

    tools = set(m.mcp._tool_manager._tools.keys())
    expected = {
        "lookup_residue_fragments",
        "find_interaction_bioisosteres",
        "suggest_fragments_for_pocket",
        "get_3d_interaction_exemplars",
        "explain_fragment_preference",
        "lookup_residue_pair_fragments",
        "analyze_pocket_3d",
        "match_exit_vector",
    }
    assert tools == expected




