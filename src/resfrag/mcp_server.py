"""FastMCP Server exposing ResFrag Atlas as native AI Agent molecular design tools.

Start with:
    RESFRAG_DB_PATH=data/pilot/resfrag_pilot.sqlite resfrag-mcp
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp < 2.0
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from resfrag.query.engine import ResFragQueryEngine

mcp = _MCPServer(
    "resfrag-atlas",
    instructions=(
        "RCSB PDB Residue-Fragment Interaction Dictionary for structure-based molecular design. "
        "Use these tools to retrieve experimentally validated ligand fragments (with [*] exit vectors "
        "and 3D templates) enriched for specific amino acid residues and interaction types."
    ),
)

_ENGINE: Optional[ResFragQueryEngine] = None


def _default_db_path() -> Path:
    env_p = os.environ.get("RESFRAG_DB_PATH")
    if env_p:
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        Path("data/full/resfrag_full.sqlite"),
        repo_root / "data/full/resfrag_full.sqlite",
        Path("data/pilot/resfrag_pilot.sqlite"),
        repo_root / "data/pilot/resfrag_pilot.sqlite",
    ):
        if candidate.exists():
            return candidate
    return Path("data/full/resfrag_full.sqlite")


def _get_engine() -> ResFragQueryEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ResFragQueryEngine(_default_db_path())
    return _ENGINE


@mcp.tool()
def lookup_residue_fragments(
    residue: str,
    part: str = "sidechain",
    interaction_types: Optional[list[str]] = None,
    frag_level: str = "building_block",
    sort_by: str = "balanced",
    exclude_cofactors: bool = True,
    exclude_pains: bool = True,
    mw_max: Optional[float] = 250.0,
    clogp_min: Optional[float] = None,
    clogp_max: Optional[float] = None,
    tpsa_max: Optional[float] = None,
    min_nr_clusters: int = 1,
    has_exit_vector: bool = True,
    top_k: int = 15,
) -> str:
    """Lookup ranked, PDB-validated fragments interacting with a target amino acid.

    Args:
        residue: 3-letter or 1-letter amino acid code (e.g. 'ASP', 'TYR', 'TRP', 'R').
        part: 'sidechain' (default), 'backbone_N', or 'backbone_O'.
        interaction_types: Optional filter list from ['HBD', 'HBA', 'SaltBridge_Pos',
            'SaltBridge_Neg', 'PiStacking_Parallel', 'PiStacking_TShaped',
            'CationPi_LigCation', 'CationPi_ResCation', 'HalogenBond', 'SulfurPi', 'Hydrophobic'].
        frag_level: 'building_block' (default, BRICS/ring fragments with [*] exit vectors),
            'motif' (minimal interacting functional group), or 'ring_core'.
        sort_by: 'balanced' (default, balances non-redundant support & specificity), 'pmi', 'enrichment', or 'frequency'.
        exclude_cofactors: Exclude endogenous cofactor-derived fragments (ATP/NAD/HEM) by default.
        exclude_pains: Exclude PAINS alert fragments by default.
        mw_max: Optional maximum fragment molecular weight.
        clogp_min: Optional minimum cLogP.
        clogp_max: Optional maximum cLogP.
        tpsa_max: Optional maximum TPSA.
        min_nr_clusters: Minimum distinct 30%-sequence protein clusters supporting this fragment.
        has_exit_vector: Require at least one [*] synthetic attachment point.
        top_k: Maximum number of ranked fragments to return.
    """
    rows = _get_engine().lookup_residue_fragments(
        residue=residue,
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
    )
    return json.dumps(rows, indent=2)


@mcp.tool()
def find_interaction_bioisosteres(
    query_smiles: str,
    residue: str,
    part: str = "sidechain",
    interaction_type: Optional[str] = None,
    max_tanimoto: float = 0.45,
    mw_max: Optional[float] = None,
    clogp_min: Optional[float] = None,
    clogp_max: Optional[float] = None,
    tpsa_max: Optional[float] = None,
    top_k: int = 12,
) -> str:
    """Find structurally distinct, PDB-validated bioisosteric replacements for a fragment at a residue.

    Use this to swap a problematic motif (e.g. poor permeability, metabolic soft spot, IP clash)
    while retaining an experimentally proven binding interaction with the target amino acid.
    """
    result = _get_engine().find_interaction_bioisosteres(
        query_smiles=query_smiles,
        residue=residue,
        part=part,
        interaction_type=interaction_type,
        max_tanimoto=max_tanimoto,
        mw_max=mw_max,
        clogp_min=clogp_min,
        clogp_max=clogp_max,
        tpsa_max=tpsa_max,
        top_k=top_k,
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def suggest_fragments_for_pocket(
    hotspots: list[dict[str, Any]],
    top_k_per_hotspot: int = 8,
    mw_max: Optional[float] = 250.0,
) -> str:
    """Suggest ranked anchor fragments for a binding pocket defined by hotspot amino acids.

    Args:
        hotspots: List of dicts like [{"label": "ASP113", "residue": "ASP", "part": "sidechain",
            "interaction_types": ["SaltBridge_Pos", "HBD"]}, {"label": "TRP313", "residue": "TRP"}].
        top_k_per_hotspot: Candidates to return per hotspot residue.
        mw_max: Maximum fragment molecular weight.
    """
    result = _get_engine().suggest_fragments_for_pocket(
        hotspots=hotspots,
        top_k_per_hotspot=top_k_per_hotspot,
        mw_max=mw_max,
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def get_3d_interaction_exemplars(
    residue: str,
    frag_id: str,
    part: str = "sidechain",
    interaction_type: Optional[str] = None,
    top_k: int = 3,
) -> str:
    """Return best-resolution PDB exemplars and canonical local-frame 3D MolBlocks for placement."""
    rows = _get_engine().get_3d_exemplars(
        residue=residue,
        frag_id=frag_id,
        part=part,
        interaction_type=interaction_type,
        top_k=top_k,
    )
    return json.dumps(rows, indent=2)


@mcp.tool()
def explain_fragment_preference(
    smiles: str,
    frag_level: Optional[str] = None,
    top_k: int = 12,
) -> str:
    """Reverse lookup: show which amino acids and interaction modes most prefer a fragment in PDB."""
    result = _get_engine().explain_fragment_preference(
        smiles=smiles,
        frag_level=frag_level,
        top_k=top_k,
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def lookup_residue_pair_fragments(
    res1: str,
    res2: str,
    part1: Optional[str] = None,
    part2: Optional[str] = None,
    itype1: Optional[str] = None,
    itype2: Optional[str] = None,
    mw_max: Optional[float] = 280.0,
    min_nr_clusters: int = 1,
    top_k: int = 12,
) -> str:
    """Lookup single building-block fragments proven in PDB to bridge two residues simultaneously.

    Ideal for two-point pharmacophore anchors such as kinase hinges (backbone_O + backbone_N),
    or adjacent polar/aromatic pairs (e.g. ASP + TYR, ARG + PHE, HIS + ASP).
    """
    rows = _get_engine().lookup_residue_pair_fragments(
        res1=res1,
        res2=res2,
        part1=part1,
        part2=part2,
        itype1=itype1,
        itype2=itype2,
        mw_max=mw_max,
        min_nr_clusters=min_nr_clusters,
        top_k=top_k,
    )
    return json.dumps(rows, indent=2)


@mcp.tool()
def analyze_pocket_3d(
    pdb_id: Optional[str] = None,
    structure_path: Optional[str] = None,
    ligand_ccd: Optional[str] = None,
    center: Optional[list[float]] = None,
    hotspot_residues: Optional[list[str]] = None,
    pocket_radius: float = 6.5,
    max_total_placed: int = 25,
    min_nr_clusters: int = 3,
    mw_max: float = 240.0,
    medchem_clean: bool = True,
    output_sdf_path: Optional[str] = None,
) -> str:
    """Analyze a target protein binding pocket and project clash-free 3D PDB-validated fragments into it.

    Provide either a 4-letter RCSB `pdb_id` (auto-fetched & cached) or a local `structure_path` (.pdb/.cif),
    plus a pocket definition via `ligand_ccd` (reference ligand stripped for seeding), `center=[x,y,z]`,
    or `hotspot_residues=['A:189', 'A:215']`. Optionally writes a multi-molecule 3D `.sdf` file to
    `output_sdf_path` with all fragments positioned directly in the target pocket coordinate frame.
    """
    from resfrag.pocket.analyzer import analyze_and_seed_pocket

    db_p = _default_db_path()
    center_tup = (float(center[0]), float(center[1]), float(center[2])) if center and len(center) == 3 else None
    result = analyze_and_seed_pocket(
        db_path=db_p,
        structure_path=structure_path,
        pdb_id=pdb_id,
        ligand_ccd=ligand_ccd,
        center=center_tup,
        pocket_radius=pocket_radius,
        hotspot_residues=hotspot_residues,
        max_total_placed=max_total_placed,
        min_nr_clusters=min_nr_clusters,
        mw_max=mw_max,
        medchem_clean=medchem_clean,
        mmcif_cache_dir=db_p.parent / "mmcif",
        output_sdf_path=output_sdf_path,
    )
    compact = {
        "target_name": result["target_name"],
        "pocket_center": result["pocket_center"],
        "reference_ligand": result["reference_ligand"],
        "hotspots": result["hotspots"],
        "placed_count": result["placed_count"],
        "output_sdf_path": output_sdf_path,
        "placed_fragments": [
            {k: v for k, v in pf.items() if k != "mol_block"}
            for pf in result["placed_fragments"]
        ],
    }
    return json.dumps(compact, indent=2)


@mcp.tool()
def match_exit_vector(
    core_exit_xyz: list[float],
    anchor_residue: str,
    pdb_id: Optional[str] = None,
    structure_path: Optional[str] = None,
    core_dir_xyz: Optional[list[float]] = None,
    max_link_dist: float = 3.2,
    min_nr_clusters: int = 3,
    mw_max: float = 240.0,
    medchem_clean: bool = True,
    top_k: int = 12,
    output_sdf_path: Optional[str] = None,
) -> str:
    """Structure-based Fragment Growing: find fragments at `anchor_residue` whose 3D [*] exit vector aligns with `core_exit_xyz`.

    Args:
        core_exit_xyz: [x, y, z] 3D coordinate of the growth attachment atom on the existing lead core.
        anchor_residue: Target hotspot residue in 'CHAIN:RESSEQ' format (e.g. 'A:189').
        pdb_id: Optional 4-letter RCSB PDB ID (auto-fetched & cached).
        structure_path: Optional local .pdb/.cif path.
        core_dir_xyz: Optional [dx, dy, dz] unit growth direction vector from the lead core.
        max_link_dist: Maximum allowed distance (Å) between fragment [*] dummy atom and `core_exit_xyz`.
    """
    from resfrag.pocket.analyzer import match_exit_vector_3d

    db_p = _default_db_path()
    c_xyz = (float(core_exit_xyz[0]), float(core_exit_xyz[1]), float(core_exit_xyz[2]))
    d_xyz = (float(core_dir_xyz[0]), float(core_dir_xyz[1]), float(core_dir_xyz[2])) if core_dir_xyz and len(core_dir_xyz) == 3 else None
    result = match_exit_vector_3d(
        db_path=db_p,
        core_exit_xyz=c_xyz,
        anchor_residue=anchor_residue,
        structure_path=structure_path,
        pdb_id=pdb_id,
        core_dir_xyz=d_xyz,
        max_link_dist=max_link_dist,
        min_nr_clusters=min_nr_clusters,
        mw_max=mw_max,
        medchem_clean=medchem_clean,
        top_k=top_k,
        mmcif_cache_dir=db_p.parent / "mmcif",
        output_sdf_path=output_sdf_path,
    )
    return json.dumps(result, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
