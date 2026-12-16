---
name: resfrag-design
description: Structure-based fragment selection, bioisosteric replacement, and pocket-guided molecular design using the ResFrag Atlas RCSB PDB residue-fragment interaction database (MCP / CLI).
---

# ResFrag Atlas — Agent Molecular Design Workflow

Use this skill whenever designing, growing, or optimizing small molecules for a protein binding pocket where key interacting amino acid residues are known.

## Core Principles

1. **Always separate `sidechain` from `backbone_N` / `backbone_O`**:
   - Specify `part="sidechain"` for residue-specific recognition (e.g. `ASP` carboxylate, `TYR` phenol/ring, `TRP` indole, `MET` sulfur).
   - Specify `part="backbone_N"` (H-bond acceptor needed on ligand) or `part="backbone_O"` (H-bond donor needed on ligand) for hinge/backbone anchors.
2. **Prefer `sort_by="balanced"` or `sort_by="pmi"` over raw frequency**:
   - Raw frequency over-represents ubiquitous phenyl rings. `balanced` combines non-redundant 30% sequence-cluster support (`nr_count`) with Bayesian-smoothed PMI specificity (`pmi_score`).
3. **Preserve `[*]` exit vectors (`attachment_smiles`)**:
   - Use `frag_level="building_block"` with `has_exit_vector=True` when selecting fragments to attach to a core scaffold or link across subpockets.
   - Use `frag_level="motif"` when brainstorming minimal pharmacophore warheads/functional groups.
4. **Keep `exclude_cofactors=True` and `exclude_pains=True`** unless specifically designing nucleotide/cofactor mimetics.

## Standard Workflows

### 1. Pocket-Guided Fragment Selection
1. Identify 2–4 key hotspot residues in the target pocket (residue type, sidechain vs backbone, desired interaction).
2. For adjacent hotspots (e.g., kinase hinge `GLU_backbone_O + MET_backbone_N`, or `ASP + TYR` / `ARG + PHE`), first call `lookup_residue_pair_fragments(res1=..., res2=...)` to find single bifunctional fragments proven in PDB to bridge both residues simultaneously.
3. Call `suggest_fragments_for_pocket(hotspots=[...], mw_max=220)` (or `lookup_residue_fragments` per hotspot) for remaining subpockets.
4. Select 3–5 chemically diverse top candidates per subpocket with clean SA score (`<= 3.5`), appropriate cLogP/TPSA, and verified PDB support (`nr_count >= 3`).
5. Optionally call `get_3d_interaction_exemplars` to inspect canonical 3D interaction geometry and reference PDB codes.

### 2. Interaction-Preserving Bioisostere Replacement
1. Identify the liability fragment in the current lead (e.g., carboxylic acid hurting CNS permeability, amidine hurting oral bioavailability) and the key residue it binds.
2. Call `find_interaction_bioisosteres(query_smiles=..., residue=..., interaction_type=..., max_tanimoto=0.45, tpsa_max=..., clogp_min=...)`.
3. Cross-check top replacements with `explain_fragment_preference` to verify selectivity profile before enumerating analogs.

### 3. Direct 3D Pocket Seeding (Structure-Based Fragment Cloud)
1. When you have a target protein `.pdb`/`.cif` file or a 4-letter RCSB PDB ID, call `analyze_pocket_3d(pdb_id=..., ligand_ccd=..., medchem_clean=True, output_sdf_path="pocket_seeds.sdf")` (or pass `center=[x,y,z]` / `hotspot_residues=["A:189", ...]`).
2. The tool projects PDB-validated fragments via each hotspot's canonical local frame directly into the target pocket, filters out steric clashes, counts open `[*]` exit vectors, and exports an annotated 3D `.sdf` ready for docking, fragment linking, or visualization.
