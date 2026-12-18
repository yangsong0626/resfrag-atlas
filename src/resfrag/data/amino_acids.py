"""Chemistry & canonical 3D local-frame definitions for the 20 standard amino acids.

At physiological pH (~7.4), every heavy atom of the 20 standard amino acids has well-defined
interaction capabilities (H-bond donor/acceptor, formal charge, aromatic ring membership,
sulfur/chalcogen, hydrophobe). Defining this explicitly avoids fragile protein protonation
failures on messy PDB structures while preserving strict sidechain vs. backbone separation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ResidueChemistry:
    code3: str
    code1: str
    category: str  # acidic, basic, polar, aromatic, hydrophobic, special
    # Sidechain heavy-atom roles (backbone N/O/C/CA handled uniformly)
    hbd_atoms: tuple[str, ...] = ()
    hba_atoms: tuple[str, ...] = ()
    pos_atoms: tuple[str, ...] = ()
    neg_atoms: tuple[str, ...] = ()
    sulfur_atoms: tuple[str, ...] = ()
    hydrophobic_atoms: tuple[str, ...] = ()
    aromatic_rings: tuple[tuple[str, ...], ...] = ()
    # 3 anchor atoms (origin, x_atom, xy_atom) for canonical sidechain 3D local frame
    frame_atoms: tuple[str, str, str] = ("CA", "CB", "C")
    backbone_n_is_hbd: bool = True


BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})


AMINO_ACID_CHEM: dict[str, ResidueChemistry] = {
    "ALA": ResidueChemistry(
        code3="ALA", code1="A", category="hydrophobic",
        hydrophobic_atoms=("CB",),
        frame_atoms=("CA", "CB", "C"),
    ),
    "ARG": ResidueChemistry(
        code3="ARG", code1="R", category="basic",
        hbd_atoms=("NE", "NH1", "NH2"),
        pos_atoms=("CZ", "NE", "NH1", "NH2"),
        hydrophobic_atoms=("CB", "CG", "CD"),
        frame_atoms=("CZ", "NH1", "NH2"),
    ),
    "ASN": ResidueChemistry(
        code3="ASN", code1="N", category="polar",
        hbd_atoms=("ND2",),
        hba_atoms=("OD1",),
        hydrophobic_atoms=("CB",),
        frame_atoms=("CG", "OD1", "ND2"),
    ),
    "ASP": ResidueChemistry(
        code3="ASP", code1="D", category="acidic",
        hba_atoms=("OD1", "OD2"),
        neg_atoms=("CG", "OD1", "OD2"),
        hydrophobic_atoms=("CB",),
        frame_atoms=("CG", "OD1", "OD2"),
    ),
    "CYS": ResidueChemistry(
        code3="CYS", code1="C", category="special",
        hbd_atoms=("SG",),
        hba_atoms=("SG",),
        sulfur_atoms=("SG",),
        hydrophobic_atoms=("CB",),
        frame_atoms=("SG", "CB", "CA"),
    ),
    "GLN": ResidueChemistry(
        code3="GLN", code1="Q", category="polar",
        hbd_atoms=("NE2",),
        hba_atoms=("OE1",),
        hydrophobic_atoms=("CB", "CG"),
        frame_atoms=("CD", "OE1", "NE2"),
    ),
    "GLU": ResidueChemistry(
        code3="GLU", code1="E", category="acidic",
        hba_atoms=("OE1", "OE2"),
        neg_atoms=("CD", "OE1", "OE2"),
        hydrophobic_atoms=("CB", "CG"),
        frame_atoms=("CD", "OE1", "OE2"),
    ),
    "GLY": ResidueChemistry(
        code3="GLY", code1="G", category="special",
        frame_atoms=("CA", "C", "N"),
    ),
    "HIS": ResidueChemistry(
        code3="HIS", code1="H", category="aromatic",
        # Both tautomers (HID/HIE) and partially protonated HIP can occur at pH 7.4
        hbd_atoms=("ND1", "NE2"),
        hba_atoms=("ND1", "NE2"),
        pos_atoms=("ND1", "NE2", "CE1"),
        hydrophobic_atoms=("CB",),
        aromatic_rings=(("CG", "ND1", "CE1", "NE2", "CD2"),),
        frame_atoms=("CG", "ND1", "CD2"),
    ),
    "ILE": ResidueChemistry(
        code3="ILE", code1="I", category="hydrophobic",
        hydrophobic_atoms=("CB", "CG1", "CG2", "CD1"),
        frame_atoms=("CB", "CG1", "CG2"),
    ),
    "LEU": ResidueChemistry(
        code3="LEU", code1="L", category="hydrophobic",
        hydrophobic_atoms=("CB", "CG", "CD1", "CD2"),
        frame_atoms=("CG", "CD1", "CD2"),
    ),
    "LYS": ResidueChemistry(
        code3="LYS", code1="K", category="basic",
        hbd_atoms=("NZ",),
        pos_atoms=("NZ",),
        hydrophobic_atoms=("CB", "CG", "CD", "CE"),
        frame_atoms=("NZ", "CE", "CD"),
    ),
    "MET": ResidueChemistry(
        code3="MET", code1="M", category="hydrophobic",
        hba_atoms=("SD",),
        sulfur_atoms=("SD",),
        hydrophobic_atoms=("CB", "CG", "CE"),
        frame_atoms=("SD", "CE", "CG"),
    ),
    "PHE": ResidueChemistry(
        code3="PHE", code1="F", category="aromatic",
        hydrophobic_atoms=("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
        aromatic_rings=(("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
        frame_atoms=("CG", "CD1", "CD2"),
    ),
    "PRO": ResidueChemistry(
        code3="PRO", code1="P", category="special",
        hydrophobic_atoms=("CB", "CG", "CD"),
        frame_atoms=("CG", "CB", "CD"),
        backbone_n_is_hbd=False,
    ),
    "SER": ResidueChemistry(
        code3="SER", code1="S", category="polar",
        hbd_atoms=("OG",),
        hba_atoms=("OG",),
        hydrophobic_atoms=("CB",),
        frame_atoms=("OG", "CB", "CA"),
    ),
    "THR": ResidueChemistry(
        code3="THR", code1="T", category="polar",
        hbd_atoms=("OG1",),
        hba_atoms=("OG1",),
        hydrophobic_atoms=("CB", "CG2"),
        frame_atoms=("CB", "OG1", "CG2"),
    ),
    "TRP": ResidueChemistry(
        code3="TRP", code1="W", category="aromatic",
        hbd_atoms=("NE1",),
        hydrophobic_atoms=("CB", "CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
        aromatic_rings=(
            ("CG", "CD1", "NE1", "CE2", "CD2"),
            ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"),
        ),
        frame_atoms=("CD2", "CE2", "CG"),
    ),
    "TYR": ResidueChemistry(
        code3="TYR", code1="Y", category="aromatic",
        hbd_atoms=("OH",),
        hba_atoms=("OH",),
        hydrophobic_atoms=("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
        aromatic_rings=(("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
        frame_atoms=("CZ", "OH", "CE1"),
    ),
    "VAL": ResidueChemistry(
        code3="VAL", code1="V", category="hydrophobic",
        hydrophobic_atoms=("CB", "CG1", "CG2"),
        frame_atoms=("CB", "CG1", "CG2"),
    ),
}

STANDARD_20_AAS: tuple[str, ...] = tuple(sorted(AMINO_ACID_CHEM.keys()))
CATALYTIC_METALS: tuple[str, ...] = ("ZN", "MG", "FE", "MN", "CU")
CODE1_TO_CODE3: dict[str, str] = {v.code1: k for k, v in AMINO_ACID_CHEM.items()}


def normalize_residue_name(name: str) -> str:
    """Normalize 1-letter/3-letter residue code, BACKBONE/BB, or catalytic metal code to uppercase."""
    s = name.strip().upper()
    if s in ("BACKBONE", "BB"):
        return "BACKBONE"
    if s in AMINO_ACID_CHEM or s in CATALYTIC_METALS:
        return s
    if s in CODE1_TO_CODE3:
        return CODE1_TO_CODE3[s]
    raise ValueError(
        f"Unsupported residue/metal '{name}'. Expected one of {STANDARD_20_AAS + CATALYTIC_METALS + ('BACKBONE',)} or 1-letter AA code."
    )
