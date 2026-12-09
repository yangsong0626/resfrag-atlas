"""Curated RCSB CCD lists for crystallization artifacts, solvents, buffers, glycans, and cofactors.

Inspired by BioLiP2, Binding MOAD, and PLINDER biological relevance curation.
"""

from __future__ import annotations

# Solvents, buffers, precipitants, cryoprotectants, common ions, detergents, and crystallization additives
CRYSTALLIZATION_ARTIFACTS: frozenset[str] = frozenset({
    # Water & common inorganic ions / salts
    "HOH", "DOD", "WAT", "SO4", "PO4", "PI", "2HP", "NO3", "CO3", "HCO", "BO3",
    "CL", "BR", "IOD", "F", "NA", "K", "LI", "RB", "CS", "MG", "CA", "ZN", "FE",
    "FE2", "MN", "CU", "CU1", "NI", "CO", "CD", "HG", "PT", "AU", "AG", "BA", "SR",
    "AL", "GA", "YB", "GD", "EU", "SM", "TB", "HO", "ER", "LU", "Y1", "PR", "LA",
    "CE", "ND", "OS", "IR", "RU", "RH", "PD", "PB", "TL", "SB", "SE", "XE", "KR",
    "AR", "NH4", "AZI", "SCN", "CN", "CYN", "OH", "O2", "OXY", "PER", "H2O", "S",
    "SO3", "S2O", "ARS", "CAC", "CAS", "VO4", "WO4", "MO4", "MOO", "BF4", "PF6",
    # Cryoprotectants, polyols, glycols, PEGs
    "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "2PE", "P6G", "PE4", "PE5", "PE8",
    "P33", "7PE", "PEU", "XPE", "C8E", "P4G", "12P", "15P", "PGO", "PGR", "PG0",
    "MPD", "MRD", "BU1", "BU2", "BU3", "PDO", "BTB", "EPE", "HEZ", "TLA", "TAR",
    "DTT", "DTU", "BME", "TCE", "SUC", "TRE", "SOR", "MTL", "XYL", "GLC", "BGC",
    "GAL", "GLA", "MAN", "BMA", "FUC", "FUL", "NAG", "NDG", "SIA", "SLB", "FRU",
    "RIB", "XYP", "ARA", "RAM", "LAT", "MAL", "CEL",
    # Organic solvents & small crystallization buffers / acids
    "DMS", "DMSO", "DMF", "ACN", "EOH", "MOH", "IPA", "IPR", "PRO", "ACT", "ACY",
    "FMT", "FOR", "ACE", "NH2", "NME", "URE", "GAI", "GUA", "IMD", "MES", "TRS",
    "HEP", "MOPS", "MPO", "PIP", "POP", "BIS", "ADA", "BES", "TES", "TAPS", "CAP",
    "CHS", "CIT", "FLC", "MLI", "MLT", "SIN", "SUC", "FUM", "OXA", "PYR", "LAC",
    "LMR", "TAR", "TFA", "TFE", "BEN", "TOL", "DIO", "THF", "CLF", "DCM", "CHX",
    "HEX", "OCT", "DEC", "UND", "DOD", "ETX", "PRO", "GLY", "ALA", "VAL", "LEU",
    "ILE", "MET", "PHE", "TRP", "SER", "THR", "ASN", "GLN", "TYR", "CYS", "ASP",
    "GLU", "LYS", "ARG", "HIS", "MSE", "PTR", "SEP", "TPO", "CSO", "KCX", "LLP",
    # Detergents & common lipids (crystallization membrane mimics)
    "BOG", "BNG", "NGZ", "LMT", "DDM", "DMU", "C10", "C12", "LDA", "LDAO", "SDS",
    "HTG", "OTG", "C8E", "DET", "OLC", "OLA", "OLB", "PLM", "MYR", "STE", "PAM",
    "SPM", "SPD", "PUT", "CAD", "N8E", "PE7", "P4C", "PC1", "PCW", "PEF", "LHG",
    "CDL", "CLR", "CHD", "DXC", "C14", "16A", "D10", "D12", "B3P", "CPS", "3PG",
    "2PG", "G3P", "E4P", "R5P", "UNL", "UNK", "UNX", "DUM",
})

# Endogenous biological cofactors & nucleotides (tagged separately so users/agents can filter them)
COFACTORS: frozenset[str] = frozenset({
    # Nucleotides & analogs
    "ATP", "ADP", "AMP", "ANP", "ACP", "APC", "AGS", "GTP", "GDP", "GMP", "GNP",
    "GCP", "GSP", "CTP", "CDP", "CMP", "UTP", "UDP", "UMP", "TTP", "TDP", "TMP",
    "DAT", "DGT", "DCT", "DTP", "CAMP", "CGMP", "PP", "POP", "PPI", "2GP", "3GP",
    # Nicotinamide & flavin cofactors
    "NAD", "NAI", "NAP", "NDP", "NAJ", "NDO", "FAD", "FMN", "FMA", "FDA", "RBF",
    # Heme & porphyrins
    "HEM", "HEC", "HEA", "HEB", "HEG", "HDD", "SRM", "F43", "CLA", "CHL", "BCL",
    "BPH", "COB", "B12", "CNC", "DHE", "VER",
    # CoA, SAM, pyridoxal, thiamine, folate, biotin, glutathione, quinones
    "COA", "ACO", "CA2", "CCA", "SCO", "SAM", "SAH", "SFG", "PLP", "PMP", "PXG",
    "TPP", "TDP", "THM", "BTN", "THF", "THG", "H4B", "BH4", "DHF", "FOL", "MTX",
    "GSH", "GSS", "GTX", "MGD", "MCD", "MCN", "UQ1", "UQ2", "U10", "PLQ", "MQ7",
    "SF4", "FES", "F3S", "F4S", "HEC", "ASC", "PQQ", "TPQ", "FAD",
})

# Standard polymer residues (never treated as small-molecule ligands)
STANDARD_POLYMER_RESIDUES: frozenset[str] = frozenset({
    # 20 standard amino acids
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # Common modified amino acids
    "MSE", "SEC", "PYL", "SEP", "TPO", "PTR", "CSO", "CSD", "CME", "OCS",
    "MLY", "M3L", "ALY", "KCX", "HYP", "PCA",
    # Standard DNA/RNA nucleotides
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI",
})


def is_artifact_ccd(ccd_id: str) -> bool:
    return ccd_id.upper() in CRYSTALLIZATION_ARTIFACTS or ccd_id.upper() in STANDARD_POLYMER_RESIDUES


def is_cofactor_ccd(ccd_id: str) -> bool:
    return ccd_id.upper() in COFACTORS
