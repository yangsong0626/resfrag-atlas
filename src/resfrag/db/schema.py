"""SQLite schema DDL for the ResFrag Atlas serving database."""

from __future__ import annotations

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fragments (
    frag_id           TEXT PRIMARY KEY,
    frag_level        TEXT NOT NULL,
    smiles            TEXT NOT NULL,
    attachment_smiles TEXT NOT NULL,
    n_exit_vectors    INTEGER NOT NULL,
    mw                REAL,
    heavy_atoms       INTEGER,
    clogp             REAL,
    tpsa              REAL,
    hbd               INTEGER,
    hba               INTEGER,
    rot_bonds         INTEGER,
    fsp3              REAL,
    qed               REAL,
    sa_score          REAL,
    pains_flag        INTEGER NOT NULL DEFAULT 0,
    is_cofactor_like  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS residue_fragment_stats (
    residue               TEXT NOT NULL,
    part                  TEXT NOT NULL,
    interaction_type      TEXT NOT NULL,
    frag_level            TEXT NOT NULL,
    frag_id               TEXT NOT NULL REFERENCES fragments(frag_id),
    best_attachment_smiles TEXT NOT NULL,
    contact_atom_idxs     TEXT,
    raw_count             INTEGER NOT NULL,
    nr_cluster_count      INTEGER NOT NULL,
    nr_druglike_clusters  INTEGER NOT NULL,
    unique_lig_count      INTEGER NOT NULL,
    freq_in_bucket        REAL NOT NULL,
    enrichment_ratio      REAL NOT NULL,
    pmi_score             REAL NOT NULL,
    balanced_score        REAL NOT NULL,
    fisher_pvalue         REAL,
    median_resolution     REAL,
    mean_distance         REAL,
    mean_angle            REAL,
    PRIMARY KEY (residue, part, interaction_type, frag_level, frag_id)
);

CREATE TABLE IF NOT EXISTS interaction_exemplars (
    exemplar_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    residue          TEXT NOT NULL,
    part             TEXT NOT NULL,
    interaction_type TEXT NOT NULL,
    frag_level       TEXT NOT NULL,
    frag_id          TEXT NOT NULL,
    pdb_id           TEXT NOT NULL,
    chain_id         TEXT NOT NULL,
    res_seq          INTEGER NOT NULL,
    cluster_id       INTEGER NOT NULL,
    ligand_ccd       TEXT NOT NULL,
    ligand_smiles    TEXT NOT NULL,
    is_cofactor      INTEGER NOT NULL DEFAULT 0,
    resolution       REAL,
    distance         REAL,
    angle            REAL,
    canonical_3d_mol TEXT
);

CREATE TABLE IF NOT EXISTS residue_pair_fragment_stats (
    res1                   TEXT NOT NULL,
    part1                  TEXT NOT NULL,
    itype1                 TEXT NOT NULL,
    res2                   TEXT NOT NULL,
    part2                  TEXT NOT NULL,
    itype2                 TEXT NOT NULL,
    frag_id                TEXT NOT NULL REFERENCES fragments(frag_id),
    best_attachment_smiles TEXT NOT NULL,
    raw_count              INTEGER NOT NULL,
    nr_cluster_count       INTEGER NOT NULL,
    nr_druglike_clusters   INTEGER NOT NULL,
    median_resolution      REAL,
    exemplar_pdb           TEXT,
    exemplar_ccd           TEXT,
    PRIMARY KEY (res1, part1, itype1, res2, part2, itype2, frag_id)
);

CREATE INDEX IF NOT EXISTS idx_stats_lookup
    ON residue_fragment_stats (residue, part, frag_level, interaction_type, balanced_score DESC);

CREATE INDEX IF NOT EXISTS idx_stats_frag
    ON residue_fragment_stats (frag_id, balanced_score DESC);

CREATE INDEX IF NOT EXISTS idx_pair_lookup
    ON residue_pair_fragment_stats (res1, res2, nr_druglike_clusters DESC);

CREATE INDEX IF NOT EXISTS idx_frag_smiles
    ON fragments (smiles, frag_level);

CREATE INDEX IF NOT EXISTS idx_exemplars_lookup
    ON interaction_exemplars (residue, part, frag_id, interaction_type, resolution ASC);
"""
