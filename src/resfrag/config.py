"""Configuration models for ResFrag Atlas ETL and querying."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class FetchConfig(BaseModel):
    max_resolution: float = 2.5
    max_entries: Optional[int] = 1000
    experimental_methods: list[str] = Field(
        default_factory=lambda: ["X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"]
    )
    min_ligand_heavy_atoms: int = 7
    max_ligand_heavy_atoms: int = 75
    min_ligand_mw: float = 100.0
    max_ligand_mw: float = 900.0
    concurrency: int = 16
    use_rcsb_clusters: bool = True
    cluster_identity: int = 30  # 30% sequence identity clusters


class ETLConfig(BaseModel):
    workers: int = 8
    batch_size: int = 100
    min_occupancy: float = 0.8
    covalent_cutoff_angstrom: float = 2.1
    exclude_covalent: bool = True
    record_covalent: bool = False
    include_metals: bool = False
    include_water_bridges: bool = False
    exclude_artifacts: bool = True
    keep_cofactors_tagged: bool = True
    max_exemplars_per_bucket: int = 5
    # Interaction geometric cutoffs (PLIP/ProLIF aligned)
    hbond_dist_max: float = 3.5
    salt_bridge_dist_max: float = 4.5
    pi_stacking_dist_max: float = 5.5
    cation_pi_dist_max: float = 6.0
    halogen_dist_max: float = 4.0
    halogen_angle_min: float = 120.0
    sulfur_pi_dist_max: float = 5.3
    hydrophobic_dist_max: float = 4.0
    metal_coord_dist_max: float = 2.65
    water_bridge_dist_max: float = 3.4


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    mmcif_dir: Path = Path("data/mmcif")
    ccd_dir: Path = Path("data/ccd")
    ccd_index_db: Path = Path("data/shared/ccd_index.sqlite")
    clusters_file: Path = Path("data/clusters/clusters-by-entity-30.txt")
    parquet_dir: Path = Path("data/parquet")
    checkpoint_file: Path = Path("data/checkpoints/processed_pdbs.txt")
    db_path: Path = Path("data/resfrag.sqlite")


class PipelineConfig(BaseModel):
    name: str = "pilot_1000"
    fetch: FetchConfig = Field(default_factory=FetchConfig)
    etl: ETLConfig = Field(default_factory=ETLConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)

    def ensure_dirs(self) -> None:
        self.paths.data_dir.mkdir(parents=True, exist_ok=True)
        self.paths.mmcif_dir.mkdir(parents=True, exist_ok=True)
        self.paths.ccd_dir.mkdir(parents=True, exist_ok=True)
        self.paths.ccd_index_db.parent.mkdir(parents=True, exist_ok=True)
        self.paths.clusters_file.parent.mkdir(parents=True, exist_ok=True)
        self.paths.parquet_dir.mkdir(parents=True, exist_ok=True)
        self.paths.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        self.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
