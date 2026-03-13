"""Configuration constants for Project Analytics."""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProjectConfig:
    """Configuration for project schedule analysis."""

    xml_file: str = "FEED-Sch_v4.xml"
    xml_namespace: str = "http://schemas.microsoft.com/project"
    start_node: int = 215
    end_node: int = 3
    output_dir: str = "output"

    # Neo4j settings (loaded from environment variables)
    neo4j_uri: str = field(
        default_factory=lambda: os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    )
    neo4j_user: str = field(
        default_factory=lambda: os.environ.get("NEO4J_USER", "neo4j")
    )
    neo4j_password: str = field(
        default_factory=lambda: os.environ.get("NEO4J_PASSWORD", "")
    )

    # Analysis parameters
    kmeans_clusters: int = 3
    pagerank_alpha: float = 0.9
    outlier_z_threshold: float = 3.0
    iqr_multiplier: float = 1.5

    # Duration regex pattern for MS Project XML format (e.g., "PT120H0M0S")
    duration_pattern: str = r"[0-9]{2,}(?=[A-Z])"

    # Visualization defaults
    figure_width: int = 10
    figure_height: int = 7
    histogram_bins: int = 30

    # Blockchain
    num_demo_blocks: int = 20

    # ML model settings
    ml_hidden_layers: tuple = (52, 26)
    ml_activation: str = "tanh"
    ml_alpha: float = 0.001
    ml_max_iter: int = 2000
    ml_cv_folds: int = 10
    ml_test_size: float = 0.15
    ml_random_state: int = 42

    # Dataset settings
    dataset_sectors: list = field(
        default_factory=lambda: [
            "oil_and_gas", "infrastructure", "it_software",
            "mining", "offshore_wind", "nuclear",
        ]
    )

    def ensure_output_dir(self) -> None:
        """Create output directory if it doesn't exist."""
        os.makedirs(self.output_dir, exist_ok=True)

    @property
    def schedule_csv_path(self) -> str:
        return os.path.join(self.output_dir, "Sched.csv")

    @property
    def excel_path(self) -> str:
        return os.path.join(self.output_dir, "Projects.xlsx")

    @property
    def degree_centrality_path(self) -> str:
        return os.path.join(self.output_dir, "Degree_Centrality.json")

    @property
    def pagerank_path(self) -> str:
        return os.path.join(self.output_dir, "Pagerank.txt")

    @property
    def path_weights_path(self) -> str:
        return os.path.join(self.output_dir, "path-weights.txt")

    @property
    def hashes_path(self) -> str:
        return os.path.join(self.output_dir, "hashes.txt")

    @property
    def models_dir(self) -> str:
        return os.path.join(self.output_dir, "models")

    @property
    def datasets_dir(self) -> str:
        return os.path.join(self.output_dir, "datasets")
