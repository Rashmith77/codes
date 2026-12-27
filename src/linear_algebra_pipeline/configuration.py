"""
Central configuration for the linear algebra analysis pipeline.

All project paths are derived from the repository root so that
the pipeline does not depend on the current working directory.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import uuid


# Resolve the repository root from this module's location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelinePaths:
    """
    Store standardized input and output locations.

    The frozen dataclass prevents accidental modification of
    project paths during a pipeline execution.
    """

    project_root: Path = PROJECT_ROOT

    @property
    def raw_data(self) -> Path:
        """Directory containing original numerical inputs."""
        return self.project_root / "data/raw/linear_algebra"

    @property
    def processed_data(self) -> Path:
        """Directory containing processed numerical results."""
        return self.project_root / "data/processed/linear_algebra"

    @property
    def figures(self) -> Path:
        """Directory containing static scientific figures."""
        return self.project_root / "results/linear_algebra/figures"

    @property
    def interactive_html(self) -> Path:
        """Directory containing interactive visualizations."""
        return self.project_root / "results/linear_algebra/html"

    @property
    def reports(self) -> Path:
        """Directory containing generated analysis reports."""
        return self.project_root / "results/linear_algebra/reports"

    @property
    def archives(self) -> Path:
        """Directory containing reproducibility archives."""
        return self.project_root / "results/linear_algebra/archives"

    @property
    def logs(self) -> Path:
        """Directory containing pipeline execution logs."""
        return self.project_root / "logs"


@dataclass(frozen=True)
class PipelineConfig:
    """
    Store settings for a single analysis execution.

    A unique run identifier distinguishes separate executions
    and prevents accidental overwriting of previous results.
    """

    paths: PipelinePaths
    run_id: str
    created_at_utc: str
    random_seed: int = 42
    figure_dpi: int = 300
    visualization_points: int = 500


def create_pipeline_config(
    random_seed: int = 42,
    figure_dpi: int = 300,
    visualization_points: int = 500,
) -> PipelineConfig:
    """
    Construct a validated configuration for a new execution.

    Parameters
    ----------
    random_seed : int
        Seed used by any stochastic demonstration.
    figure_dpi : int
        Resolution of generated static figures.
    visualization_points : int
        Number of points used for continuous visualizations.

    Returns
    -------
    PipelineConfig
        Configuration with a unique execution identifier.
    """

    for name, value in (
        ("random_seed", random_seed),
        ("figure_dpi", figure_dpi),
        ("visualization_points", visualization_points),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

    if random_seed < 0:
        raise ValueError("random_seed must be non-negative.")

    if figure_dpi < 72:
        raise ValueError("figure_dpi must be at least 72.")

    if visualization_points < 2:
        raise ValueError("visualization_points must be at least 2.")

    timestamp = datetime.now(timezone.utc)

    run_id = (
        "linear_algebra_"
        + timestamp.strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    return PipelineConfig(
        paths=PipelinePaths(),
        run_id=run_id,
        created_at_utc=timestamp.isoformat(),
        random_seed=random_seed,
        figure_dpi=figure_dpi,
        visualization_points=visualization_points,
    )


def create_output_directories(paths: PipelinePaths) -> None:
    """
    Create all required output directories.

    exist_ok=True allows the pipeline to reuse the project
    structure across independent executions.
    """

    directories = (
        paths.raw_data,
        paths.processed_data,
        paths.figures,
        paths.interactive_html,
        paths.reports,
        paths.archives,
        paths.logs,
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
