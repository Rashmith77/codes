"""Reproducible demonstration and analysis pipeline for linear algebra."""

from src.linear_algebra_pipeline.configuration import (
    PipelineConfig,
    PipelinePaths,
    create_output_directories,
    create_pipeline_config,
)

from src.linear_algebra_pipeline.demonstrations import (
    run_all_demonstrations,
)

__all__ = [
    "PipelineConfig",
    "PipelinePaths",
    "create_output_directories",
    "create_pipeline_config",
    "run_all_demonstrations",
]
