"""Reproducible scientific-validation experiment pipeline."""


def run_scientific_validation_analysis(*args, **kwargs):
    """Lazily import and run the scientific-validation pipeline."""
    from src.scientific_validation_pipeline.run_analysis import (
        run_scientific_validation_analysis as run_analysis,
    )

    return run_analysis(*args, **kwargs)


__all__ = ["run_scientific_validation_analysis"]
