"""
Master execution pipeline for the linear algebra project.

Execution stages:
1. Configure a reproducible run.
2. Run mathematical demonstrations and verification.
3. Export JSON and CSV data.
4. Generate static PNG figures.
5. Generate interactive Plotly visualizations.
6. Generate the HTML analysis report.
7. Create and verify a SHA-256 reproducibility archive.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from linear_algebra_pipeline.configuration import (
    create_pipeline_config,
    create_output_directories,
)
from linear_algebra_pipeline.demonstrations import run_all_demonstrations
from linear_algebra_pipeline.data_export import export_demonstrations
from linear_algebra_pipeline.pipeline_logging import configure_pipeline_logger
from linear_algebra_pipeline.archive import (
    create_run_archive,
    refresh_archived_file,
    verify_run_archive,
)

from visualization.linear_algebra_plots import (
    generate_linear_algebra_figures,
)
from visualization.linear_algebra_interactive import (
    generate_linear_algebra_interactive,
)
from reporting.linear_algebra_report import (
    generate_linear_algebra_report,
)


def _log_stage(logger: logging.Logger, message: str) -> None:
    """Print and record a pipeline stage."""
    logger.info("=" * 75)
    logger.info(message)
    logger.info("=" * 75)


def _collect_paths(output: dict[str, Any]) -> list[Path]:
    """Extract and validate generated file paths from an output dictionary."""
    paths = []

    for key, value in output.items():
        # Only explicit Path objects or fields named *_path are file paths.
        if isinstance(value, Path):
            candidate = value
        elif isinstance(value, str) and key.endswith("_path"):
            candidate = Path(value)
        else:
            continue

        if not candidate.is_file():
            raise FileNotFoundError(
                f"Expected generated file does not exist: {candidate}"
            )

        paths.append(candidate)

    if not paths:
        raise RuntimeError(
            "No generated file paths were returned by an output function."
        )

    return paths


def run_pipeline() -> dict[str, Any]:
    """Execute the complete linear algebra analysis pipeline."""

    config = create_pipeline_config()

    paths = config.paths
    run_id = config.run_id

    create_output_directories(paths)

    logger = configure_pipeline_logger(paths.logs, run_id)

    try:
        _log_stage(logger, f"STARTING LINEAR ALGEBRA PIPELINE: {run_id}")

        logger.info("Project root: %s", paths.project_root)
        logger.info("Run ID: %s", run_id)
        logger.info("Random seed: %s", config.random_seed)
        logger.info("Figure DPI: %s", config.figure_dpi)

        # -------------------------------------------------------------
        # STAGE 1: Mathematical demonstrations and verification
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 1: MATHEMATICAL DEMONSTRATIONS")

        results = run_all_demonstrations()

        verification = results["verification"]
        verification_summary = verification["summary"]

        total_checks = verification_summary["total_checks"]
        passed_checks = verification_summary["passed_checks"]
        failed_checks = verification_summary["failed_checks"]
        all_passed = verification_summary["all_passed"]

        logger.info("Total checks: %s", total_checks)
        logger.info("Passed checks: %s", passed_checks)
        logger.info("Failed checks: %s", failed_checks)
        logger.info("All checks passed: %s", all_passed)

        if not all_passed:
            raise RuntimeError(
                "Mathematical verification failed. "
                "The pipeline will stop before exporting results."
            )

        # -------------------------------------------------------------
        # STAGE 2: JSON and CSV exports
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 2: DATA EXPORT")

        export_info = export_demonstrations(
            results=results,
            output_directory=paths.processed_data,
            run_id=run_id,
        )

        logger.info("JSON: %s", export_info["json_path"])
        logger.info("CSV: %s", export_info["csv_path"])
        logger.info("CSV records: %s", export_info["csv_record_count"])

        # -------------------------------------------------------------
        # STAGE 3: Static scientific figures
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 3: STATIC FIGURE GENERATION")

        figure_paths = generate_linear_algebra_figures(
            results=results,
            output_directory=paths.figures,
            run_id=run_id,
            dpi=config.figure_dpi,
        )

        for name, figure_path in figure_paths.items():
            logger.info("Figure [%s]: %s", name, figure_path)

        # -------------------------------------------------------------
        # STAGE 4: Interactive visualizations
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 4: INTERACTIVE VISUALIZATION GENERATION")

        interactive_paths = generate_linear_algebra_interactive(
            results=results,
            output_directory=paths.interactive_html,
            run_id=run_id,
        )

        for name, html_path in interactive_paths.items():
            logger.info("Interactive [%s]: %s", name, html_path)

        # -------------------------------------------------------------
        # STAGE 5: Comprehensive HTML report
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 5: HTML REPORT GENERATION")

        report_path = (
            paths.reports / f"{run_id}_report.html"
        )

        report_metadata = {
            "run_id": run_id,
            "created_at_utc": config.created_at_utc,
            "random_seed": config.random_seed,
            "figure_dpi": config.figure_dpi,
            "verification": verification,
        }

        generated_report = generate_linear_algebra_report(
            results=results,
            output_path=report_path,
            figure_paths=figure_paths,
            interactive_paths=interactive_paths,
            metadata=report_metadata,
        )

        report_path = Path(generated_report)

        if not report_path.is_file():
            raise FileNotFoundError(
                f"HTML report was not generated: {report_path}"
            )

        logger.info("Report generated: %s", report_path)

        # -------------------------------------------------------------
        # STAGE 6: Collect artifacts for reproducibility archive
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 6: PREPARING REPRODUCIBILITY ARCHIVE")

        artifacts = []

        artifacts.extend(_collect_paths(export_info))
        artifacts.extend(_collect_paths(figure_paths))
        artifacts.extend(_collect_paths(interactive_paths))
        artifacts.append(report_path)

        # Remove duplicate paths while preserving order.
        artifacts = list(dict.fromkeys(path.resolve() for path in artifacts))

        # Flush the log before copying it into the archive.
        for handler in logger.handlers:
            handler.flush()

        log_path = paths.logs / f"{run_id}.log"

        if not log_path.is_file():
            raise FileNotFoundError(
                f"Expected pipeline log does not exist: {log_path}"
            )

        artifacts.append(log_path.resolve())

        logger.info("Number of artifacts to archive: %s", len(artifacts))

        # -------------------------------------------------------------
        # STAGE 7: Archive creation and checksum verification
        # -------------------------------------------------------------

        _log_stage(logger, "STAGE 7: ARCHIVE CREATION")

        archive_metadata = {
            "verification": verification,
            "artifact_count": len(artifacts),
            "created_at_utc": config.created_at_utc,
            "random_seed": config.random_seed,
        }

        archive_info = create_run_archive(
            run_id=run_id,
            project_root=paths.project_root,
            archive_directory=paths.archives,
            source_files=artifacts,
            run_metadata=archive_metadata,
        )

        logger.info(
            "Archive directory: %s",
            archive_info["run_directory"],
        )

        logger.info(
            "Archive files: %s",
            archive_info["file_count"],
        )

        # Perform an initial independent archive verification.
        initial_archive_verification = verify_run_archive(
            archive_info["run_directory"]
        )

        if not initial_archive_verification["all_valid"]:
            raise RuntimeError(
                "Initial archive verification failed."
            )

        logger.info(
            "Initial archive checksum verification: %s",
            initial_archive_verification["all_valid"],
        )

        # -------------------------------------------------------------
        # FINAL SUMMARY
        # -------------------------------------------------------------

        _log_stage(logger, "PIPELINE COMPLETED SUCCESSFULLY")

        logger.info("Run ID: %s", run_id)
        logger.info(
            "Mathematical checks: %s/%s",
            passed_checks,
            total_checks,
        )
        logger.info("Generated report: %s", report_path)
        logger.info("Archive: %s", archive_info["run_directory"])

        # First refresh: include the completed success summary.
        for handler in logger.handlers:
            handler.flush()

        first_refresh = refresh_archived_file(
            run_directory=archive_info["run_directory"],
            source_file=log_path,
            project_root=paths.project_root,
        )

        if not first_refresh["verification"]["all_valid"]:
            raise RuntimeError(
                "Archive verification failed after the first log refresh."
            )

        # Record the first refresh verification in the live log.
        logger.info(
            "Final archive checksum verification: %s",
            first_refresh["verification"]["all_valid"],
        )

        # Second refresh: include the verification message itself.
        for handler in logger.handlers:
            handler.flush()

        final_refresh = refresh_archived_file(
            run_directory=archive_info["run_directory"],
            source_file=log_path,
            project_root=paths.project_root,
        )

        archive_verification = final_refresh["verification"]

        if not archive_verification["all_valid"]:
            raise RuntimeError(
                "Final archive verification failed after the second log refresh."
            )

        # Do not write additional log messages after this point.

        return {
            "run_id": run_id,
            "verification": verification,
            "exports": export_info,
            "figures": figure_paths,
            "interactive": interactive_paths,
            "report": report_path,
            "archive": archive_info,
            "archive_verification": archive_verification,
            "log": log_path,
            "success": True,
        }

    except Exception:
        logger.exception("LINEAR ALGEBRA PIPELINE FAILED")
        raise

    finally:
        for handler in logger.handlers[:]:
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def main() -> int:
    """Command-line entry point."""

    try:
        summary = run_pipeline()

        print("\n" + "=" * 75)
        print("LINEAR ALGEBRA PIPELINE: SUCCESS")
        print("=" * 75)

        print("Run ID:", summary["run_id"])
        print(
            "Mathematical checks:",
            f'{summary["verification"]["summary"]["passed_checks"]}/'
            f'{summary["verification"]["summary"]["total_checks"]}',
        )
        print("Report:", summary["report"])
        print("Archive:", summary["archive"]["run_directory"])
        print(
            "Archive verification:",
            summary["archive_verification"]["all_valid"],
        )
        print("=" * 75)

        return 0

    except Exception as error:
        print("\nPIPELINE FAILED:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
