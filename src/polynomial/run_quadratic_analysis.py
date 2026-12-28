"""
Module: run_quadratic_analysis.py

Purpose:
    Execute a reproducible quadratic analysis pipeline.

Each execution receives an independent archive containing its
generated figures, data exports, report, and execution metadata.
"""

from numbers import Integral
from pathlib import Path

from src.polynomial.quadratic_solver import solve_quadratic
from src.polynomial.data_export import export_quadratic_results
from src.polynomial.pipeline_logger import configure_logger
from src.polynomial.run_archive import (
    create_run_archive,
    update_run_metadata,
    verify_run_archive,
)

from src.visualization.polynomial_plots import (
    plot_polynomial_png,
    plot_polynomial_html,
)

from src.reporting.html_report import generate_quadratic_report


def run_quadratic_analysis(
    a,
    b,
    c,
    project_root=None,
    num_points=1000,
):
    """
    Run the complete quadratic analysis pipeline.

    Parameters
    ----------
    a, b, c : real numbers
        Coefficients of ax² + bx + c = 0.
    project_root : str or Path, optional
        Project root. Defaults to the repository root.
    num_points : int
        Number of points used for plotting.

    Returns
    -------
    dict
        Analysis, output paths, integrity results, run ID,
        and archive directory.
    """

    if isinstance(num_points, bool) or not isinstance(num_points, Integral):
        raise TypeError("num_points must be an integer.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    num_points = int(num_points)

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]
    else:
        project_root = Path(project_root).resolve()

    logs_directory = project_root / "logs"

    logger = configure_logger(
        log_directory=logs_directory,
        logger_name="quadratic_analysis",
        log_filename="quadratic_analysis.log",
    )

    logger.info("=" * 65)
    logger.info("Starting quadratic analysis pipeline.")
    logger.info(
        "Input coefficients: a=%s, b=%s, c=%s",
        a, b, c,
    )

    archive = None

    try:
        # 1. Create the execution archive.
        archive = create_run_archive(
            project_root=project_root,
            coefficients=(a, b, c),
            num_points=num_points,
        )

        logger.info("Run ID: %s", archive["run_id"])

        # 2. Create run-specific output directories.
        run_output_directory = archive["archive_directory"] / "outputs"

        figures_directory = run_output_directory / "figures"
        html_directory = run_output_directory / "html"
        data_directory = run_output_directory / "data"
        reports_directory = run_output_directory / "reports"

        for directory in (
            figures_directory,
            html_directory,
            data_directory,
            reports_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        # 3. Solve the quadratic equation.
        logger.info("Step 1: Solving quadratic equation.")

        result = solve_quadratic(a, b, c)

        roots = result["roots"]

        logger.info("Classification: %s", result["classification"])
        logger.info("Discriminant: %s", result["discriminant"])
        logger.info("Roots: %s", roots)
        logger.info("Absolute residuals: %s", result["residuals"])
        logger.info("Scaled residuals: %s", result["scaled_residuals"])

        # 4. Generate static PNG visualization.
        png_path = plot_polynomial_png(
            a, b, c, roots,
            figures_directory / "quadratic_plot.png",
            num_points=num_points,
        )

        # 5. Generate interactive HTML visualization.
        interactive_html_path = plot_polynomial_html(
            a, b, c, roots,
            html_directory / "quadratic_plot.html",
            num_points=num_points,
        )

        # 6. Export JSON and CSV data.
        json_path, csv_path = export_quadratic_results(
            result,
            data_directory,
        )

        # 7. Generate consolidated HTML report.
        report_path = generate_quadratic_report(
            result=result,
            png_path=png_path,
            interactive_html_path=interactive_html_path,
            output_path=reports_directory / "quadratic_analysis_report.html",
        )

        # 8. Record all outputs.
        outputs = {
            "png": png_path,
            "interactive_html": interactive_html_path,
            "json": json_path,
            "csv": csv_path,
            "report": report_path,
            "log": logs_directory / "quadratic_analysis.log",
            "archive_input": archive["input_path"],
            "archive_metadata": archive["metadata_path"],
        }

        update_run_metadata(
            metadata_path=archive["metadata_path"],
            status="completed",
            outputs=outputs,
        )

        # 9. Verify archive integrity.
        integrity_result = verify_run_archive(
            archive["archive_directory"]
        )

        logger.info(
            "Archive integrity status: %s",
            integrity_result["overall_status"],
        )

        if integrity_result["overall_status"] != "verified":
            raise RuntimeError(
                "Execution archive integrity verification failed."
            )

        logger.info("Quadratic analysis pipeline completed successfully.")
        logger.info("=" * 65)

        return {
            "analysis": result,
            "outputs": outputs,
            "integrity": integrity_result,
            "run_id": archive["run_id"],
            "archive_directory": archive["archive_directory"],
        }

    except Exception as exc:
        logger.exception("Quadratic analysis pipeline failed.")

        if archive is not None:
            try:
                update_run_metadata(
                    metadata_path=archive["metadata_path"],
                    status="failed",
                    error=exc,
                )
                logger.info("Execution archive marked as failed.")
            except Exception:
                logger.exception(
                    "Could not update failed execution archive."
                )

        raise


def main():
    """Run the demonstration equation x² - 5x + 6 = 0."""

    print("\nQUADRATIC EQUATION ANALYSIS")
    print("=" * 45)

    pipeline_result = run_quadratic_analysis(1.0, -5.0, 6.0)

    result = pipeline_result["analysis"]

    print(f"Coefficients: {result['coefficients']}")
    print(f"Discriminant: {result['discriminant']}")
    print(f"Exact discriminant: {result['discriminant_exact']}")
    print(f"Classification: {result['classification']}")
    print(f"Roots: {result['roots']}")
    print(f"Absolute residuals: {result['residuals']}")
    print(f"Scaled residuals: {result['scaled_residuals']}")

    print("\nGENERATED OUTPUTS")
    print("=" * 45)

    for name, path in pipeline_result["outputs"].items():
        print(f"{name}: {path}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
