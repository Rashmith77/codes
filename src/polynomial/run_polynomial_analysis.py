"""
Module: run_polynomial_analysis.py

Purpose:
    Execute the complete general polynomial analysis pipeline.

Pipeline:
    1. Validate and analyze polynomial coefficients.
    2. Extract exact rational roots and multiplicities.
    3. Verify roots numerically.
    4. Generate PNG and interactive HTML plots.
    5. Export JSON and CSV data.
    6. Generate a consolidated HTML report.
    7. Record execution details in a log file.

Input coefficients must be integers in descending order.
"""

from pathlib import Path
from numbers import Integral

from src.polynomial.polynomial_analysis import analyze_polynomial
from src.polynomial.general_data_export import export_polynomial_results
from src.polynomial.pipeline_logger import configure_logger
from src.polynomial.run_archive import (
    create_run_archive,
    update_run_metadata,
    verify_run_archive,
)

from src.visualization.general_polynomial_plots import (
    plot_general_polynomial_png,
    plot_general_polynomial_html,
)

from src.reporting.general_polynomial_report import (
    generate_general_polynomial_report,
)


def run_polynomial_analysis(
    coefficients,
    project_root=None,
    num_points=1000,
):
    """
    Run the complete general polynomial analysis pipeline.

    Parameters
    ----------
    coefficients : list or tuple
        Integer polynomial coefficients in descending order.
    project_root : str or Path, optional
        Project root directory. Defaults to the repository root.
    num_points : int
        Number of points used for plotting.

    Returns
    -------
    dict
        Analysis results and generated output paths.
    """

    # Validate plotting resolution before starting the pipeline.
    if isinstance(num_points, bool) or not isinstance(num_points, Integral):
        raise TypeError("num_points must be an integer.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    num_points = int(num_points)

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]
    else:
        project_root = Path(project_root).resolve()

    # The operational log remains shared across executions.
    logs_directory = project_root / "logs"

    logger = configure_logger(
        log_directory=logs_directory,
        logger_name="general_polynomial_analysis",
        log_filename="polynomial_analysis.log",
    )

    logger.info("=" * 65)
    logger.info("Starting general polynomial analysis pipeline.")
    logger.info("Input coefficients: %s", coefficients)

    archive = None

    try:
        # ---------------------------------------------------------
        # 1. Create permanent execution archive
        # ---------------------------------------------------------

        logger.info("Creating execution archive.")

        archive = create_run_archive(
            project_root=project_root,
            coefficients=coefficients,
            num_points=num_points,
        )

        logger.info("Run ID: %s", archive["run_id"])
        logger.info("Archive directory: %s", archive["archive_directory"])

        # ---------------------------------------------------------
        # Prepare immutable, run-specific output directories
        # ---------------------------------------------------------

        run_output_directory = archive["archive_directory"] / "outputs"

        figures_directory = run_output_directory / "figures"
        html_directory = run_output_directory / "html"
        data_directory = run_output_directory / "data"
        reports_directory = run_output_directory / "reports"

        # Create the directory structure for this execution.
        for directory in (
            figures_directory,
            html_directory,
            data_directory,
            reports_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Run-specific output directory: %s",
            run_output_directory,
        )

        # ---------------------------------------------------------
        # 2. Exact rational-root analysis
        # ---------------------------------------------------------

        logger.info("Step 1: Analyzing polynomial.")

        result = analyze_polynomial(coefficients)

        logger.info("Polynomial degree: %s", result["degree"])
        logger.info("Classification: %s", result["classification"])
        logger.info("Rational roots: %s", result["rational_roots"])
        logger.info(
            "Remaining polynomial: %s",
            result["remaining_polynomial_coefficients"],
        )

        # ---------------------------------------------------------
        # 2. Prepare roots for numerical visualization
        # ---------------------------------------------------------

        plotting_roots = [
            float(item["value"])
            for item in result["rational_roots"]
        ]

        # ---------------------------------------------------------
        # 3. Generate static PNG visualization
        # ---------------------------------------------------------

        logger.info("Step 2: Generating PNG visualization.")

        png_path = plot_general_polynomial_png(
            coefficients=result["coefficients"],
            roots=plotting_roots,
            output_path=figures_directory / "polynomial_plot.png",
            num_points=num_points,
        )

        logger.info("PNG saved: %s", png_path)

        # ---------------------------------------------------------
        # 4. Generate interactive HTML visualization
        # ---------------------------------------------------------

        logger.info("Step 3: Generating interactive visualization.")

        interactive_html_path = plot_general_polynomial_html(
            coefficients=result["coefficients"],
            roots=plotting_roots,
            output_path=html_directory / "polynomial_plot.html",
            num_points=num_points,
        )

        logger.info(
            "Interactive HTML saved: %s",
            interactive_html_path,
        )

        # ---------------------------------------------------------
        # 5. Export JSON and CSV data
        # ---------------------------------------------------------

        logger.info("Step 4: Exporting analysis data.")

        exported_paths = export_polynomial_results(
            result=result,
            output_directory=data_directory,
            filename_stem="polynomial_analysis",
        )

        json_path = exported_paths["json_path"]
        csv_path = exported_paths["csv_path"]

        logger.info("JSON saved: %s", json_path)
        logger.info("CSV saved: %s", csv_path)

        # ---------------------------------------------------------
        # 6. Generate consolidated HTML report
        # ---------------------------------------------------------

        logger.info("Step 5: Generating HTML report.")

        report_path = (
            reports_directory / "polynomial_analysis_report.html"
        )

        saved_report = generate_general_polynomial_report(
            result=result,
            png_path=png_path,
            interactive_html_path=interactive_html_path,
            output_path=report_path,
        )

        logger.info("Report saved: %s", saved_report)

        # ---------------------------------------------------------
        # 7. Return reproducible results and output paths
        # ---------------------------------------------------------

        outputs = {
            "png": png_path,
            "interactive_html": interactive_html_path,
            "json": json_path,
            "csv": csv_path,
            "report": saved_report,
            "log": logs_directory / "polynomial_analysis.log",
            "archive_input": archive["input_path"],
            "archive_metadata": archive["metadata_path"],
        }

        update_run_metadata(
            metadata_path=archive["metadata_path"],
            status="completed",
            outputs=outputs,
        )

        # ---------------------------------------------------------
        # 8. Verify execution archive integrity
        # ---------------------------------------------------------

        logger.info("Step 6: Verifying execution archive integrity.")

        integrity_result = verify_run_archive(
            archive["archive_directory"]
        )

        logger.info(
            "Archive integrity status: %s",
            integrity_result["overall_status"],
        )

        logger.info(
            "Input integrity status: %s",
            integrity_result["input"]["status"],
        )

        for name, item in integrity_result["outputs"].items():
            logger.info(
                "Integrity check - %s: %s",
                name,
                item["status"],
            )

        if integrity_result["overall_status"] != "verified":
            raise RuntimeError(
                "Execution archive integrity verification failed."
            )

        logger.info("Execution archive marked as completed.")
        logger.info("All pipeline operations completed successfully.")
        logger.info("=" * 65)

        return {
            "analysis": result,
            "outputs": outputs,
            "integrity": integrity_result,
            "run_id": archive["run_id"],
            "archive_directory": archive["archive_directory"],
        }

    except Exception as exc:
        logger.exception("General polynomial analysis pipeline failed.")

        if archive is not None:
            try:
                update_run_metadata(
                    metadata_path=archive["metadata_path"],
                    status="failed",
                    error=exc,
                )
                logger.info("Execution archive marked as failed.")
            except Exception:
                logger.exception("Could not update failed execution archive.")

        raise


def main():
    """Run a reproducible demonstration polynomial."""

    # Demonstration:
    # P(x) = x^3 - 4x^2 + 5x - 2
    #
    # Exact factorization:
    # P(x) = (x - 1)^2 (x - 2)

    coefficients = [1, -4, 5, -2]

    print("\nGENERAL POLYNOMIAL ANALYSIS")
    print("=" * 55)

    pipeline_result = run_polynomial_analysis(coefficients)

    result = pipeline_result["analysis"]
    outputs = pipeline_result["outputs"]

    print(f"Coefficients: {result['coefficients']}")
    print(f"Degree: {result['degree']}")
    print(f"Classification: {result['classification']}")

    print("\nDISCOVERED RATIONAL ROOTS")
    print("-" * 55)

    for item in result["rational_roots"]:
        print(
            f"Root: {item['value']}, "
            f"Multiplicity: {item['multiplicity']}"
        )

    print("\nNUMERICAL VERIFICATION")
    print("-" * 55)

    for item in result["verification"]:
        print(
            f"Root: {item['root']}, "
            f"Absolute residual: "
            f"{item['absolute_residual']:.6e}"
        )

    print("\nGENERATED OUTPUTS")
    print("-" * 55)

    for name, path in outputs.items():
        print(f"{name}: {path}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
