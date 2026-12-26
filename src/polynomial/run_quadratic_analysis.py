"""
Module: run_quadratic_analysis.py

Purpose:
    Execute the complete quadratic analysis pipeline.

Operations:
    1. Solve the quadratic equation.
    2. Calculate numerical residuals.
    3. Generate PNG and interactive HTML figures.
    4. Export JSON and CSV data.
    5. Generate a consolidated HTML analysis report.
    6. Record execution details in a log file.
"""

from pathlib import Path

from src.polynomial.quadratic_solver import solve_quadratic
from src.polynomial.data_export import export_quadratic_results
from src.polynomial.pipeline_logger import configure_logger

from src.visualization.polynomial_plots import (
    plot_polynomial_png,
    plot_polynomial_html,
)

from src.reporting.html_report import generate_quadratic_report


def main() -> None:
    """Execute the complete quadratic analysis pipeline."""

    # Locate the project root.
    project_root = Path(__file__).resolve().parents[2]

    # Configure execution logging.
    logger = configure_logger(project_root / "logs")

    logger.info("Starting quadratic analysis pipeline.")

    try:
        # Define the demonstration equation.
        a, b, c = 1.0, -5.0, 6.0

        logger.info(
            "Input coefficients: a=%s, b=%s, c=%s",
            a, b, c,
        )

        print("\nQUADRATIC EQUATION ANALYSIS")
        print("=" * 45)

        # Solve the equation.
        result = solve_quadratic(a, b, c)

        roots = result["roots"]

        # Display numerical results.
        print(f"Equation: {a}x² + ({b})x + ({c}) = 0")
        print(f"Discriminant: {result['discriminant']}")
        print(f"Classification: {result['classification']}")
        print(f"Roots: {roots}")
        print(f"Absolute residuals: {result['residuals']}")
        print(f"Normalized residuals: {result['scaled_residuals']}")

        logger.info("Discriminant: %s", result["discriminant"])
        logger.info("Classification: %s", result["classification"])
        logger.info("Roots: %s", roots)
        logger.info("Absolute residuals: %s", result["residuals"])
        logger.info(
            "Normalized residuals: %s",
            result["scaled_residuals"],
        )

        # Define output locations.
        png_path = (
            project_root / "results" / "figures"
            / "quadratic_plot.png"
        )

        interactive_html_path = (
            project_root / "results" / "html"
            / "quadratic_plot.html"
        )

        report_path = (
            project_root / "results" / "reports"
            / "quadratic_analysis_report.html"
        )

        # Generate static PNG visualization.
        saved_png = plot_polynomial_png(
            a, b, c, roots, png_path
        )

        # Generate interactive Plotly visualization.
        saved_html = plot_polynomial_html(
            a, b, c, roots, interactive_html_path
        )

        # Export numerical results.
        json_path, csv_path = export_quadratic_results(
            result,
            project_root / "data" / "processed",
        )

        # Generate consolidated HTML report.
        saved_report = generate_quadratic_report(
            result=result,
            png_path=saved_png,
            interactive_html_path=saved_html,
            output_path=report_path,
        )

        # Display output locations.
        print("\nGENERATED OUTPUTS")
        print("=" * 45)
        print(f"PNG figure: {saved_png}")
        print(f"Interactive HTML: {saved_html}")
        print(f"JSON data: {json_path}")
        print(f"CSV data: {csv_path}")
        print(f"Analysis report: {saved_report}")

        # Record successful output generation.
        logger.info("PNG figure saved: %s", saved_png)
        logger.info("Interactive HTML saved: %s", saved_html)
        logger.info("JSON data saved: %s", json_path)
        logger.info("CSV data saved: %s", csv_path)
        logger.info("Analysis report saved: %s", saved_report)

        logger.info(
            "Quadratic analysis pipeline completed successfully."
        )

        print("\nAnalysis completed successfully.")

    except Exception:
        logger.exception("Quadratic analysis pipeline failed.")
        raise


if __name__ == "__main__":
    main()
