
"""
Module: data_export.py

Purpose:
    Export quadratic solver results into reusable
    JSON and CSV data files.

Output:
    data/processed/quadratic_analysis.json
    data/processed/quadratic_analysis.csv
"""

import csv
import json
from pathlib import Path


def _serialize_root(root: complex | float) -> dict:
    """
    Convert a numerical root into a JSON-compatible dictionary.

    Real and complex roots are represented consistently.
    """

    value = complex(root)

    return {
        "real": float(value.real),
        "imaginary": float(value.imag),
    }


def export_quadratic_results(
    result: dict,
    output_directory: str | Path,
) -> tuple[Path, Path]:
    """
    Export quadratic solver results into JSON and CSV.

    Parameters
    ----------
    result : dict
        Dictionary returned by solve_quadratic().
    output_directory : str or Path
        Directory where the files will be saved.

    Returns
    -------
    tuple[Path, Path]
        Paths of the generated JSON and CSV files.
    """

    required_keys = {
        "coefficients",
        "discriminant",
        "classification",
        "roots",
        "residuals",
    }

    if not isinstance(result, dict):
        raise TypeError("result must be a dictionary.")

    missing_keys = required_keys - result.keys()

    if missing_keys:
        raise ValueError(
            f"Missing result fields: {sorted(missing_keys)}"
        )

    a, b, c = result["coefficients"]
    root_1, root_2 = result["roots"]
    residual_1, residual_2 = result["residuals"]

    # Construct a structured, JSON-compatible representation.
    export_data = {
        "equation": {
            "a": float(a),
            "b": float(b),
            "c": float(c),
        },
        "discriminant": float(result["discriminant"]),
        "classification": result["classification"],
        "roots": [
            _serialize_root(root_1),
            _serialize_root(root_2),
        ],
        "residuals": [
            float(residual_1),
            float(residual_2),
        ],
    }

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)

    json_path = destination / "quadratic_analysis.json"
    csv_path = destination / "quadratic_analysis.csv"

    # Save structured results as JSON.
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(export_data, file, indent=4)

    # Save a tabular summary as CSV.
    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "a",
            "b",
            "c",
            "discriminant",
            "classification",
            "root_1_real",
            "root_1_imaginary",
            "root_2_real",
            "root_2_imaginary",
            "residual_1",
            "residual_2",
        ])

        writer.writerow([
            a,
            b,
            c,
            result["discriminant"],
            result["classification"],
            root_1.real,
            root_1.imag,
            root_2.real,
            root_2.imag,
            residual_1,
            residual_2,
        ])

    return json_path, csv_path
