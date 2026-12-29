"""
General-purpose polynomial analysis data exporter.

Exports:
    1. JSON: complete structured analysis results.
    2. CSV: one row per distinct root, including multiplicity.

Supports:
    - Legacy roots lists.
    - Structured rational-root records.
    - Fractions, real numbers, and complex numbers.

The exporter does not calculate roots.
It only serializes results produced by analysis algorithms.
"""

import csv
import json
import math

from fractions import Fraction
from numbers import Real, Integral
from pathlib import Path




def _to_finite_float(value, description):
    """Convert a numerical value to a finite float safely."""
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{description} cannot be represented as a finite float."
        ) from exc

    if not math.isfinite(converted):
        raise ValueError(
            f"{description} must be finite."
        )

    return converted

def _serialize_value(value):
    """Convert supported mathematical values into JSON-compatible data."""

    if isinstance(value, bool):
        return value

    if isinstance(value, Fraction):
        try:
            decimal_value = _to_finite_float(
                value, "Fraction decimal representation"
            )
        except ValueError:
            decimal_value = None

        return {
            "numerator": value.numerator,
            "denominator": value.denominator,
            "decimal_value": decimal_value,
        }

    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("Complex values must be finite.")

        return {
            "real": value.real,
            "imaginary": value.imag,
        }

    # Preserve integer values as JSON integers.
    # Integral must be checked before Real because integers are also Real.
    if isinstance(value, Integral):
        return int(value)

    if isinstance(value, Real):
        return _to_finite_float(value, "Numerical value")

    if isinstance(value, dict):
        return {
            str(key): _serialize_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]

    if value is None or isinstance(value, str) or isinstance(value, int):
        return value

    raise TypeError(
        f"Unsupported data type for export: {type(value).__name__}"
    )


def _root_to_csv_fields(root):
    """Convert a root into CSV-friendly numerical components."""

    if isinstance(root, Fraction):
        try:
            real_value = _to_finite_float(root, "Rational root")
        except ValueError:
            real_value = ""

        return {
            "root_type": "rational",
            "root_exact": f"{root.numerator}/{root.denominator}",
            "root_real": real_value,
            "root_imaginary": 0.0 if real_value != "" else "",
        }

    if isinstance(root, complex):
        if not math.isfinite(root.real) or not math.isfinite(root.imag):
            raise ValueError("Complex roots must be finite.")

        return {
            "root_type": "complex",
            "root_exact": "",
            "root_real": root.real,
            "root_imaginary": root.imag,
        }

    if isinstance(root, Real) and not isinstance(root, bool):
        converted = _to_finite_float(root, "Real root")

        return {
            "root_type": "real",
            "root_exact": "",
            "root_real": converted,
            "root_imaginary": 0.0,
        }

    raise TypeError(
        f"Unsupported root type: {type(root).__name__}"
    )


def _prepare_root_records(result):
    """
    Normalize supported root formats.

    Structured rational roots preserve their algebraic multiplicity.
    Legacy roots are treated as individual roots with multiplicity one.
    """

    if "rational_roots" in result:
        roots = result["rational_roots"]

        if not isinstance(roots, (list, tuple)):
            raise TypeError("rational_roots must be a list or tuple.")

        records = []

        for item in roots:
            if not isinstance(item, dict):
                raise TypeError(
                    "Each rational-root entry must be a dictionary."
                )

            if not {"value", "multiplicity"}.issubset(item):
                raise ValueError(
                    "Each rational-root entry needs value and multiplicity."
                )

            multiplicity = item["multiplicity"]

            if (
                isinstance(multiplicity, bool)
                or not isinstance(multiplicity, Integral)
                or multiplicity < 1
            ):
                raise ValueError(
                    "Root multiplicity must be a positive integer."
                )

            records.append({
                "value": item["value"],
                "multiplicity": int(multiplicity),
            })

        return records

    if "roots" not in result:
        raise ValueError(
            "Result must contain either roots or rational_roots."
        )

    roots = result["roots"]

    if not isinstance(roots, (list, tuple)):
        raise TypeError("roots must be a list or tuple.")

    return [
        {"value": root, "multiplicity": 1}
        for root in roots
    ]


def export_polynomial_results(
    result,
    output_directory="data/processed",
    filename_stem="polynomial_analysis",
):
    """
    Export polynomial-analysis results to JSON and CSV.

    Returns
    -------
    dict
        Paths to the generated JSON and CSV files.
    """

    if not isinstance(result, dict):
        raise TypeError("result must be a dictionary.")

    if not result:
        raise ValueError("result cannot be empty.")

    if (
        not isinstance(filename_stem, str)
        or not filename_stem.strip()
    ):
        raise ValueError(
            "filename_stem must be a non-empty string."
        )

    if Path(filename_stem).name != filename_stem:
        raise ValueError(
            "filename_stem must not contain directory paths."
        )

    coefficients = result.get("coefficients")

    if not isinstance(coefficients, (list, tuple)) or len(coefficients) < 2:
        raise ValueError(
            "Result must contain at least two polynomial coefficients."
        )

    for index, coefficient in enumerate(coefficients):
        if isinstance(coefficient, bool) or not isinstance(coefficient, Integral):
            raise ValueError(
                f"Coefficient at index {index} must be an integer."
            )

    if coefficients[0] == 0:
        raise ValueError("The leading polynomial coefficient cannot be zero.")

    root_records = _prepare_root_records(result)

    # Prepare both output representations before writing either file.
    serialized_result = _serialize_value(result)

    fieldnames = [
        "degree",
        "classification",
        "complete",
        "root_index",
        "multiplicity",
        "root_type",
        "root_exact",
        "root_real",
        "root_imaginary",
    ]

    degree = result.get("degree", len(coefficients) - 1)
    classification = result.get("classification", "")
    complete = result.get("complete", "")

    csv_rows = []

    for index, record in enumerate(root_records, start=1):
        row = {
            "degree": degree,
            "classification": classification,
            "complete": complete,
            "root_index": index,
            "multiplicity": record["multiplicity"],
        }

        row.update(_root_to_csv_fields(record["value"]))
        csv_rows.append(row)

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    json_path = output_directory / f"{filename_stem}.json"
    csv_path = output_directory / f"{filename_stem}.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            serialized_result,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return {
        "json_path": json_path,
        "csv_path": csv_path,
    }
