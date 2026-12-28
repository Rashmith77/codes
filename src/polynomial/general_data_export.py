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
            decimal_value = float(value)
        except (OverflowError, ValueError):
            decimal_value = None

        if decimal_value is not None and not math.isfinite(decimal_value):
            decimal_value = None

        return {
            "numerator": value.numerator,
            "denominator": value.denominator,
            "decimal_value": decimal_value,
            "decimal_status": "finite" if decimal_value is not None else "overflow",
        }

    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("Complex values must be finite.")
        return {"real": value.real, "imaginary": value.imag}

    if isinstance(value, Integral):
        return int(value)

    if isinstance(value, Real):
        return _to_finite_float(value, "Numerical value")

    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            string_key = str(key)
            if string_key in converted:
                raise ValueError(f"Dictionary key collision after string conversion: {string_key!r}")
            converted[string_key] = _serialize_value(item)
        return converted

    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]

    if value is None or isinstance(value, str):
        return value

    raise TypeError(f"Unsupported data type for export: {type(value).__name__}")


def _root_to_csv_fields(root):
    """Convert a root into CSV-friendly numerical components."""
    if isinstance(root, Fraction):
        try:
            real_value = float(root)
        except OverflowError:
            real_value = None

        if real_value is not None and not math.isfinite(real_value):
            real_value = None

        return {
            "root_type": "rational",
            "root_exact": f"{root.numerator}/{root.denominator}",
            "root_real": real_value,
            "root_imaginary": 0.0,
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

    raise TypeError(f"Unsupported root type: {type(root).__name__}")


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

    Both outputs are prepared before destination files are replaced.
    Each individual file is written through a temporary file.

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

    if not isinstance(coefficients, (list, tuple)) or not coefficients:
        raise ValueError(
            "Result must contain a non-empty coefficients list."
        )

    root_records = _prepare_root_records(result)

    # Prepare all data before opening output files.
    serialized_result = _serialize_value(result)

    json_content = json.dumps(
        serialized_result,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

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

    rows = []

    for index, record in enumerate(root_records, start=1):
        row = {
            "degree": degree,
            "classification": classification,
            "complete": complete,
            "root_index": index,
            "multiplicity": record["multiplicity"],
        }

        row.update(_root_to_csv_fields(record["value"]))
        rows.append(row)

    # Build CSV content in memory so conversion errors occur before writing.
    import io

    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    csv_content = csv_buffer.getvalue()

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    json_path = output_directory / f"{filename_stem}.json"
    csv_path = output_directory / f"{filename_stem}.csv"

    json_temp_path = json_path.with_name(json_path.name + ".tmp")
    csv_temp_path = csv_path.with_name(csv_path.name + ".tmp")

    try:
        json_temp_path.write_text(json_content, encoding="utf-8")
        csv_temp_path.write_text(csv_content, encoding="utf-8")

        json_temp_path.replace(json_path)
        csv_temp_path.replace(csv_path)

    except Exception:
        json_temp_path.unlink(missing_ok=True)
        csv_temp_path.unlink(missing_ok=True)
        raise

    return {
        "json_path": json_path,
        "csv_path": csv_path,
    }
