"""Export validated quadratic solver results to JSON and CSV."""

import csv
import json
import math
import os
import tempfile
from numbers import Integral, Real
from pathlib import Path


def _serialize_finite_float(value):
    """Convert a numeric value to a strict-JSON-safe float and status."""
    try:
        number = float(value)
    except OverflowError:
        return None, "negative_overflow" if value < 0 else "positive_overflow"
    except (TypeError, ValueError) as exc:
        raise ValueError("Value cannot be represented as a numerical float.") from exc

    if math.isnan(number):
        return None, "not_a_number"
    if math.isinf(number):
        return None, "positive_overflow" if number > 0 else "negative_overflow"
    if number == 0.0:
        return 0.0, "zero"
    return number, "finite"


def _serialize_root(root):
    """Normalize a real or complex root into finite real and imaginary parts."""
    if isinstance(root, bool) or not isinstance(root, (Real, complex)):
        raise TypeError("Quadratic roots must be real or complex numbers.")

    try:
        value = complex(root)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Root cannot be represented as a finite complex number.") from exc

    if not math.isfinite(value.real) or not math.isfinite(value.imag):
        raise ValueError("Quadratic roots must have finite real and imaginary parts.")

    return {"real": value.real, "imaginary": value.imag}


def _validate_exact_discriminant(value):
    """Validate the optional exact rational discriminant representation."""
    if value is None:
        return None

    if not isinstance(value, dict):
        raise TypeError("discriminant_exact must be a dictionary or None.")

    if not {"numerator", "denominator"}.issubset(value):
        raise ValueError("discriminant_exact needs numerator and denominator.")

    numerator = value["numerator"]
    denominator = value["denominator"]

    for name, item in (("numerator", numerator), ("denominator", denominator)):
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise TypeError(f"Exact discriminant {name} must be an integer.")

    if denominator == 0:
        raise ValueError("Exact discriminant denominator cannot be zero.")

    return {"numerator": int(numerator), "denominator": int(denominator)}


def _prepare_export_data(result):
    """Validate and normalize all fields before any output file is touched."""
    if not isinstance(result, dict):
        raise TypeError("result must be a dictionary.")

    required = {"coefficients", "discriminant", "classification", "roots", "residuals"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing result fields: {sorted(missing)}")

    coefficients = result["coefficients"]
    if not isinstance(coefficients, (list, tuple)) or len(coefficients) != 3:
        raise ValueError("coefficients must contain exactly three values.")

    normalized_coefficients = []
    for value in coefficients:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("Coefficients must be real numbers, excluding booleans.")
        number, status = _serialize_finite_float(value)
        if status not in {"finite", "zero"}:
            raise ValueError("Coefficients must be finite and representable as floats.")
        normalized_coefficients.append(number)

    a, b, c = normalized_coefficients
    if a == 0:
        raise ValueError("The leading coefficient cannot be zero.")

    classification = result["classification"]
    if not isinstance(classification, str) or not classification.strip():
        raise ValueError("classification must be a non-empty string.")

    roots = result["roots"]
    if not isinstance(roots, (list, tuple)) or len(roots) != 2:
        raise ValueError("roots must contain exactly two values.")
    normalized_roots = [_serialize_root(root) for root in roots]

    residuals = result["residuals"]
    if not isinstance(residuals, (list, tuple)) or len(residuals) != 2:
        raise ValueError("residuals must contain exactly two values.")

    normalized_residuals = []
    residual_status = []
    for residual in residuals:
        if isinstance(residual, bool) or not isinstance(residual, Real):
            raise TypeError("Residuals must be real numbers, excluding booleans.")
        if residual < 0:
            raise ValueError("Residuals cannot be negative.")
        value, status = _serialize_finite_float(residual)
        normalized_residuals.append(value)
        residual_status.append(status)

    discriminant, discriminant_status = _serialize_finite_float(
        result["discriminant"]
    )
    exact = _validate_exact_discriminant(result.get("discriminant_exact"))

    return {
        "equation": {"a": a, "b": b, "c": c},
        "discriminant": discriminant,
        "discriminant_status": discriminant_status,
        "discriminant_exact": exact,
        "classification": classification,
        "roots": normalized_roots,
        "residuals": normalized_residuals,
        "residual_status": residual_status,
    }


def export_quadratic_results(result, output_directory):
    """
    Export quadratic results to JSON and CSV.

    Both files are fully serialized before temporary files are written.
    Each destination is replaced only after both temporary files exist.
    """
    export_data = _prepare_export_data(result)

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)

    json_path = destination / "quadratic_analysis.json"
    csv_path = destination / "quadratic_analysis.csv"

    json_content = json.dumps(
        export_data, indent=4, allow_nan=False
    ) + "\n"

    fields = [
        "a", "b", "c", "discriminant",
        "discriminant_exact_numerator", "discriminant_exact_denominator",
        "classification",
        "root_1_real", "root_1_imaginary",
        "root_2_real", "root_2_imaginary",
        "residual_1", "residual_2",
        "residual_1_status", "residual_2_status",
    ]

    exact = export_data["discriminant_exact"] or {}
    row = {
        "a": export_data["equation"]["a"],
        "b": export_data["equation"]["b"],
        "c": export_data["equation"]["c"],
        "discriminant": export_data["discriminant"],
        "discriminant_exact_numerator": exact.get("numerator", ""),
        "discriminant_exact_denominator": exact.get("denominator", ""),
        "classification": export_data["classification"],
        "root_1_real": export_data["roots"][0]["real"],
        "root_1_imaginary": export_data["roots"][0]["imaginary"],
        "root_2_real": export_data["roots"][1]["real"],
        "root_2_imaginary": export_data["roots"][1]["imaginary"],
        "residual_1": export_data["residuals"][0],
        "residual_2": export_data["residuals"][1],
        "residual_1_status": export_data["residual_status"][0],
        "residual_2_status": export_data["residual_status"][1],
    }

    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
    csv_content = buffer.getvalue()

    temporary_paths = []
    try:
        for target, content in (
            (json_path, json_content),
            (csv_path, csv_content),
        ):
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=destination,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_paths.append(Path(file.name))
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

        os.replace(temporary_paths[0], json_path)
        temporary_paths.pop(0)
        os.replace(temporary_paths[0], csv_path)
        temporary_paths.pop(0)

    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    return json_path, csv_path
