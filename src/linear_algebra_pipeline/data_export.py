"""
JSON and CSV export utilities for the linear algebra pipeline.

JSON preserves the complete nested numerical result structure.
CSV provides a flattened, spreadsheet-friendly representation.

Complex values are explicitly represented by real and imaginary parts.
NumPy arrays retain their shape and dtype in JSON.
"""

from __future__ import annotations

import csv
import json
import math

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def to_json_compatible(value: Any) -> Any:
    """
    Recursively convert supported Python and NumPy objects into JSON data.

    Arrays retain their shape and dtype. Complex numbers retain both
    components. Non-finite floating-point values are represented explicitly
    rather than being emitted as non-standard JSON NaN or Infinity tokens.
    """
    if isinstance(value, np.ndarray):
        return {
            "__type__": "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": to_json_compatible(value.tolist()),
        }

    if isinstance(value, np.generic):
        return to_json_compatible(value.item())

    if isinstance(value, complex):
        return {
            "__type__": "complex",
            "real": to_json_compatible(float(value.real)),
            "imag": to_json_compatible(float(value.imag)),
        }

    if isinstance(value, float):
        if math.isnan(value):
            return {"__type__": "non_finite_float", "value": "NaN"}
        if math.isinf(value):
            return {
                "__type__": "non_finite_float",
                "value": "Infinity" if value > 0 else "-Infinity",
            }
        return value

    if isinstance(value, (str, int, bool)) or value is None:
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [to_json_compatible(item) for item in value]

    raise TypeError(
        f"Unsupported object for JSON export: {type(value).__name__}"
    )


def write_json(
    data: Any,
    output_path: str | Path,
) -> Path:
    """
    Write complete JSON-compatible data atomically.

    A temporary file is written first. The final path is replaced only
    after serialization and writing complete successfully.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    compatible_data = to_json_compatible(data)

    temporary_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                compatible_data,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path


def _csv_value(value: Any) -> str:
    """Convert a nested value into a safe CSV cell."""
    compatible = to_json_compatible(value)

    if isinstance(compatible, (dict, list)):
        return json.dumps(
            compatible,
            ensure_ascii=False,
            allow_nan=False,
        )

    if compatible is None:
        return ""

    return str(compatible)


def flatten_for_csv(
    value: Any,
    prefix: str = "",
) -> list[dict[str, str]]:
    """
    Flatten nested results into path, value-type and value records.

    Arrays and dictionaries are stored as compact JSON cells. This avoids
    creating thousands of ambiguous CSV columns for matrix elements.
    """
    rows = []

    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_for_csv(item, child_path))

    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            child_path = f"{prefix}[{index}]"
            rows.extend(flatten_for_csv(item, child_path))

    else:
        if isinstance(value, np.ndarray):
            value_type = f"ndarray:{value.dtype}:{value.shape}"
        elif isinstance(value, np.generic):
            value_type = type(value).__name__
        else:
            value_type = type(value).__name__

        rows.append({
            "path": prefix,
            "value_type": value_type,
            "value": _csv_value(value),
        })

    return rows


def write_csv(
    data: Any,
    output_path: str | Path,
) -> Path:
    """Write flattened numerical results as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = flatten_for_csv(data)

    temporary_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["path", "value_type", "value"],
            )

            writer.writeheader()
            writer.writerows(rows)

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path


def export_demonstrations(
    results: dict[str, Any],
    output_directory: str | Path,
    run_id: str,
) -> dict[str, Any]:
    """
    Export one complete JSON result and one flattened CSV result.

    Returns paths and basic export statistics.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    json_path = output_directory / f"{run_id}_results.json"
    csv_path = output_directory / f"{run_id}_results.csv"

    write_json(results, json_path)
    write_csv(results, csv_path)

    return {
        "json_path": json_path,
        "csv_path": csv_path,
        "json_size_bytes": json_path.stat().st_size,
        "csv_size_bytes": csv_path.stat().st_size,
        "csv_record_count": len(flatten_for_csv(results)),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
