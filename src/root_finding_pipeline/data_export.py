"""Export root-finding comparison results to JSON and CSV."""

import csv
import json
from dataclasses import asdict
from pathlib import Path


def export_comparison_json(comparison, output_path):
    """Export complete comparison results, including histories, to JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    data = {
        name: asdict(item)
        for name, item in comparison.items()
    }

    with destination.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)

    return destination


def export_comparison_csv(comparison, output_path):
    """Export standardized method metrics to CSV."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "method",
        "root",
        "absolute_error",
        "absolute_residual",
        "iterations",
        "function_evaluations",
        "derivative_evaluations",
        "converged",
        "status",
    ]

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for item in comparison.values():
            writer.writerow({
                field: getattr(item, field)
                for field in fieldnames
            })

    return destination
