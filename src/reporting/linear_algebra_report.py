"""
Comprehensive HTML report generator for the linear algebra project.

Includes:
- Mathematical verification summary
- Demonstration results for all available groups
- Embedded static PNG figures
- Links to interactive Plotly visualizations
- Reproducibility metadata
- Expandable machine-readable result details
"""

from __future__ import annotations

import base64
import html
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import matplotlib
import plotly


def _json_default(value: Any) -> Any:
    """Convert common scientific Python objects into JSON-compatible values."""

    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {
                "real": value.real.tolist(),
                "imaginary": value.imag.tolist(),
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        return {
            "values": value.tolist(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, complex):
        return {
            "real": value.real,
            "imaginary": value.imag,
        }

    if isinstance(value, (set, tuple)):
        return list(value)

    return str(value)


def _safe_json(data: Any) -> str:
    """Serialize data with indentation and safe HTML embedding."""

    return (
        json.dumps(
            data,
            indent=2,
            default=_json_default,
            ensure_ascii=False,
        )
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _read_image_as_base64(path: Path) -> str:
    """Read a PNG image and encode it for embedding in HTML."""

    if not path.exists():
        raise FileNotFoundError(f"Figure not found: {path}")

    if path.suffix.lower() != ".png":
        raise ValueError(f"Expected a PNG figure: {path}")

    return base64.b64encode(path.read_bytes()).decode("ascii")


def _relative_link(target: Path, report_directory: Path) -> str:
    """Create a relative link from the report to another artifact."""

    if not target.exists():
        raise FileNotFoundError(f"Linked artifact not found: {target}")

    return Path(
        __import__("os").path.relpath(
            target.resolve(),
            report_directory.resolve(),
        )
    ).as_posix()


def _format_summary(summary: dict[str, Any]) -> str:
    """Render the mathematical verification summary."""

    total = int(summary.get("total_checks", 0))
    passed = int(summary.get("passed_checks", 0))
    failed = int(summary.get("failed_checks", 0))
    all_passed = bool(summary.get("all_passed", False))

    status = "PASS" if all_passed else "REVIEW REQUIRED"
    status_class = "success" if all_passed else "warning"

    return f"""
    <section class="summary">
      <h2>Mathematical verification</h2>
      <div class="status {status_class}">{status}</div>
      <div class="metrics">
        <div class="metric">
          <span class="metric-value">{total}</span>
          <span class="metric-label">Total checks</span>
        </div>
        <div class="metric">
          <span class="metric-value">{passed}</span>
          <span class="metric-label">Passed</span>
        </div>
        <div class="metric">
          <span class="metric-value">{failed}</span>
          <span class="metric-label">Failed</span>
        </div>
      </div>
    </section>
    """


def generate_linear_algebra_report(
    results: dict[str, Any],
    output_path: str | Path,
    figure_paths: dict[str, str | Path],
    interactive_paths: dict[str, str | Path],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Generate a complete HTML report.

    Parameters
    ----------
    results:
        Output from run_all_demonstrations().
    output_path:
        Destination HTML report path.
    figure_paths:
        Mapping containing 'transformations' and
        'quantum_quadratic_forms' PNG paths.
    interactive_paths:
        Mapping containing 'transformations' and
        'quantum_quadratic_forms' HTML paths.
    metadata:
        Optional run metadata.
    """

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        summary = results["verification"]["summary"]
        demonstrations = results["demonstrations"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Unexpected results structure. Expected verification.summary "
            "and demonstrations."
        ) from exc

    required_names = {"transformations", "quantum_quadratic_forms"}

    for name in required_names:
        if name not in figure_paths:
            raise ValueError(f"Missing PNG figure path: {name}")
        if name not in interactive_paths:
            raise ValueError(f"Missing interactive HTML path: {name}")

    figure_transformations = Path(
        figure_paths["transformations"]
    ).resolve()

    figure_quantum = Path(
        figure_paths["quantum_quadratic_forms"]
    ).resolve()

    interactive_transformations = Path(
        interactive_paths["transformations"]
    ).resolve()

    interactive_quantum = Path(
        interactive_paths["quantum_quadratic_forms"]
    ).resolve()

    image_transformations = _read_image_as_base64(
        figure_transformations
    )

    image_quantum = _read_image_as_base64(
        figure_quantum
    )

    transformation_link = _relative_link(
        interactive_transformations,
        output_path.parent,
    )

    quantum_link = _relative_link(
        interactive_quantum,
        output_path.parent,
    )

    generated_at = datetime.now(timezone.utc).isoformat()

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "plotly": plotly.__version__,
        "generated_at_utc": generated_at,
    }

    if metadata:
        environment["run_metadata"] = metadata

    group_sections = []

    for group_name, group_data in demonstrations.items():
        if group_name in {"verification", "summary"}:
            continue

        title = html.escape(
            str(group_name).replace("_", " ").title()
        )

        group_json = html.escape(_safe_json(group_data))

        group_sections.append(
            f"""
            <details class="group">
              <summary>{title}</summary>
              <pre>{group_json}</pre>
            </details>
            """
        )

    full_results_json = html.escape(_safe_json(results))
    environment_json = html.escape(_safe_json(environment))

    html_document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Comprehensive Linear Algebra Research Report</title>

<style>
:root {{
  font-family: Arial, Helvetica, sans-serif;
  color: #20242b;
  background: #f4f6f9;
}}

body {{
  margin: 0;
  line-height: 1.65;
}}

header {{
  background: #172b4d;
  color: white;
  padding: 42px 7%;
}}

header h1 {{
  margin: 0 0 8px;
  font-size: 2.1rem;
}}

header p {{
  margin: 0;
  color: #dce5f2;
}}

main {{
  max-width: 1150px;
  margin: 30px auto;
  padding: 0 22px 50px;
}}

section {{
  background: white;
  padding: 25px;
  margin-bottom: 25px;
  border-radius: 10px;
  box-shadow: 0 2px 9px rgba(0,0,0,0.06);
}}

h2 {{
  color: #172b4d;
  margin-top: 0;
}}

h3 {{
  color: #263b5e;
}}

.summary {{
  text-align: center;
}}

.status {{
  display: inline-block;
  padding: 5px 16px;
  border-radius: 20px;
  font-weight: bold;
  margin: 8px;
}}

.success {{
  background: #d9f4e3;
  color: #176b39;
}}

.warning {{
  background: #fff0cf;
  color: #805600;
}}

.metrics {{
  display: flex;
  justify-content: center;
  gap: 50px;
  flex-wrap: wrap;
  margin-top: 20px;
}}

.metric {{
  display: flex;
  flex-direction: column;
}}

.metric-value {{
  font-size: 2rem;
  font-weight: bold;
}}

.metric-label {{
  color: #687386;
}}

.figure {{
  width: 100%;
  height: auto;
  border: 1px solid #e1e5eb;
  border-radius: 6px;
}}

a {{
  color: #145bb5;
  overflow-wrap: anywhere;
}}

details.group, details.raw {{
  border: 1px solid #dce2ea;
  border-radius: 7px;
  padding: 13px 16px;
  margin: 12px 0;
  background: #fafbfd;
}}

summary {{
  cursor: pointer;
  font-weight: bold;
  color: #263b5e;
}}

pre {{
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  max-height: 600px;
  overflow: auto;
  background: #f0f2f5;
  padding: 15px;
  border-radius: 5px;
  font-size: 0.84rem;
}}

footer {{
  text-align: center;
  color: #687386;
  padding: 25px;
}}
</style>
</head>

<body>

<header>
  <h1>Comprehensive Linear Algebra Research Report</h1>
  <p>Mathematical demonstrations, numerical verification, transformations,
  quantum states, and quadratic forms.</p>
</header>

<main>

<section>
  <h2>1. Project overview</h2>
  <p>
    This report collects the numerical demonstrations and verification
    results generated by the linear algebra pipeline. The report preserves
    the computed outputs so that they can be inspected and independently
    reviewed.
  </p>
  <p>
    The results shown here are computational demonstrations. Their
    verification checks test the stated numerical identities and properties;
    they do not by themselves establish general mathematical theorems.
  </p>
</section>

{_format_summary(summary)}

<section>
  <h2>2. Static scientific figures</h2>

  <h3>2.1 Transformation dashboard</h3>
  <img class="figure"
       src="data:image/png;base64,{image_transformations}"
       alt="Linear algebra transformation dashboard">

  <h3>2.2 Quantum states and quadratic forms</h3>
  <img class="figure"
       src="data:image/png;base64,{image_quantum}"
       alt="Quantum states and quadratic forms dashboard">
</section>

<section>
  <h2>3. Interactive visualizations</h2>

  <h3>3.1 Interactive transformations</h3>
  <p>
    <a href="{html.escape(transformation_link, quote=True)}">
      Open interactive transformation dashboard
    </a>
  </p>

  <h3>3.2 Interactive quantum states and quadratic forms</h3>
  <p>
    <a href="{html.escape(quantum_link, quote=True)}">
      Open interactive quantum and quadratic-form dashboard
    </a>
  </p>
</section>

<section>
  <h2>4. Demonstration results</h2>
  <p>
    Expand a section to inspect the numerical inputs, computed outputs,
    and verification data for that demonstration group.
  </p>
  {''.join(group_sections)}
</section>

<section>
  <h2>5. Reproducibility and software environment</h2>
  <pre>{environment_json}</pre>
</section>

<section>
  <h2>6. Complete machine-readable results</h2>
  <p>
    The complete demonstration output is included below for inspection.
  </p>
  <details class="raw">
    <summary>Expand complete result data</summary>
    <pre>{full_results_json}</pre>
  </details>
</section>

</main>

<footer>
  Generated by the mathematical-computing-lab linear algebra pipeline.
</footer>

</body>
</html>
"""

    output_path.write_text(
        html_document,
        encoding="utf-8",
    )

    return output_path
