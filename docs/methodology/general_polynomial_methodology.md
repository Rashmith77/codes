# General Polynomial Analysis Pipeline: Methodology

## 1. Introduction

This document describes the mathematical and computational methodology implemented in Module 03 of the Mathematical Computing Laboratory.

The module extracts rational roots from polynomials with integer coefficients, determines root multiplicities, performs numerical verification, generates visualizations, exports structured data, and creates reproducible execution archives.

The implementation combines exact arithmetic, numerical computation, automated testing, and file-integrity verification.

## 2. Mathematical Objective

Consider a polynomial

\[
P(x)=a_nx^n+a_{n-1}x^{n-1}+\cdots+a_1x+a_0.
\]

The input coefficients are supplied in descending order of powers.

The objectives are to:

1. Identify rational roots.
2. Determine their multiplicities.
3. Extract verified rational factors.
4. Calculate numerical residuals.
5. Return the remaining polynomial factor.
6. Determine whether rational-root extraction is complete.

The implementation does not claim to calculate every irrational or complex root.

## 3. Software Architecture

| Module | Responsibility |
|---|---|
| `rational_root_candidates.py` | Generate candidates using the Rational Root Theorem. |
| `synthetic_division.py` | Perform synthetic polynomial division. |
| `rational_polynomial_solver.py` | Extract rational roots using exact arithmetic. |
| `polynomial_evaluator.py` | Evaluate polynomials using Horner's method. |
| `polynomial_analysis.py` | Coordinate mathematical analysis. |
| `general_polynomial_plots.py` | Generate PNG and interactive HTML plots. |
| `general_data_export.py` | Export JSON and CSV results. |
| `general_polynomial_report.py` | Generate the consolidated HTML report. |
| `pipeline_logger.py` | Configure execution logging. |
| `run_archive.py` | Create and verify execution archives. |
| `run_polynomial_analysis.py` | Coordinate the complete pipeline. |

Python's `Fraction` type preserves exact rational values during root extraction.

## 4. Input Validation

The pipeline validates the plotting resolution before starting an execution.

The parameter `num_points`:

- Must be an integer.
- Must not be a Boolean.
- Must be at least two.

Invalid values raise `TypeError` or `ValueError`.

The mathematical analysis module independently validates polynomial coefficients.

## 5. Mathematical Workflow

The mathematical analysis follows these stages:

1. Validate polynomial coefficients.
2. Normalize the polynomial representation.
3. Extract roots at zero, when present.
4. Generate rational-root candidates.
5. Test candidates using exact arithmetic.
6. Extract verified roots through synthetic division.
7. Repeat extraction to identify multiplicities.
8. Evaluate extracted roots numerically.
9. Return the remaining polynomial factor.
10. Construct the analysis result.

The Rational Root Theorem restricts the possible rational roots to a finite candidate set.

Exact arithmetic establishes whether a candidate is a root. Numerical residuals provide additional computational verification.

## 6. Visualization and Data Export

The exact rational roots are converted to floating-point values for plotting. This conversion does not replace the exact values in the mathematical analysis.

The pipeline generates:

### Static visualization

A PNG figure using `plot_general_polynomial_png()`.

### Interactive visualization

An interactive HTML figure using `plot_general_polynomial_html()`.

### Structured data

JSON containing structured analysis results and exact rational representations, and CSV containing distinct roots and their multiplicities.

### Consolidated report

An HTML report containing mathematical results, an embedded PNG, and a relative link to the interactive visualization.

## 7. Execution Archive Architecture

Every successful or failed pipeline invocation receives a unique run identifier.

The identifier combines a UTC timestamp with a UUID-derived suffix.

Archives are created under:

```text
data/raw/polynomial_runs/
```

A typical execution has this structure:

```text
run_<timestamp>_<unique_id>/
├── input.json
├── execution_metadata.json
└── outputs/
    ├── figures/
    │   └── polynomial_plot.png
    ├── html/
    │   └── polynomial_plot.html
    ├── data/
    │   ├── polynomial_analysis.json
    │   └── polynomial_analysis.csv
    └── reports/
        └── polynomial_analysis_report.html
```

The original input is preserved in `input.json`.

The metadata records:

- Run identifier.
- Creation and completion timestamps.
- Execution status.
- Python version.
- Platform information.
- Selected package versions.
- Git commit, when available.
- Output paths.
- Integrity checksums.
- Exception information, when applicable.

The selected packages currently recorded are NumPy, SciPy, Matplotlib, and Plotly.

## 8. Run-Specific Output Storage

The orchestrator creates a separate `outputs` directory inside every execution archive.

The output directories are:

```text
outputs/
├── figures/
├── html/
├── data/
└── reports/
```

This prevents consecutive executions from automatically overwriting generated artifacts from earlier executions.

The operational log remains shared:

```text
logs/polynomial_analysis.log
```

The log records activity across executions. It is intentionally not treated as a run-specific artifact.

The metadata file is updated during execution, so the archive is immutable with respect to output-path separation, not strictly immutable at the filesystem level.

## 9. Execution Lifecycle

The pipeline follows this sequence:

1. Validate plotting resolution.
2. Configure the operational logger.
3. Create a unique execution archive.
4. Save the original input.
5. Record environment metadata.
6. Create run-specific output directories.
7. Perform mathematical analysis.
8. Generate the PNG visualization.
9. Generate the interactive HTML visualization.
10. Export JSON and CSV data.
11. Generate the consolidated report.
12. Update execution metadata and calculate output checksums.
13. Verify archived input and generated outputs.
14. Return the analysis and output paths.

## 10. SHA-256 Integrity Verification

The archive system uses SHA-256 checksums to detect changes to archived files.

For a file \(F\), its checksum is:

\[
H_F=\operatorname{SHA256}(F).
\]

During verification, the checksum is recalculated:

\[
H'_F=\operatorname{SHA256}(F_{\mathrm{current}}).
\]

If

\[
H'_F=H_F,
\]

the file passes the checksum comparison.

The function `_calculate_sha256()` reads files in chunks of 1 MiB, avoiding the need to load an entire large file into memory.

### Input checksum

The checksum of `input.json` is calculated when the archive is created and stored in:

```text
integrity.input_sha256
```

### Output checksums

Checksums for generated artifacts are stored in:

```text
integrity.outputs_sha256
```

The PNG, interactive HTML, JSON, CSV, and consolidated report are checked.

The following are excluded:

- `archive_metadata`: metadata cannot verify its own checksum.
- `archive_input`: the input has a separate checksum field.
- `log`: the operational log is shared across executions.

### Verification statuses

| Status | Meaning |
|---|---|
| `valid` | File exists and checksum matches. |
| `modified` | File exists but checksum differs. |
| `missing` | File does not exist. |
| `unverifiable` | File exists but its expected checksum is unavailable. |

The overall archive status is `verified` only when all included input and output checks pass.

## 11. Metadata and Failure Handling

Metadata is written through a temporary JSON file and then replaced using `Path.replace()`.

This reduces the risk of leaving partially written metadata.

The normal execution status transition is:

```text
started → completed
```

Integrity verification is a separate result:

```text
completed → verified
```

If an exception occurs, the orchestrator:

1. Records the exception in the operational log.
2. Attempts to mark the archive as failed.
3. Records the exception type and message.
4. Re-raises the original exception.

A failure to update the archive is also logged.

## 12. Testing Methodology

The implementation uses `pytest`.

Mathematical tests cover:

- Candidate generation.
- Synthetic division.
- Exact rational-root extraction.
- Multiplicity detection.
- Polynomial evaluation.
- Numerical residuals.
- Remaining polynomial factors.

Integration tests cover:

- Generated PNG and HTML files.
- JSON and CSV exports.
- HTML report contents.
- Execution logs.
- Archive creation.
- Successful and failed execution states.

Archive tests additionally cover:

- Unique run directories.
- Input checksum generation.
- Output checksum generation.
- Modified input detection.
- Modified output detection.
- Missing output detection.
- Verification of untouched archives.

The consecutive-execution regression test checks that two executions have different identifiers and output paths, that the first execution's files remain unchanged after the second, and that both archives independently pass integrity verification.

## 13. Reproducibility Considerations

The archive preserves the original input, plotting resolution, selected environment information, and Git commit when available.

However, this does not guarantee bit-for-bit reproduction on every machine.

Potential differences include operating systems, numerical libraries, plotting backends, and package versions.

The current implementation records selected package versions rather than a complete dependency lock file or source-code snapshot.

A future extension could archive a complete dependency specification and additional numerical configuration.

## 14. Limitations

1. The mathematical solver targets rational-root extraction for integer-coefficient polynomials.
2. It does not claim to find all irrational or complex roots.
3. Numerical residuals supplement exact arithmetic; they are not mathematical proofs.
4. The shared operational log is not independently checksummed per execution.
5. SHA-256 comparison does not provide a digital signature or protect against an attacker who can modify both a file and its stored checksum.
6. Environment metadata is not a complete software environment snapshot.
7. Run-specific directories prevent automatic overwriting by subsequent executions, but do not prevent manual modification or deletion.

## 15. Conclusion

The pipeline combines exact polynomial analysis, numerical verification, structured exports, visualization, reporting, execution archival, and SHA-256 integrity checks.

Its run-specific output architecture makes consecutive executions independently inspectable and protects earlier generated artifacts from automatic overwriting.