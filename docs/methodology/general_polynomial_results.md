# General Polynomial Analysis Pipeline: Results and Validation

## 1. Introduction

This document records the demonstration results and validation methodology for Module 03.

The module identifies rational roots of integer-coefficient polynomials, determines multiplicities, generates visualizations, exports structured data, and preserves execution archives.

## 2. Demonstration Polynomial

The demonstration input is:

\[
P(x)=x^3-4x^2+5x-2.
\]

Its coefficient representation is:

```python
[1, -4, 5, -2]
```

The coefficients are supplied in descending order of powers.

## 3. Exact Mathematical Result

The exact factorization is:

\[
\boxed{P(x)=(x-1)^2(x-2)}
\]

Therefore:

| Distinct root | Multiplicity |
|---:|---:|
| 1 | 2 |
| 2 | 1 |

The total number of roots counted with multiplicity is three, consistent with the degree of the polynomial.

The rational-root extraction is complete because no positive-degree polynomial factor remains.

## 4. Generated Artifacts

Every successful execution generates five principal artifacts.

| Artifact | Format | Purpose |
|---|---|---|
| Polynomial plot | PNG | Static visualization. |
| Interactive plot | HTML | Interactive visualization. |
| Mathematical results | JSON | Structured analysis. |
| Tabular results | CSV | Root and multiplicity records. |
| Consolidated report | HTML | Analysis and visualizations. |

The artifacts are stored under the individual execution archive:

```text
outputs/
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

## 5. JSON Validation

The JSON export is checked for:

- Correct polynomial degree.
- Correct completeness status.
- Correct number of distinct rational roots.
- Exact numerator and denominator values.
- Correct multiplicities.

The expected exact roots are \(1/1\) and \(2/1\), with multiplicities two and one.

## 6. CSV Validation

The expected root records are:

| `root_exact` | `multiplicity` |
|---|---:|
| `1/1` | 2 |
| `2/1` | 1 |

The integration test reads the exported CSV using Python's `csv.DictReader` and verifies these values.

## 7. HTML Report Validation

The consolidated report is checked for:

- The title `General Polynomial Analysis Report`.
- Embedded PNG image data.
- A relative reference to the interactive HTML plot.

The expected relative reference is:

```text
../html/polynomial_plot.html
```

## 8. Execution Archive Validation

Each execution receives a separate archive containing:

```text
run_<timestamp>_<unique_id>/
├── input.json
├── execution_metadata.json
└── outputs/
```

The input file preserves the coefficients and plotting resolution.

The metadata records the run identifier, timestamps, status, environment information, output paths, and integrity checksums.

The verifier checks the input and five principal generated artifacts.

The shared operational log and archive metadata are excluded from the output checksum comparison.

## 9. Consecutive Execution Experiment

Two consecutive executions were performed using the same demonstration polynomial.

The observed run identifiers were:

```text
run_20261226_134730_f2f4fc35
run_20261226_134735_4763408f
```

The executions created separate archive directories and separate output trees.

The previously observed verification results were:

| Integrity item | First execution | Second execution |
|---|---|---|
| Input | valid | valid |
| PNG | valid | valid |
| Interactive HTML | valid | valid |
| JSON | valid | valid |
| CSV | valid | valid |
| HTML report | valid | valid |
| Overall archive | verified | verified |

The first archive was checked after the second execution. Its artifacts remained available and passed checksum verification.

This experiment provides evidence that consecutive executions do not automatically overwrite one another's generated artifacts.

## 10. Automated Testing

The project uses `pytest` for unit and integration testing.

Relevant test modules include:

- `test_rational_root_candidates.py`
- `test_synthetic_division.py`
- `test_rational_polynomial_solver.py`
- `test_polynomial_evaluator.py`
- `test_polynomial_analysis.py`
- `test_general_data_export.py`
- `test_general_polynomial_plots.py`
- `test_general_polynomial_report.py`
- `test_run_archive.py`
- `test_general_polynomial_pipeline.py`

The tests cover mathematical correctness, exports, visualizations, report generation, logging, archive creation, checksum generation, and integrity verification.

The regression test `test_consecutive_runs_preserve_independent_outputs` checks that two successive executions have separate run identifiers and artifact paths, that the first execution's files remain unchanged, and that both archives pass verification.

The targeted pipeline and archive test modules previously reported 22 passing tests before the consecutive-execution regression test was added. The user subsequently reported that the regression test and associated tests passed. No new aggregate test count is asserted here.

## 11. Interpretation

The demonstration confirms that the implemented algorithm extracts the repeated rational root and the remaining rational root for the selected cubic polynomial.

The exports preserve the mathematical results in structured formats. The report combines the analysis and visualizations.

The consecutive-execution experiment demonstrates separate output storage and successful checksum verification for both tested runs.

These results validate the demonstrated workflow. They do not prove universal correctness for all polynomial inputs or guarantee bit-for-bit reproducibility across different software environments.

## 12. Future Validation

Further tests should include:

1. Polynomials with zero roots.
2. Negative rational roots.
3. Non-integer rational roots.
4. Multiple distinct repeated rational roots.
5. Remaining irrational and complex factors.
6. Large integer coefficients.
7. High-degree polynomials.
8. Numerical residuals for poorly scaled polynomials.
9. Reproduction under a separately installed dependency environment.

## 13. Conclusion

The demonstration polynomial has the exact factorization:

\[
\boxed{x^3-4x^2+5x-2=(x-1)^2(x-2)}
\]

The pipeline generates structured exports, visualizations, and a consolidated report. Its run-specific archive architecture and SHA-256 verification provide independently inspectable records of successive executions.