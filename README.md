# Mathematical Computing Laboratory

A structured scientific-computing project for learning and implementing mathematical methods using Python.

## Project Goals

- Convert mathematical problems into computational algorithms.
- Implement reusable, well-documented Python functions.
- Understand numerical accuracy and floating-point limitations.
- Verify results using analytical solutions and residuals.
- Write automated tests using pytest.
- Generate scientific figures and interactive visualizations.
- Export numerical data and generate analysis reports.

## Modules

### Module 01 — Matrix Operations

- Matrix addition and subtraction
- Matrix multiplication
- Determinant calculation
- Matrix inversion
- Input validation and singular-matrix handling

### Module 02 — Quadratic Equation Solver

Solves equations of the form:

\[
ax^2+bx+c=0,\quad a\ne0
\]

Features:

- Coefficient validation
- Discriminant calculation
- Real and complex root classification
- Numerically stable real-root calculation
- High-precision intermediate arithmetic
- Absolute and normalized residual verification
- Automated tests

### Module 03 — Higher-Degree Polynomial Equations

Implements exact rational-root extraction for polynomials with integer coefficients.

Features:
- Rational Root Theorem and candidate generation
- Exact rational arithmetic using fractions
- Synthetic division and zero-root extraction
- Repeated roots and multiplicity analysis
- Polynomial evaluation using Horner's method
- Numerical residual verification
- Identification of unresolved polynomial factors
- PNG and interactive Plotly visualizations
- JSON and CSV exports
- HTML analysis reports
- Unique execution archives and environment metadata
- SHA-256 input and output integrity verification

**Limitation:** This module extracts rational roots exactly. It does not claim to find every irrational or complex root.

## Project Structure

```text
mathematical-computing-lab/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── algorithms/
│   ├── methodology/
│   └── theory/
├── logs/
├── notebooks/
├── results/
│   ├── figures/
│   ├── html/
│   ├── reports/
│   └── tables/
├── src/
│   ├── polynomial/
│   ├── reporting/
│   └── visualization/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Development environment: Python 3.13.

```bash
git clone https://github.com/Rashmith77/codes.git mathematical-computing-lab
cd mathematical-computing-lab

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Run the Quadratic Solver

```bash
python -m src.polynomial.run_quadratic_analysis
```

## Run the Higher-Degree Polynomial Analysis

```bash
python -m src.polynomial.run_polynomial_analysis
```

## Run Tests

```bash
python -m pytest -v
```

Latest recorded test result: **180 passed**.

## Generated Outputs

The pipelines generate the following outputs:

- `data/processed/` — JSON and CSV numerical results (local runtime output).
- `data/raw/polynomial_runs/` — Run-specific inputs, metadata and archived outputs.
- `results/figures/` — PNG figures.
- `results/html/` — Interactive Plotly visualizations.
- `results/reports/` — HTML analysis reports.
- `logs/` — Execution logs (local runtime output).

Runtime data, archives and logs are excluded from Git tracking.

## Documentation

### Central index
- [Theory Index](docs/theory.md)

### Module 02 — Quadratic Equations
- [Theory](docs/theory/quadratic_equations.md)
- [Algorithm](docs/algorithms/quadratic_solver_algorithm.md)
- [Methodology](docs/methodology/quadratic_solver_methodology.md)
- [Results](docs/methodology/quadratic_solver_results.md)

### Module 03 — Higher-Degree Polynomial Equations
- [Theory](docs/theory/general_polynomial_equations.md)
- [Algorithm](docs/algorithms/general_polynomial_algorithm.md)
- [Methodology](docs/methodology/general_polynomial_methodology.md)
- [Results](docs/methodology/general_polynomial_results.md)

## Development Philosophy

1. Mathematical correctness.
2. Numerical reliability.
3. Readable and reusable code.
4. Input validation and error handling.
5. Automated testing.
6. Reproducibility.
7. Scientific interpretation.

## Complete Learning and Development Roadmap

We will progressively implement the following mathematical and computational modules:

1. Matrix Operations
2. Polynomial Equation Solver
3. Higher-Degree Polynomial Equations
4. Numerical Root-Finding Methods
5. Systems of Linear Equations
6. Eigenvalues and Eigenvectors
7. Differential Equations
8. Fourier and Laplace Transforms
9. Numerical Integration and Differentiation
10. Computational Physics Applications

Each module will include:

- Mathematical theory and derivations
- Algorithm design and pseudocode
- Reusable, documented Python implementation
- Input validation and error handling
- Automated tests and numerical verification
- Raw and processed data where applicable
- PNG figures and interactive HTML visualizations
- Automatically generated analysis reports
- Results, interpretation, and limitations

We will develop, test, document, and publish each module systematically. The roadmap represents the intended scope of this laboratory, not merely optional future ideas.

An ongoing mathematical and scientific-computing laboratory.
