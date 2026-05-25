# Goal-Oriented Mesh Adaptivity Benchmark

This repository contains a Python benchmark for reproducing and auditing the
article examples from Bruggi and Verani, *A fully adaptive topology optimization
algorithm with goal-oriented error control*.

The active code path lives in `src/atopt/` and is driven by
`scripts/main_benchmark.py`. The benchmark implements a density-based topology
optimization workflow with triangular finite elements, MMA optimization,
sensitivity filtering, Dörfler marking, newest-vertex bisection refinement, and
density-driven coarsening.

The goal of the repository is reproducible comparison against the paper's four
published examples, not a general-purpose topology optimization package.

## Repository Layout

- `src/atopt/` - benchmark implementation
- `src/atopt/problems/` - the four article problem definitions
- `scripts/main_benchmark.py` - command-line runner
- `atopt_replication_plan.md` - implementation notes, defaults, output
  contract, and known deliberate choices
- `Goal_Oriented_Sensitivity_Flow.pdf` - final sensitivity-study and audit
  summary

Generated benchmark outputs are written to `outputs/` by default and are ignored
by git.

## Installation

Create a Python 3.10+ environment, then install the package in editable mode:

```bash
python -m pip install -U pip setuptools wheel
python -m pip install -e .
```

The package depends on NumPy, SciPy, and Matplotlib.

## Quick Start

Run one example:

```bash
python -u scripts/main_benchmark.py --problem example_1
```

Run all four article examples:

```bash
python -u scripts/main_benchmark.py --problem article_examples
```

For faster adaptive-only diagnostic runs, skip fixed-grid baselines:

```bash
python -u scripts/main_benchmark.py \
  --problem article_examples \
  --skip-fixed-for example_1 example_2 example_3 example_4
```

By default, single-example output is written to `outputs/<problem>/`; batch
output is written to `outputs/`.

## Supported Problems

- `example_1` - square cantilever
- `example_2` - `1.5 x 1` cantilever
- `example_3` - L-shaped domain
- `example_4` - `3 x 1` cantilever
- `article_examples` - all four examples in sequence

## Outputs

Each per-example run writes CSV histories and figures, including:

- `summary.csv`
- `timing.csv`
- `adaptive_iteration_history.csv`
- `gq_only_iteration_history.csv`
- `fixed_iteration_history.csv`
- `problem_setup.png`
- `adaptive_sequence.png`
- `adaptive_final_mesh.png`
- `compliance_history.png`
- `adaptive_vs_gq_only_vs_fixed.png`

Batch runs additionally write `table1_combined.csv` and
`timing_combined.csv`.

## Current Status

The current mainline benchmark is the cleaned paper-aligned baseline described
in `atopt_replication_plan.md`. Rejected diagnostic variants from the audit
history, including load calibration, square-root marking, extra step-7
refinement, cross-cell seeds, and closure-patch refinement, are not present in
the active code path.

The benchmark intentionally keeps the paper-literal load definitions and the
current refinement/coarsening backend. Some residual differences from the
published mesh sequences are documented in the replication notes as paper-side
under-specification of the internal `REFINE` realization.

## Verification

Useful local checks before running or publishing:

```bash
python -m compileall -q src scripts
PYTHONPATH=src python -c "from atopt import run_benchmark; print('imports ok')"
PYTHONPATH=src python scripts/main_benchmark.py --help
```
