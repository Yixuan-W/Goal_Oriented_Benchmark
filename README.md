# Goal-Oriented Mesh Adaptivity Benchmark

This repository contains a Python benchmark for reproducing and auditing the
article examples from Bruggi and Verani, *A fully adaptive topology optimization
algorithm with goal-oriented error control*.

The benchmark implements a density-based topology optimization workflow with
triangular finite elements, MMA optimization, sensitivity filtering, Dörfler
bulk marking, newest-vertex bisection refinement, and density-driven coarsening.
Its purpose is reproducible comparison against the paper's four published
examples, not a general-purpose topology optimization package.

The final sensitivity-study and audit summary is included as
`Goal_Oriented_Sensitivity_Flow.pdf`.

## What This Benchmark Does

The active benchmark lives under `src/atopt/` and is driven by
`scripts/main_benchmark.py`. A single adaptive optimization run proceeds as:

1. Optimize element-wise densities on a conforming triangular mesh.
2. Estimate the compliance indicator `gC,T` and density-jump/geometric
   indicator `gq,T`.
3. Mark elements for refinement using Dörfler-style bulk marking.
4. Refine marked regions by hierarchical reference-edge bisection and transfer
   the density field to the refined mesh.
5. Coarsen eligible void sibling pairs selected by the density-floor indicator.
6. Stop when the projected-design difference `Dk` falls below the ATOPT
   threshold, the inner optimizer fails to converge, the mesh update reaches a
   fixed point, or `max_adaptive_loops` is reached.

The code also runs a `gq`-only adaptive ablation and optional fixed-grid
baselines for comparison.

## Repository Layout

- `src/atopt/` - benchmark implementation
- `src/atopt/problems/` - the four article problem definitions
- `scripts/main_benchmark.py` - command-line runner
- `Goal_Oriented_Sensitivity_Flow.pdf` - final sensitivity-study and audit
  summary

Reusable numerical components live directly under `src/atopt/`:

- `constitutive.py` - plane-stress material law and CST stiffness
- `fem.py` - finite element assembly and state solve
- `filtering.py` - sensitivity filtering
- `linear_solver.py` - sparse direct solver and optional MINRES path
- `marking.py` - Dörfler refinement and coarsening marks
- `mesh.py` - triangular mesh generation, NVB refinement, and coarsening
- `optimizer.py` - single-constraint MMA update
- `plotting.py` - benchmark figures
- `benchmark.py` - benchmark driver, reporting, and adaptive loop

Generated outputs are written to `outputs/` by default and are ignored by git.

## Installation

Create a Python 3.10+ environment, then install the package in editable mode:

```bash
python -m pip install -U pip setuptools wheel
python -m pip install -e .
```

Dependencies are NumPy, SciPy, and Matplotlib.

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

Single-example output defaults to `outputs/<problem>/`. Batch output defaults
to `outputs/`, with one subdirectory per example plus combined summary CSVs.

## Supported Problems

- `example_1` - square cantilever
- `example_2` - `1.5 x 1` cantilever
- `example_3` - L-shaped domain
- `example_4` - `3 x 1` cantilever
- `article_examples` - all four examples in sequence

Problem geometry, loads, volume fraction, filter radius, and initial/fixed mesh
choices are stored in the problem modules rather than the CLI.

## Article-Aligned Defaults

The current mainline is the cleaned paper-aligned baseline used after the
sensitivity study. Important defaults are:

- Initial density is full material, `rho = 1`, on the first adaptive loop.
- Later loops restart from the projected density found on the previous mesh.
- SIMP penalty is `p = 3`; density floor is `rho_min = 1e-3`.
- ATOPT marking parameters are `Hr0 = 0.7`, `Hr1 = 0.7`, `Hr2 = 0.15`, and
  `Hc = 1.0`.
- MMA uses `asyinit = 0.5`, `asyincr = 1.2`, `asydecr = 0.7`, `albefa = 0.1`,
  regularization `1e-5`, move bound `0.25`, and dual bisection cap `80`.
- Inner optimizer stops at max density change `< 1e-2`, with
  `max_opt_iters = 300` as a diagnostic safety cap.
- Outer adaptivity stops at `Dk < 5e-2`, only when the inner optimizer has
  converged.
- `max_adaptive_loops = 8`.
- The direct sparse linear solver is the default. MINRES with IC(0)
  preconditioning is available via `--linear-solver minres`.

Adaptive refinement/coarsening only proceeds from converged inner optimization
loops. Nonconverged loops are recorded and stop the adaptive branch rather than
driving a new mesh from an invalid design state.

## Implementation Choices

Several details are deliberate because the paper leaves parts of the numerical
backend under-specified:

- The MMA asymptote state is reset at each outer loop. The density field is
  transferred across mesh updates, but MMA history is not.
- Coarsening is driven by the paper indicator `q_T - q_min`, with `Hc = 1`
  selecting density-floor elements.
- The second compliance mark `Hr2` is implemented as a literal second
  `MARKref(...)` call on the same `gC,T` indicator field, matching the paper's
  written schedule rather than a complement-set interpretation.
- Each adaptive mesh update performs one conforming reference-edge bisection on
  the full refine union, followed by a targeted second bisection stage for
  descendants whose source element was in the original refine union. The paper
  specifies recursive bisection inside `REFINE(...)` but does not fully define
  the internal micro-schedule, so this is the current backend realization.
- The sensitivity filter follows the paper's centroid-to-centroid distance
  description. On coarse meshes where the filter radius is shorter than
  neighboring centroid distances, the filter correctly becomes inactive.
- The geometric load patches and traction resultants remain as printed in the
  paper, including `l = 1/8` for the short load patches.
- Rejected diagnostic variants from the audit history are not present in the
  active code path. This includes load calibration, square-root marking,
  extra step-7 refinement, cross-cell seeds, and closure-patch refinement.

The remaining differences from the published mesh sequences are documented in
`Goal_Oriented_Sensitivity_Flow.pdf` as paper-side under-specification of the
internal `REFINE` realization.

## Paper Reference Data

Paper reference data is stored with each example:

- published adaptive mesh sequence
- Table 1 comparison values
- fixed-grid reference settings where applicable

`summary.csv` exports benchmark rows side by side with the paper references.
`table1_combined.csv` stacks the four example summaries when
`article_examples` is run.

## Outputs

Each per-example run writes five CSVs and five figures:

- `summary.csv` - adaptive and fixed rows with paper references
- `timing.csv` - per-phase wall-clock timing
- `adaptive_iteration_history.csv` - every optimizer iteration of the ATOPT
  branch, with loop-level aggregates on terminal rows
- `gq_only_iteration_history.csv` - same layout for the `gq`-only adaptive
  branch
- `fixed_iteration_history.csv` - per-iteration history for fixed-grid
  baselines
- `problem_setup.png` - domain, supports, load, and dimensions
- `adaptive_sequence.png` - paper-style adaptive-loop sequence
- `adaptive_final_mesh.png` - final ATOPT mesh at the paper-horizon report loop
- `compliance_history.png` - compliance versus optimizer iteration
- `adaptive_vs_gq_only_vs_fixed.png` - ATOPT versus `gq`-only and fixed-grid
  comparison when fixed baselines are present

Batch runs additionally write:

- `table1_combined.csv`
- `timing_combined.csv`

Stale outputs from older revisions are purged at the start of a run so old CSVs
or figures cannot shadow the current output contract.

## Verification

Useful checks before running or publishing:

```bash
python -m compileall -q src scripts
PYTHONPATH=src python -c "from atopt import run_benchmark; print('imports ok')"
PYTHONPATH=src python scripts/main_benchmark.py --help
```

A minimal smoke run that avoids writing into the repository:

```bash
PYTHONPATH=src python -u scripts/main_benchmark.py \
  --problem example_1 \
  --output-dir /tmp/atopt_smoke_example_1 \
  --max-adaptive-loops 1 \
  --max-opt-iters 1 \
  --skip-fixed-for example_1
```
