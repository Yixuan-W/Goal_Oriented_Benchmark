# Goal-Oriented Mesh Adaptivity Benchmark

This repository contains a reproducible Python benchmark for the article
examples in Bruggi and Verani's ATOPT paper:

> Matteo Bruggi and Marco Verani, "A fully adaptive topology optimization
> algorithm with goal-oriented error control," *Computers and Structures*,
> 89 (2011), 1481-1493. DOI: `10.1016/j.compstruc.2011.05.003`.

The code implements a density-based topology optimization workflow with
triangular finite elements, MMA optimization, sensitivity filtering, Dörfler
bulk marking, newest-vertex bisection (NVB) refinement, and density-driven
coarsening. The purpose is to reproduce, audit, and compare against the four
published article examples. It is a research benchmark, not a general-purpose
topology optimization package.

The detailed sensitivity-study and audit summary is included as
`Goal_Oriented_Sensitivity_Flow.pdf`.

## What The Benchmark Does

For each article example, the benchmark runs:

1. **ATOPT adaptive optimization** using both the compliance indicator `gC,T`
   and the density-jump/geometric indicator `gq,T`.
2. **`gq`-only adaptive ablation**, which refines only from the geometric
   density-jump indicator.
3. **Fixed-grid baselines**, unless skipped with `--skip-fixed-for`.

A single adaptive loop follows this sequence:

1. Solve the topology optimization problem on the current triangular mesh.
2. Estimate the compliance error indicator `gC,T` and density-jump indicator
   `gq,T`.
3. Mark elements for refinement with Dörfler-style bulk marking.
4. Refine marked regions using conforming newest-vertex bisection.
5. Transfer densities from the old mesh to the refined mesh.
6. Coarsen eligible void sibling pairs using the density-floor indicator.
7. Stop if the projected design change `Dk` is below the adaptive tolerance,
   if the inner optimizer does not converge, if the mesh update is unchanged,
   or if the adaptive-loop cap is reached.

The benchmark also stores the paper's published mesh sequences and Table 1
values for direct comparison.

## Repository Layout

```text
.
├── README.md
├── Goal_Oriented_Sensitivity_Flow.pdf
├── Goal_Oriented_Versions/
├── pyproject.toml
├── scripts/
│   └── main_benchmark.py
└── src/
    └── atopt/
        ├── benchmark.py
        ├── constitutive.py
        ├── estimators.py
        ├── fem.py
        ├── filtering.py
        ├── linear_solver.py
        ├── marking.py
        ├── mesh.py
        ├── optimizer.py
        ├── plotting.py
        └── problems/
            ├── example_1.py
            ├── example_2.py
            ├── example_3.py
            └── example_4.py
```

Generated benchmark outputs are written to `outputs/` by default and are
ignored by git.

## Historical Version Archive

`Goal_Oriented_Versions/` contains the archived intermediate benchmark versions
and run outputs produced during the replication study. It is included as a
results archive so readers can trace how the final benchmark evolved, compare
historical outputs against the conclusions in
`Goal_Oriented_Sensitivity_Flow.pdf`, and recover rejected diagnostic branches
if needed.

The archive currently contains 55 timestamped/versioned folders, for example:

- `Goal_Oriented_Benchmark_0406_1`
- `Goal_Oriented_Benchmark_0416_1`
- `Goal_Oriented_Benchmark_0420_3`
- `Goal_Oriented_Benchmark_0426`
- `Goal_Oriented_Benchmark_0504_1`
- `Goal_Oriented_Benchmark_0508_2`

Each archived version may contain some or all of:

- the source code used for that run
- the run script or batch script used on the cluster
- generated CSV summaries and iteration histories
- generated figures
- run logs

The archive is not required to run the current benchmark. The current, cleaned
implementation is the root-level `src/atopt/` package and
`scripts/main_benchmark.py`; `Goal_Oriented_Versions/` is preserved only for
auditability and historical comparison.

The repository ignore rules are configured so `git add .` includes the archive's
historical result files while still excluding local/cache artefacts such as
`.DS_Store`, `__pycache__/`, `*.pyc`, and package build metadata.

## Installation

Use Python 3.10 or newer.

```bash
python -m pip install -U pip setuptools wheel
python -m pip install -e .
```

Dependencies are declared in `pyproject.toml`:

- NumPy
- SciPy
- Matplotlib

## Quick Start

Run Example 1 with the default settings:

```bash
python -u scripts/main_benchmark.py --problem example_1
```

Run all four article examples:

```bash
python -u scripts/main_benchmark.py --problem article_examples
```

Run all four article examples into a named folder:

```bash
python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/full_article_run
```

Run adaptive branches only, skipping fixed-grid baselines to save time:

```bash
python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/adaptive_only \
  --skip-fixed-for example_1 example_2 example_3 example_4
```

Run a tiny smoke test that writes outside the repository:

```bash
PYTHONPATH=src python -u scripts/main_benchmark.py \
  --problem example_1 \
  --output-dir /tmp/atopt_smoke_example_1 \
  --max-adaptive-loops 1 \
  --max-opt-iters 1 \
  --skip-fixed-for example_1
```

## Supported Problems

| CLI name | Geometry | Volume fraction | Filter radius | Initial mesh | Paper adaptive sequence |
|---|---:|---:|---:|---:|---:|
| `example_1` | `1 x 1` cantilever | `0.6` | `1/16` | `128` elems | `128 -> 438 -> 1722 -> 4880` |
| `example_2` | `1.5 x 1` cantilever | `0.6` | `1/16` | `192` elems | `192 -> 716 -> 2108 -> 6760` |
| `example_3` | `2.5 x 2.5` L-shape | `0.5` | `1/16` | `512` elems | `512 -> 1620 -> 5903 -> 15667` |
| `example_4` | `3 x 1` cantilever | `0.5` | `1/25` | `384` elems | `384 -> 1426 -> 5036 -> 13404` |

Use `--problem article_examples` to run all four examples in sequence.

Geometry, loads, supports, volume fractions, filter radii, initial meshes, and
fixed-grid reference meshes are defined in `src/atopt/problems/`.

## Important Defaults

The current mainline is the cleaned paper-aligned baseline used after the
sensitivity study.

### Optimization

- SIMP penalty: `p = 3`
- Density floor: `rho_min = 1e-3`
- Initial density: `rho = 1`
- Optimizer: single-constraint MMA
- MMA asymptotes: `asyinit = 0.5`, `asyincr = 1.2`, `asydecr = 0.7`
- MMA move bound: `0.25`
- MMA regularization: `1e-5`
- Inner optimizer tolerance: max density change `< 1e-2`
- Inner optimizer cap: `max_opt_iters = 300`

### Adaptivity

- Refinement mark parameters: `Hr0 = 0.7`, `Hr1 = 0.7`, `Hr2 = 0.15`
- Coarsening mark parameter: `Hc = 1.0`
- Adaptive stop tolerance: `Dk < 5e-2`
- Adaptive-loop cap: `max_adaptive_loops = 8`
- Refinement: conforming newest-vertex bisection
- Coarsening: sibling-pair coarsening for density-floor regions

### Linear Solver

- Default: sparse direct solve
- Optional: MINRES with incomplete-Cholesky-style preconditioning

```bash
python -u scripts/main_benchmark.py \
  --problem example_4 \
  --linear-solver minres
```

### Load Convention

The geometric load patches and traction resultants remain as printed in the
paper, including `l = 1/8` for the short load patches. Earlier load-support
calibration experiments are documented in the audit PDF but are not part of the
active benchmark path.

## Output Folder Structure

For a single example:

```text
outputs/example_1/
├── summary.csv
├── timing.csv
├── adaptive_iteration_history.csv
├── gq_only_iteration_history.csv
├── fixed_iteration_history.csv
├── problem_setup.png
├── adaptive_sequence.png
├── adaptive_final_mesh.png
├── compliance_history.png
└── adaptive_vs_gq_only_vs_fixed.png
```

For `article_examples`, the root output folder contains one subfolder per
example plus combined summary files:

```text
outputs/
├── example_1/
├── example_2/
├── example_3/
├── example_4/
├── table1_combined.csv
└── timing_combined.csv
```

## How To Read The Outputs

### `summary.csv`

This is the first file to open. It contains one adaptive row and one or more
fixed-grid rows for the example. Important columns:

- `grid` - `Adaptive` or `Fixed`
- `elements_display` - initial/final element-count display for this run
- `paper_elements_display` - corresponding published paper element count
- `initial_elements`, `final_elements` - run element counts
- `paper_initial_elements`, `paper_final_elements` - paper reference counts
- `final_elements_delta_to_paper` - signed difference from paper final count
- `iterations` - optimizer iterations counted up to the report loop
- `optimizer_converged` - whether the reported optimization loop converged
- `final_max_density_change` - final inner-loop density-change metric
- `compliance` - final compliance for the reported row
- `gC`, `paper_gC`, `gC_ratio_to_paper` - compliance-error indicator comparison
- `gq`, `paper_gq`, `gq_ratio_to_paper` - density-jump indicator comparison
- `cost_index`, `paper_cost_index`, `cost_index_ratio_to_paper` - cost index
  comparison

For adaptive runs, `summary.csv` reports the paper-comparison horizon when the
paper published a finite adaptive sequence, even if the internal history
contains later diagnostic loops.

### `table1_combined.csv`

Produced only by `--problem article_examples`. It stacks the `summary.csv` rows
from all four examples and is the easiest file for paper Table 1 comparison.

### `adaptive_iteration_history.csv`

This file contains every optimizer iteration of the ATOPT branch. Most rows are
plain inner-optimizer rows; the terminal row of each outer adaptive loop is
decorated with loop-level quantities:

- `gC`
- `gq`
- `Dk`
- `cost_index_increment`
- `cost_index_total`
- `paper_target_elements`
- `elements_delta_to_paper`
- `optimizer_converged`
- `optimizer_status`

Use this file when debugging convergence, late-loop behavior, or compliance
history.

### `gq_only_iteration_history.csv`

Same layout as `adaptive_iteration_history.csv`, but for the geometric
`gq`-only adaptive ablation.

### `fixed_iteration_history.csv`

Fixed-grid optimizer histories. This file is absent or empty for examples
passed to `--skip-fixed-for`.

### Figures

- `problem_setup.png` - domain, supports, load, and labelled dimensions
- `adaptive_sequence.png` - paper-style adaptive design sequence
- `adaptive_final_mesh.png` - reported ATOPT mesh/design
- `compliance_history.png` - compliance versus optimizer iteration
- `adaptive_vs_gq_only_vs_fixed.png` - side-by-side comparison of ATOPT,
  `gq`-only, and fixed-grid results when fixed baselines are present

## Common Commands

Run Example 4 only:

```bash
python -u scripts/main_benchmark.py \
  --problem example_4 \
  --output-dir outputs/example_4_default
```

Run all article examples and skip fixed baselines:

```bash
python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/article_adaptive_only \
  --skip-fixed-for example_1 example_2 example_3 example_4
```

Change the adaptive-loop cap:

```bash
python -u scripts/main_benchmark.py \
  --problem example_4 \
  --max-adaptive-loops 4
```

Change the inner optimizer cap:

```bash
python -u scripts/main_benchmark.py \
  --problem example_4 \
  --max-opt-iters 600
```

Override the global filter radius:

```bash
python -u scripts/main_benchmark.py \
  --problem example_4 \
  --filter-radius 0.04
```

## Implementation Notes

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
- Rejected diagnostic variants from the audit history are not present in the
  active code path. This includes load calibration, square-root marking, extra
  step-7 refinement, cross-cell seeds, and closure-patch refinement.

The remaining differences from the published mesh sequences are discussed in
`Goal_Oriented_Sensitivity_Flow.pdf` as paper-side under-specification of the
internal `REFINE` realization.

## Verification

Run these checks before modifying or publishing the benchmark:

```bash
python -m compileall -q src scripts
PYTHONPATH=src python -c "from atopt import run_benchmark; print('imports ok')"
PYTHONPATH=src python scripts/main_benchmark.py --help
```
