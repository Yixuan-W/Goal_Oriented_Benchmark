# ATOPT Benchmark Notes

The repository now follows a single benchmark path based on:

- Bruggi and Verani, "A fully adaptive topology optimization algorithm with goal-oriented error control"

## Current Implementation

The active benchmark lives under `src/atopt/` and is driven by:

- `src/atopt/`
- `scripts/main_benchmark.py`

Problem definitions are now split into separate modules:

- `src/atopt/problems/example_1.py`
- `src/atopt/problems/example_2.py`
- `src/atopt/problems/example_3.py`
- `src/atopt/problems/example_4.py`

The CLI keeps only global algorithm parameters. Geometry, loads, volume
fraction, filter radius, and initial/fixed mesh choices belong to the problem
modules.

The implemented pipeline is:

- optimize on a conforming triangular mesh with piecewise-constant densities;
- estimate the compliance indicator `gC,T` and geometric indicator `gq,T`;
- mark triangles with Dörfler-style bulk marking;
- refine by hierarchical reference-edge bisection, interpolate the density, and
  then coarsen conservative void sibling pairs;
- stop when the projected-design difference `Dk` falls below the ATOPT threshold.

Current article-aligned defaults also include:

- the initial optimization loop starts from uniform full material (`rho = 1`),
  while later loops restart from the projected density found on the previous
  mesh;
- coarsening is driven by the paper indicator `q_T - q_min`, with the published
  default `Hc = 1` selecting density-floor elements;
- the second compliance-based refinement pass (`Hr2`) is applied on the
  elements not already selected by the first compliance pass (`Hr1`), while its
  Dörfler threshold is still measured against the original compliance-indicator
  mass, so the paper's double-marking step is effective instead of redundant;
- each adaptive refinement stage now applies recursive bisection passes on the
  marked region, which is closer to the paper's published mesh-growth pattern
  than a single one-level split;
- the sensitivity filter treats FE compliance derivatives as element-integrated
  quantities, avoiding an extra area factor on nonuniform adaptive meshes;
- the active refinement/coarsening path is checked against hanging-node
  violations so the adaptive meshes stay conforming.

Paper calibration is now part of the benchmark data:

- each example stores the published adaptive mesh sequence and Table 1 values;
- fixed-grid runs are generated as uniform hierarchical refinements of the same
  coarse seed mesh whenever the paper target is a power-of-two refinement of the
  initial grid;
- `summary.csv` exports the per-example adaptive/fixed rows side by side with
  the paper references;
- `table1_combined.csv` collects the per-example summaries when all four article
  examples are run together.

## Shared Code Kept

The reusable numerical pieces now live directly under `src/atopt/`:

- constitutive law in `src/atopt/constitutive.py`
- sparse linear solver in `src/atopt/linear_solver.py`
- sensitivity filter in `src/atopt/filtering.py`
- MMA update in `src/atopt/optimizer.py`
- mesh/plotting/problem modules alongside the benchmark driver

All Wang-specific benchmark modules, problem definitions, and quad-only FE code
have been removed so the repo presents one coherent benchmark.

## Supported Examples

The benchmark currently exposes four paper-inspired problems:

- `example_1`: square cantilever
- `example_2`: `1.5 x 1` cantilever
- `example_3`: L-shaped domain
- `example_4`: `3 x 1` cantilever

Example 1 remains the default CLI case, and `article_examples` runs all four
examples in one batch.

Global ATOPT defaults:

- ATOPT marking parameters `Hr0 = 0.7`, `Hr1 = 0.7`, `Hr2 = 0.15`, `Hc = 1`
- MMA move limit: `0.4` (calibrated default, not specified by the paper)
- recursive refinement passes per adaptive step: `2`
- optimizer stop on max density change `< 1e-2`
- adaptive stop on `Dk < 5e-2`

## Output Contract

Default single-example output goes to `outputs/<problem>/`, parallel to `src/`
and `scripts/`. Batch runs go to `outputs/`, with one subdirectory per example
plus a root-level `table1_combined.csv`.

Default outputs per example are:

- `summary.csv`
- `adaptive_loop_history.csv`
- `problem_setup.png`
- `adaptive_sequence.png`
- `adaptive_final_mesh.png`
- `compliance_history.png`
- `adaptive_vs_fixed.png`

Debug mode additionally writes:

- `adaptive_iteration_history.csv`
- `fixed_iteration_history.csv`

## Known Deliberate Choices

- The optimizer path now follows a self-contained single-constraint MMA update.
- Mesh adaptation now follows an explicit hierarchical triangle-tree path with
  reference-edge bisection and sibling coarsening. This is much closer to the
  paper's tree-based intent, although it is not a line-by-line reimplementation
  of the external data structure cited in the paper.
- The code is structured so all four published examples share one benchmark path
  without bringing back the retired Wang benchmark path.
