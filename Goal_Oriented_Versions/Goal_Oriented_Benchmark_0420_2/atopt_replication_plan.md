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
  mesh; the adaptive branch now also transfers the MMA history fields
  (`x_old1`, `x_old2`, `low`, `upp`) through the same element-source maps used
  for density transfer, with per-element fallback repair if a mapped entry is
  invalid on the new mesh;
- coarsening is driven by the paper indicator `q_T - q_min`, with the published
  default `Hc = 1` selecting density-floor elements;
- the second compliance-based refinement pass (`Hr2`) is applied on the
  elements not already selected by the first compliance pass (`Hr1`), while its
  Dörfler threshold is still measured against the original compliance-indicator
  mass, so the paper's double-marking step is effective instead of redundant;
- each adaptive refinement stage thickens the geometric mark and the peak
  compliance mark (`Hr2`) by one shared-edge neighbor ring on the current leaf
  mesh, performs one conforming bisection call on the resulting union mark,
  then applies a targeted second refine stage only to descendants tied to the
  original geometric mark. The paper specifies recursive bisection inside
  `REFINE(...)` but does not define the internal micro-schedule, so this is
  the current backend realization chosen to strengthen interface refinement and
  peak neighborhoods without the old blanket descendant-pass behavior;
- the sensitivity filter implements paper Eq. (9) using pure centroid-to-centroid
  Euclidean distances, as stated in Section 3.1 ("the distance between the centers
  of the triangles").  For the area-integrated FE sensitivities used in this
  codebase, the active adaptive-mesh realization is
  `dc_hat_i = (V_i / rho_i) * [Σ_j w_ij rho_j dc_j] / [Σ_j w_ij V_j]` with
  `w_ij = max(0, r − dist_centroid(i,j))`.  On coarse meshes where `r` is
  shorter than centroid-to-centroid distances between adjacent elements, every
  stencil collapses to the element itself and the filter is correctly inactive
  (paper Section 4.4, Example 4 loops 1–2);
- the active refinement/coarsening path is checked against hanging-node
  violations so the adaptive meshes stay conforming;
- examples 2 to 4 now place the right-edge load segment around the middle of
  the loaded boundary instead of at the lower-right corner;
- adaptive reporting is paper-comparable by default: if a run continues beyond
  the paper's published number of adaptive loops, `summary.csv` and
  `table1_combined.csv` report the paper-horizon loop internally while the full
  `adaptive_loop_history.csv` still records every loop.

Paper calibration is now part of the benchmark data:

- each example stores the published adaptive mesh sequence and Table 1 values;
- fixed-grid runs now prefer a fresh explicit structured-grid build from the
  requested `MeshSpec`, falling back to uniform hierarchical refinement only for
  custom targets that are not compatible with the structured block
  decomposition used by a problem;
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
- ordinary MMA internal move bound: `0.5` (this is Svanberg's default `move`
  parameter in the subproblem bounds; we now treat it as part of the canonical
  optimizer backend rather than as a separate benchmark tuning knob)
- each `REFINE(...)` step expands the geometric mark and `Hr2` peak mark by
  one shared-edge neighbor ring, refines the resulting union once, then
  deepens descendants tied to the original refine union so that originally
  marked elements receive a regular two-bisection refinement while
  conformity-only closure elements do not
- optimizer safety cap: `max_opt_iters = 300` (diagnostic guard, not a paper
  stopping rule)
- optimizer stop on max density change `< 1e-2`
- adaptive stop on `Dk < 5e-2`
- adaptive refinement/coarsening only proceeds from converged inner OPTIMIZE
  loops; nonconverged loops are recorded and stop the adaptive branch instead
  of driving a new mesh from an invalid design state

## Output Contract

Default single-example output goes to `outputs/<problem>/`, parallel to `src/`
and `scripts/`. Batch runs go to `outputs/`, with one subdirectory per example
plus root-level `table1_combined.csv` and `timing_combined.csv`.

When debugging the adaptive branch on the more expensive cases, the CLI also
supports `--skip-fixed-for example_3 example_4` (or any subset of the four
examples). Skipped problems still run the ATOPT and `gq`-only branches, but
their fixed-grid baselines are intentionally omitted.

Default outputs per example are:

- `summary.csv`
- `timing.csv`
- `adaptive_loop_history.csv`
- `problem_setup.png`
- `adaptive_sequence.png`
- `adaptive_final_mesh.png`
- `gq_only_final_mesh.png`
- `compliance_history.png`
- `adaptive_vs_fixed.png`
- `adaptive_vs_gq_only_vs_fixed.png`

Debug mode additionally writes:

- `adaptive_iteration_history.csv`
- `adaptive_adaptivity_history.csv`
- `gq_only_loop_history.csv`
- `gq_only_adaptivity_history.csv`
- `gq_only_iteration_history.csv`
- `fixed_iteration_history.csv`

Figure behavior:

- `adaptive_sequence.png` now shows every adaptive loop, matching the paper's
  sequence-style presentation rather than down-sampling to a few representative
  panels;
- `adaptive_vs_gq_only_vs_fixed.png` is the benchmark's default Fig. 18-style
  comparison: ATOPT (`gC + gq`) versus the alternative `gq`-only adaptive
  branch versus the finest fixed-grid design for that example.
- `timing.csv` records per-phase wall-clock information for adaptive, `gq`-only,
  and fixed-grid runs, and phases are written incrementally so long runs still
  leave useful progress artifacts if interrupted.
- `adaptive_adaptivity_history.csv` and `gq_only_adaptivity_history.csv` record
  per-loop marking masses/counts together with refine/coarsen growth, so
  under-refinement can be audited without rerunning the whole benchmark.
- if fixed baselines are skipped for a problem, `adaptive_vs_fixed.png` is not
  written for that run and `adaptive_vs_gq_only_vs_fixed.png` degrades
  gracefully to an `ATOPT` versus `gq`-only comparison.

## Known Deliberate Choices

- The optimizer path now follows a self-contained single-constraint MMA update.
- Mesh adaptation now follows an explicit hierarchical triangle-tree path with
  reference-edge bisection and sibling coarsening. This is much closer to the
  paper's tree-based intent, although it is not a line-by-line reimplementation
  of the external data structure cited in the paper.
- The code is structured so all four published examples share one benchmark path
  without bringing back the retired Wang benchmark path.
