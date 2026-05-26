# ATOPT Benchmark Notes

The repository implements a single benchmark path based on:

- Bruggi and Verani, "A fully adaptive topology optimization algorithm with goal-oriented error control"

## Current Implementation

The active benchmark lives under `src/atopt/` and is driven by:

- `src/atopt/`
- `scripts/main_benchmark.py`

Problem definitions are split into separate modules:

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
  then coarsen void sibling pairs selected by the density-floor indicator;
- stop when the projected-design difference `Dk` falls below the ATOPT
  threshold, or when the inner optimizer cannot converge, or when the mesh
  update is a fixed point, or when `max_adaptive_loops` is reached.

Current article-aligned defaults:

- the initial optimization loop starts from uniform full material (`rho = 1`),
  while later loops restart from the projected density found on the previous
  mesh;
- the MMA asymptote history is reset per outer loop: each `OPTIMIZE` call
  starts fresh and builds its own `low`/`upp`/`x_old1`/`x_old2` state, so no
  mesh-transfer projection is applied to the asymptotes;
- coarsening is driven by the paper indicator `q_T - q_min`, with the published
  default `Hc = 1` selecting density-floor elements;
- the second compliance-based refinement pass (`Hr2`) is applied as a literal
  second `MARKref(...)` call on the same `gC,T` indicator field — a structural
  ablation that matches the paper's written schedule rather than a
  complement-set interpretation;
- each adaptive mesh update performs one conforming reference-edge bisection
  on the full refine union (geometric mark ∪ first compliance mark ∪ second
  compliance mark), then applies a targeted second bisection stage to each
  descendant whose source triangle was in the original refine union. The paper
  specifies recursive bisection inside `REFINE(...)` but does not pin the
  internal micro-schedule, so this is the current backend realization;
- the sensitivity filter implements paper Eq. (9) using pure
  centroid-to-centroid Euclidean distances, as stated in Section 3.1 ("the
  distance between the centers of the triangles"). For the area-integrated FE
  sensitivities used in this codebase, the active adaptive-mesh realization is
  `dc_hat_i = (V_i / rho_i) * [Σ_j w_ij rho_j dc_j] / [Σ_j w_ij V_j]` with
  `w_ij = max(0, r − dist_centroid(i,j))`. On coarse meshes where `r` is
  shorter than centroid-to-centroid distances between adjacent elements, every
  stencil collapses to the element itself and the filter is correctly inactive
  (paper Section 4.4, Example 4 loops 1–2);
- the active refinement/coarsening path is checked against hanging-node
  violations so the adaptive meshes stay conforming;
- examples 2 to 4 place the right-edge load segment around the middle of the
  loaded boundary rather than at the lower-right corner;
- adaptive reporting is paper-comparable by default: if a run continues beyond
  the paper's published number of adaptive loops, `summary.csv` and
  `table1_combined.csv` report the paper-horizon loop internally while the
  merged `adaptive_iteration_history.csv` still records every loop.

Paper calibration is part of the benchmark data:

- each example stores the published adaptive mesh sequence and Table 1 values;
- fixed-grid runs prefer a fresh explicit structured-grid build from the
  requested `MeshSpec`, falling back to uniform hierarchical refinement only
  for custom targets that are not compatible with the structured block
  decomposition used by a problem;
- `summary.csv` exports the per-example adaptive/fixed rows side by side with
  the paper references;
- `table1_combined.csv` collects the per-example summaries when all four
  article examples are run together.

## Shared Code

The reusable numerical pieces live directly under `src/atopt/`:

- constitutive law in `src/atopt/constitutive.py`
- sparse linear solver in `src/atopt/linear_solver.py`
- sensitivity filter in `src/atopt/filtering.py`
- canonical single-constraint MMA update in `src/atopt/optimizer.py`
- mesh, estimators, marking, FEM, plotting, and the benchmark driver
  alongside the problem modules

There is one coherent benchmark path; no legacy quad-only FE code, no
Wang-specific modules, no debug-mode fork, and no separate loop/adaptivity CSVs.

## Supported Examples

The benchmark exposes four paper-inspired problems plus one batch mode:

- `example_1`: square cantilever
- `example_2`: `1.5 x 1` cantilever
- `example_3`: L-shaped domain
- `example_4`: `3 x 1` cantilever
- `article_examples`: runs all four examples back-to-back

Example 1 remains the default CLI case. The five supported invocations are:

```
python -u scripts/main_benchmark.py --problem example_1
python -u scripts/main_benchmark.py --problem example_2
python -u scripts/main_benchmark.py --problem example_3
python -u scripts/main_benchmark.py --problem example_4
python -u scripts/main_benchmark.py --problem article_examples
```

Global ATOPT defaults:

- ATOPT marking parameters `Hr0 = 0.7`, `Hr1 = 0.7`, `Hr2 = 0.15`, `Hc = 1`
- SIMP penalty `p = 3`, density floor `rho_min = 1e-3`, initial density `1.0`
- MMA asymptote schedule: `asyinit = 0.5`, `asyincr = 1.2`, `asydecr = 0.7`,
  `albefa = 0.1`, regularization `1e-5`, move bound `0.25`, dual bisection
  cap `80`
- optimizer safety cap: `max_opt_iters = 300` (diagnostic guard, not a paper
  stopping rule)
- optimizer stop on max density change `< 1e-2`
- adaptive outer loop cap `max_adaptive_loops = 8`
- adaptive stop on `Dk < 5e-2` (only accepted when the inner optimizer has
  converged)
- linear solver defaults to the direct sparse backend; MINRES with IC(0)
  preconditioning is available via `--linear-solver minres`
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

The refinement-side diagnostic matrix is controlled by two opt-in switches:
`--paper-step7` enables the paper-literal density-jump `MARKref` pass on the
already refined intermediate mesh, and `--no-refine-stage2` removes the
current source-based second refinement-depth pass. Defaults preserve the
current benchmark path: stage 2 on, paper step (7) off.

Per-example outputs (6 CSVs + 5 figures):

- `summary.csv` — adaptive and fixed rows side-by-side with paper references
- `timing.csv` — per-phase wall-clock, written incrementally
- `adaptive_loop_history.csv` — one ATOPT row per adaptive loop, including
  loop-level error metrics plus refinement/coarsening diagnostics such as
  marked counts, stage-1/stage-2/paper-step-(7) element counts, coarsened
  element counts, and the active refinement-level histogram
- `adaptive_iteration_history.csv` — every optimizer iteration of the ATOPT
  (`gC + gq`) branch; the terminal row of each outer loop is sparsely
  decorated with loop-level aggregates (`gC`, `gq`, `Dk`,
  `cost_index_increment`, `cost_index_total`, `paper_target_elements`,
  `elements_delta_to_paper`, `optimizer_converged`, `optimizer_status`) and,
  when an adaptation step follows that loop, the same adaptation diagnostics
  written to `adaptive_loop_history.csv`
- `gq_only_iteration_history.csv` — same layout for the `gq`-only ablation
  branch
- `fixed_iteration_history.csv` — per-iteration history for each fixed-grid
  baseline, with the terminal row decorated by baseline-level aggregates
- `problem_setup.png` — domain, supports, load, and labelled dimensions
- `adaptive_sequence.png` — every adaptive loop, paper-style multi-panel
- `adaptive_final_mesh.png` — final ATOPT mesh at the paper-horizon report loop
- `compliance_history.png` — compliance versus optimizer iteration for ATOPT,
  the `gq`-only branch, and fixed baselines when present
- `adaptive_vs_gq_only_vs_fixed.png` — the benchmark's default Fig. 18-style
  comparison: ATOPT (`gC + gq`) versus the `gq`-only adaptive branch versus
  the finest fixed-grid design for that example; degrades gracefully to an
  `ATOPT` versus `gq`-only panel when fixed baselines are skipped

Batch outputs at `outputs/`:

- `table1_combined.csv` — per-example summary rows stacked across all four
  examples
- `timing_combined.csv` — per-phase timing rows stacked across all four
  examples

Stale artefacts from older revisions of the benchmark (for example
`adaptive_adaptivity_history.csv`,
`gq_only_loop_history.csv`, `gq_only_adaptivity_history.csv`,
`adaptive_vs_fixed.png`, `gq_only_final_mesh.png`, and any `debug_states/`
directory) are purged at the start of each run so
leftover files cannot shadow the current outputs.

## Known Deliberate Choices

- The optimizer path is a self-contained single-constraint Svanberg MMA update
  with a one-dimensional dual bisection; no penalty continuation, no
  diagnostic sidechannel.
- Mesh adaptation uses an explicit hierarchical triangle tree with
  reference-edge bisection and sibling coarsening. This is closer to the
  paper's tree-based intent than a uniform-refinement approach, although it is
  not a line-by-line reimplementation of the external data structure cited in
  the paper.
- The MMA asymptote state is local to each outer loop; the design vector is
  transferred across adaptive mesh updates but the asymptote memory is not.
- The second compliance mark (`Hr2`) is implemented as a literal second
  `MARKref(...)` call on `gC,T` rather than a complement-set variant, matching
  the paper's written schedule.
- The current source-based second refinement-depth pass remains the default
  backend for continuity with the 0420_3/0507_1 baseline. A paper-literal
  step-(7) experiment is available through `--paper-step7`; it recomputes the
  density-jump indicator on the refined intermediate mesh and marks it with
  `Hr2 = 0.15` before coarsening.
- The geometric load patches and traction resultants remain exactly as printed
  in the paper (`l = 1/8` for the published short load patches). Earlier
  effective-load calibration runs are treated as diagnostic evidence for the
  compliance-plot discrepancy, not as the benchmark default.
- All four published examples share one benchmark path without bringing back
  the retired Wang benchmark path or any debug-mode outputs.
