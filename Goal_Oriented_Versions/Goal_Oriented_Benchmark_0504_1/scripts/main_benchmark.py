"""Run the ATOPT benchmark from the command line."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile


def _ensure_writable_cache_env() -> None:
    """Keep Matplotlib/fontconfig caches writable on locked-down systems."""

    tmp = tempfile.gettempdir()
    uid_fn = getattr(os, "getuid", None)
    tag = str(uid_fn() if callable(uid_fn) else os.getpid())
    for var, subdir in (
        ("MPLCONFIGDIR", f"atopt-mpl-{tag}"),
        ("XDG_CACHE_HOME", f"atopt-xdg-{tag}"),
    ):
        if var in os.environ:
            continue
        path = os.path.join(tmp, subdir)
        os.environ[var] = path
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            pass


_ensure_writable_cache_env()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from atopt import AtoptSettings, available_problem_names, run_article_examples, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    problem_choices = available_problem_names() + ["article_examples"]
    parser = argparse.ArgumentParser(
        description="Adaptive topology optimization benchmark (ATOPT).",
    )
    parser.add_argument(
        "--problem",
        default="example_1",
        choices=problem_choices,
        help="Benchmark problem to run.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory override. Defaults to outputs/<problem> or outputs/ for article_examples.",
    )
    parser.add_argument(
        "--skip-fixed-for",
        nargs="*",
        default=(),
        choices=available_problem_names(),
        help="Problem names whose fixed-grid baselines should be skipped for this run.",
    )
    parser.add_argument("--max-adaptive-loops", type=int, default=AtoptSettings.max_adaptive_loops)
    parser.add_argument("--max-opt-iters", type=int, default=AtoptSettings.max_opt_iters)
    parser.add_argument("--optimizer-tol", type=float, default=AtoptSettings.optimizer_tol)
    parser.add_argument("--adaptive-tol", type=float, default=AtoptSettings.adaptive_tol)
    parser.add_argument("--initial-density", type=float, default=AtoptSettings.initial_density)
    parser.add_argument(
        "--filter-radius",
        type=float,
        default=AtoptSettings.filter_radius,
        help="Optional absolute sensitivity-filter radius override for all selected problems.",
    )
    parser.add_argument(
        "--mesh-pattern",
        choices=["standard", "cross_4tri"],
        default=AtoptSettings.mesh_pattern,
        help="Initial/fixed seed mesh pattern. 'standard' preserves the current two-triangle cells.",
    )
    parser.add_argument(
        "--load-discretization",
        choices=["exact", "facet_midpoint"],
        default=AtoptSettings.load_discretization,
        help="Boundary load integration rule. 'exact' is partial-edge integration; 'facet_midpoint' loads whole facets by midpoint.",
    )
    parser.add_argument("--mma-asyinit", type=float, default=AtoptSettings.mma_asyinit)
    parser.add_argument("--mma-asyincr", type=float, default=AtoptSettings.mma_asyincr)
    parser.add_argument("--mma-asydecr", type=float, default=AtoptSettings.mma_asydecr)
    parser.add_argument("--mma-regularization", type=float, default=AtoptSettings.mma_regularization)
    parser.add_argument("--mma-albefa", type=float, default=AtoptSettings.mma_albefa)
    parser.add_argument("--mma-move", type=float, default=AtoptSettings.mma_move)
    parser.add_argument("--mma-dual-maxiter", type=int, default=AtoptSettings.mma_dual_maxiter)
    parser.add_argument("--rho-min", type=float, default=AtoptSettings.rho_min)
    parser.add_argument("--penal", type=float, default=AtoptSettings.penal)
    parser.add_argument("--linear-solver", choices=["direct", "minres"], default=AtoptSettings.linear_solver)
    parser.add_argument("--linear-rtol", type=float, default=AtoptSettings.linear_rtol)
    parser.add_argument("--linear-maxiter", type=int, default=AtoptSettings.linear_maxiter)
    parser.add_argument("--hr0", type=float, default=AtoptSettings.hr0)
    parser.add_argument("--hr1", type=float, default=AtoptSettings.hr1)
    parser.add_argument("--hr2", type=float, default=AtoptSettings.hr2)
    parser.add_argument("--hc", type=float, default=AtoptSettings.hc)
    parser.add_argument("--coarsen-density-tol", type=float, default=AtoptSettings.coarsen_density_tol)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = AtoptSettings(
        penal=args.penal,
        rho_min=args.rho_min,
        initial_density=args.initial_density,
        filter_radius=args.filter_radius,
        mesh_pattern=args.mesh_pattern,
        load_discretization=args.load_discretization,
        mma_asyinit=args.mma_asyinit,
        mma_asyincr=args.mma_asyincr,
        mma_asydecr=args.mma_asydecr,
        mma_regularization=args.mma_regularization,
        mma_albefa=args.mma_albefa,
        mma_move=args.mma_move,
        mma_dual_maxiter=args.mma_dual_maxiter,
        optimizer_tol=args.optimizer_tol,
        max_opt_iters=args.max_opt_iters,
        adaptive_tol=args.adaptive_tol,
        max_adaptive_loops=args.max_adaptive_loops,
        hr0=args.hr0,
        hr1=args.hr1,
        hr2=args.hr2,
        hc=args.hc,
        coarsen_density_tol=args.coarsen_density_tol,
        linear_solver=args.linear_solver,
        linear_rtol=args.linear_rtol,
        linear_maxiter=args.linear_maxiter,
    )
    if args.problem == "article_examples":
        output_root = args.output_dir or "outputs"
        run_article_examples(
            settings=settings,
            output_root=output_root,
            skip_fixed_for=tuple(args.skip_fixed_for),
        )
    else:
        output_dir = args.output_dir or os.path.join("outputs", args.problem)
        run_benchmark(
            args.problem,
            settings=settings,
            output_dir=output_dir,
            skip_fixed=args.problem in set(args.skip_fixed_for),
        )


if __name__ == "__main__":
    main()
