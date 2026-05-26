"""Run the ATOPT benchmark from the command line."""

from __future__ import annotations

import argparse
import os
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
        "--debug",
        action="store_true",
        help="Write optimizer iteration-history CSV files in addition to the default compact outputs.",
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
    parser.add_argument("--move-limit", type=float, default=AtoptSettings.move_limit)
    parser.add_argument("--mma-asyinit", type=float, default=AtoptSettings.mma_asyinit)
    parser.add_argument("--mma-asyincr", type=float, default=AtoptSettings.mma_asyincr)
    parser.add_argument("--mma-asydecr", type=float, default=AtoptSettings.mma_asydecr)
    parser.add_argument("--mma-regularization", type=float, default=AtoptSettings.mma_regularization)
    parser.add_argument("--mma-albefa", type=float, default=AtoptSettings.mma_albefa)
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
    # p-continuation
    # --penal-start defaults to None (= no continuation, always starts at target penal).
    # Pass an explicit float (e.g. 1.0) to enable criterion-based p-continuation.
    parser.add_argument("--penal-start", type=float, default=None,
                        help="Initial penalty for p-continuation. Set < penal to enable (e.g. 1.0). "
                             "Default=None means no continuation (start at target penal).")
    # --penal-incr-tol defaults to None (= 3 * optimizer_tol at runtime).
    parser.add_argument("--penal-incr-tol", type=float, default=None,
                        help="Increment p when max_density_change < this. "
                             "Default=None resolves to 3 * optimizer_tol.")
    parser.add_argument("--penal-incr-min-iters", type=int, default=AtoptSettings.penal_incr_min_iters,
                        help="Minimum iterations at current p before any increment (default 5).")
    parser.add_argument("--penal-step", type=float, default=AtoptSettings.penal_step,
                        help="p increment per step (e.g. 0.5 gives steps 1→1.5→2→2.5→3).")
    parser.add_argument("--penal-max-stage-iters", type=int, default=None,
                        help="Fallback: force p increment after this many iters at one p level. "
                             "Default=None derives the cap as max(penal_incr_min_iters, "
                             "max_opt_iters // (num_increments + 1)); this preserves a final-p "
                             "budget share when max_opt_iters is large enough.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = AtoptSettings(
        penal=args.penal,
        rho_min=args.rho_min,
        initial_density=args.initial_density,
        move_limit=args.move_limit,
        mma_asyinit=args.mma_asyinit,
        mma_asyincr=args.mma_asyincr,
        mma_asydecr=args.mma_asydecr,
        mma_regularization=args.mma_regularization,
        mma_albefa=args.mma_albefa,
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
        penal_start=args.penal_start,
        penal_incr_tol=args.penal_incr_tol,
        penal_incr_min_iters=args.penal_incr_min_iters,
        penal_step=args.penal_step,
        penal_max_stage_iters=args.penal_max_stage_iters,
    )
    if args.problem == "article_examples":
        output_root = args.output_dir or "outputs"
        run_article_examples(
            settings=settings,
            output_root=output_root,
            debug=args.debug,
            skip_fixed_for=tuple(args.skip_fixed_for),
        )
    else:
        output_dir = args.output_dir or os.path.join("outputs", args.problem)
        run_benchmark(
            args.problem,
            settings=settings,
            output_dir=output_dir,
            debug=args.debug,
            skip_fixed=args.problem in set(args.skip_fixed_for),
        )


if __name__ == "__main__":
    main()
