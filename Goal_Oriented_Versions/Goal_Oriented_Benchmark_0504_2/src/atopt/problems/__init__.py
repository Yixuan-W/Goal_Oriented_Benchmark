"""ATOPT problem registry."""

from .base import AtoptProblem, DimensionSpec, MeshSpec, PaperTableRow, Segment
from .example_1 import PROBLEM as EXAMPLE_1
from .example_2 import PROBLEM as EXAMPLE_2
from .example_3 import PROBLEM as EXAMPLE_3
from .example_4 import PROBLEM as EXAMPLE_4

_PROBLEMS = {
    EXAMPLE_1.name: EXAMPLE_1,
    EXAMPLE_2.name: EXAMPLE_2,
    EXAMPLE_3.name: EXAMPLE_3,
    EXAMPLE_4.name: EXAMPLE_4,
}


def available_problem_names() -> list[str]:
    return sorted(_PROBLEMS.keys())


def make_problem(name: str) -> AtoptProblem:
    key = str(name).strip().lower()
    try:
        return _PROBLEMS[key]
    except KeyError as exc:
        avail = ", ".join(available_problem_names())
        raise ValueError(f"Unknown ATOPT problem '{name}'. Available: {avail}") from exc


__all__ = [
    "AtoptProblem",
    "DimensionSpec",
    "MeshSpec",
    "PaperTableRow",
    "Segment",
    "available_problem_names",
    "make_problem",
]
