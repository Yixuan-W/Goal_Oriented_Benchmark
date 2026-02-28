"""Problem registry for benchmark problems.

This module discovers problem classes dynamically so adding a new
``*Problem`` class in this package is enough to make it available to the
benchmark CLI without editing central dispatch code.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from typing import Dict, List, Type


_PROBLEM_REGISTRY: Dict[str, Type] | None = None
_CLASS_REGISTRY: Dict[str, Type] | None = None


def _default_problem_name(class_name: str) -> str:
    base = class_name[:-7] if class_name.endswith("Problem") else class_name
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", base)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _discover_problem_classes() -> tuple[Dict[str, Type], Dict[str, Type]]:
    by_name: Dict[str, Type] = {}
    by_class: Dict[str, Type] = {}

    for mod in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
        if mod.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{mod.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            if not cls.__name__.endswith("Problem"):
                continue
            name = str(getattr(cls, "NAME", "")).strip().lower()
            if not name:
                name = _default_problem_name(cls.__name__)
            if name in by_name and by_name[name] is not cls:
                raise RuntimeError(
                    f"Duplicate problem name '{name}' for classes "
                    f"'{by_name[name].__name__}' and '{cls.__name__}'."
                )
            by_name[name] = cls
            by_class[cls.__name__] = cls

    if not by_name:
        raise RuntimeError("No problem classes discovered in hbench.problems.")
    return dict(sorted(by_name.items())), by_class


def _ensure_registry() -> None:
    global _PROBLEM_REGISTRY, _CLASS_REGISTRY
    if _PROBLEM_REGISTRY is None or _CLASS_REGISTRY is None:
        _PROBLEM_REGISTRY, _CLASS_REGISTRY = _discover_problem_classes()


def available_problem_names() -> List[str]:
    _ensure_registry()
    return list(_PROBLEM_REGISTRY.keys())  # type: ignore[union-attr]


def get_problem_class(name: str) -> Type:
    _ensure_registry()
    key = str(name).strip().lower()
    try:
        return _PROBLEM_REGISTRY[key]  # type: ignore[index]
    except KeyError as exc:
        avail = ", ".join(available_problem_names())
        raise ValueError(f"Unknown problem '{name}'. Available: {avail}") from exc


def make_problem(name: str, *args, **kwargs):
    cls = get_problem_class(name)
    return cls(*args, **kwargs)


def problem_registry() -> Dict[str, Type]:
    _ensure_registry()
    return dict(_PROBLEM_REGISTRY)  # type: ignore[arg-type]


_ensure_registry()
for _cls_name, _cls in (_CLASS_REGISTRY or {}).items():
    globals()[_cls_name] = _cls

__all__ = [
    "available_problem_names",
    "get_problem_class",
    "make_problem",
    "problem_registry",
    *sorted((_CLASS_REGISTRY or {}).keys()),
]
