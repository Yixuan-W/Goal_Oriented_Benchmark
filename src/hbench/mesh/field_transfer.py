"""Field transfer utilities for mesh refinement/coarsening."""
import numpy as np


def map_field_by_sources(
    field: np.ndarray,
    elem_sources: list[list[int]],
    source_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Map an element field through a source-index list produced by
    ``refine_marked_elements`` or ``coarsen_marked_groups``.

    When *source_weights* is None each new element gets the mean of its
    source values (children inherit the parent density).  When weights
    are supplied (e.g. element areas before the operation) a
    weighted average is used instead.
    """
    f = np.asarray(field, dtype=float)
    if source_weights is None:
        return np.array(
            [float(np.mean(f[src])) for src in elem_sources], dtype=float,
        )

    w = np.asarray(source_weights, dtype=float)
    out = []
    for src in elem_sources:
        ws = w[src]
        denom = float(np.sum(ws))
        if denom <= 1e-14:
            out.append(float(np.mean(f[src])))
        else:
            out.append(float(np.sum(f[src] * ws) / denom))
    return np.asarray(out, dtype=float)
