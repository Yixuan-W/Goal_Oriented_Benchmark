"""Mesh geometry utilities (element areas, centroids)."""
import numpy as np


def element_areas(mesh) -> np.ndarray:
    """Compute area of each quadrilateral element via the shoelace formula."""
    polys = mesh.nodes[mesh.elems]
    x = polys[:, :, 0]
    y = polys[:, :, 1]
    area = 0.5 * np.abs(
        np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)
    )
    return np.asarray(area, dtype=float)


def element_centroids(mesh) -> np.ndarray:
    """Compute the centroid of each element."""
    return np.asarray(np.mean(mesh.nodes[mesh.elems], axis=1), dtype=float)
