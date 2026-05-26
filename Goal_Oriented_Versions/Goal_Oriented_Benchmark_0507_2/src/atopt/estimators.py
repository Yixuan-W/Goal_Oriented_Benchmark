"""Error estimators used by the ATOPT benchmark."""

from __future__ import annotations

import numpy as np

from .mesh import TriMesh, build_edge_table, triangle_diameters


def compute_density_jump_indicator(mesh: TriMesh, rho: np.ndarray) -> np.ndarray:
    """Return the per-triangle density-jump indicator used for ``gq_T``."""

    rho = np.asarray(rho, dtype=float)
    diam = triangle_diameters(mesh)
    gq = np.zeros(mesh.num_elems, dtype=float)
    edge_table = build_edge_table(mesh)

    for adj in edge_table.values():
        if len(adj) != 2:
            continue
        a, b = adj
        tri_a = int(a["triangle"])
        tri_b = int(b["triangle"])
        jump = float(rho[tri_a] - rho[tri_b])
        gq[tri_a] += 0.5 * jump * jump * diam[tri_a] ** 2
        gq[tri_b] += 0.5 * jump * jump * diam[tri_b] ** 2

    return gq


def estimate_errors(
    mesh: TriMesh,
    rho: np.ndarray,
    stresses: np.ndarray,
    problem,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(gC_T, gq_T)`` for the current mesh and design."""

    rho = np.asarray(rho, dtype=float)
    diam = triangle_diameters(mesh)
    gC = np.zeros(mesh.num_elems, dtype=float)
    edge_table = build_edge_table(mesh)

    for adj in edge_table.values():
        if len(adj) == 2:
            a, b = adj
            tri_a = int(a["triangle"])
            tri_b = int(b["triangle"])

            normal_a = np.asarray(a["normal"], dtype=float)
            normal_b = np.asarray(b["normal"], dtype=float)
            traction_a = np.array(
                [
                    stresses[tri_a, 0] * normal_a[0] + stresses[tri_a, 2] * normal_a[1],
                    stresses[tri_a, 2] * normal_a[0] + stresses[tri_a, 1] * normal_a[1],
                ],
                dtype=float,
            )
            traction_b = np.array(
                [
                    stresses[tri_b, 0] * normal_b[0] + stresses[tri_b, 2] * normal_b[1],
                    stresses[tri_b, 2] * normal_b[0] + stresses[tri_b, 1] * normal_b[1],
                ],
                dtype=float,
            )
            residual = 0.5 * (traction_a + traction_b)
            edge_norm_sq = float(a["length"]) * float(residual @ residual)
            gC[tri_a] += edge_norm_sq
            gC[tri_b] += edge_norm_sq

            continue

        rec = adj[0]
        tri_idx = int(rec["triangle"])
        load_data = problem.traction_on_edge(rec["p0"], rec["p1"])
        if load_data is None:
            continue
        traction, a_par, b_par = load_data
        traction = np.asarray(traction, dtype=float)

        normal = np.asarray(rec["normal"], dtype=float)
        traction_h = np.array(
            [
                stresses[tri_idx, 0] * normal[0] + stresses[tri_idx, 2] * normal[1],
                stresses[tri_idx, 2] * normal[0] + stresses[tri_idx, 1] * normal[1],
            ],
            dtype=float,
        )
        residual = traction_h - traction
        loaded_fraction = max(float(b_par) - float(a_par), 0.0)
        gC[tri_idx] += float(rec["length"]) * loaded_fraction * float(residual @ residual)

    gC *= diam
    gq = compute_density_jump_indicator(mesh, rho)
    return gC, gq
