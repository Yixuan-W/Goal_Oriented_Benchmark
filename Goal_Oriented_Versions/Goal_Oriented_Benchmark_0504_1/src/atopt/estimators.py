"""Error estimators used by the ATOPT benchmark."""

from __future__ import annotations

import numpy as np

from .mesh import TriMesh, build_edge_table, triangle_diameters


def estimate_errors(
    mesh: TriMesh,
    rho: np.ndarray,
    stresses: np.ndarray,
    problem,
    *,
    load_discretization: str = "exact",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(gC_T, gq_T)`` for the current mesh and design."""

    rho = np.asarray(rho, dtype=float)
    diam = triangle_diameters(mesh)
    gC = np.zeros(mesh.num_elems, dtype=float)
    gq = np.zeros(mesh.num_elems, dtype=float)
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

            jump = float(rho[tri_a] - rho[tri_b])
            gq[tri_a] += 0.5 * jump * jump * diam[tri_a] ** 2
            gq[tri_b] += 0.5 * jump * jump * diam[tri_b] ** 2
            continue

        rec = adj[0]
        tri_idx = int(rec["triangle"])
        load_data = problem.traction_on_edge(
            rec["p0"],
            rec["p1"],
            load_discretization=load_discretization,
        )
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
    return gC, gq


def decompose_gq_by_density(
    mesh: TriMesh,
    rho: np.ndarray,
    *,
    solid_threshold: float = 0.7,
    void_threshold: float = 0.3,
) -> dict[str, float]:
    """Split the geometric indicator by density regime on interior edges."""

    rho = np.asarray(rho, dtype=float)
    diam = triangle_diameters(mesh)
    totals = {
        "interface": 0.0,
        "intermediate": 0.0,
        "bulk_solid": 0.0,
        "bulk_void": 0.0,
        "mixed": 0.0,
    }

    for adj in build_edge_table(mesh).values():
        if len(adj) != 2:
            continue
        tri_a = int(adj[0]["triangle"])
        tri_b = int(adj[1]["triangle"])
        rho_a = float(rho[tri_a])
        rho_b = float(rho[tri_b])
        jump = rho_a - rho_b
        edge_value = 0.5 * jump * jump * (diam[tri_a] ** 2 + diam[tri_b] ** 2)

        a_solid = rho_a > float(solid_threshold)
        b_solid = rho_b > float(solid_threshold)
        a_void = rho_a < float(void_threshold)
        b_void = rho_b < float(void_threshold)
        a_mid = float(void_threshold) <= rho_a <= float(solid_threshold)
        b_mid = float(void_threshold) <= rho_b <= float(solid_threshold)

        if (a_solid and b_void) or (a_void and b_solid):
            bucket = "interface"
        elif a_mid and b_mid:
            bucket = "intermediate"
        elif a_solid and b_solid:
            bucket = "bulk_solid"
        elif a_void and b_void:
            bucket = "bulk_void"
        else:
            bucket = "mixed"
        totals[bucket] += float(edge_value)

    totals["total"] = float(sum(totals.values()))
    return totals
