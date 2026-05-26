"""Linear triangular finite-element mechanics for the ATOPT benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .constitutive import get_constitutive_matrix
from .linear_solver import solve_linear_system

from .mesh import TriMesh, build_edge_table, triangle_areas


@dataclass
class StateSolution:
    displacement: np.ndarray
    compliance: float
    sensitivities: np.ndarray
    densities: np.ndarray
    areas: np.ndarray
    strains: np.ndarray
    stresses: np.ndarray
    energy_base: np.ndarray


def _triangle_kinematics(coords: np.ndarray) -> tuple[float, np.ndarray]:
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    twice_area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(float(twice_area))
    if area <= 1e-15:
        raise ValueError("Degenerate triangle encountered during FE assembly.")

    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B = (1.0 / float(twice_area)) * np.array(
        [
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3],
        ],
        dtype=float,
    )
    return area, B


def assemble_load_vector(
    mesh: TriMesh,
    problem,
    *,
    load_discretization: str = "exact",
) -> np.ndarray:
    ndof = 2 * mesh.num_nodes
    force = np.zeros(ndof, dtype=float)
    edge_table = build_edge_table(mesh)

    for adj in edge_table.values():
        if len(adj) != 1:
            continue
        rec = adj[0]
        load_data = problem.traction_on_edge(
            rec["p0"],
            rec["p1"],
            load_discretization=load_discretization,
        )
        if load_data is None:
            continue
        traction, a_par, b_par = load_data

        tri = mesh.elems[int(rec["triangle"])]
        local_edge = int(rec["local_edge"])
        local_pairs = ((0, 1), (1, 2), (2, 0))
        i0, i1 = local_pairs[local_edge]
        a = int(tri[i0])
        b = int(tri[i1])
        edge_len = float(rec["length"])
        int_n1 = (b_par - a_par) - 0.5 * (b_par * b_par - a_par * a_par)
        int_n2 = 0.5 * (b_par * b_par - a_par * a_par)
        edge_force = float(problem.thickness) * edge_len * np.array(
            [
                traction[0] * int_n1,
                traction[1] * int_n1,
                traction[0] * int_n2,
                traction[1] * int_n2,
            ],
            dtype=float,
        )
        dofs = np.array([2 * a, 2 * a + 1, 2 * b, 2 * b + 1], dtype=np.int64)
        force[dofs] += edge_force

    return force


def solve_state(
    mesh: TriMesh,
    rho: np.ndarray,
    problem,
    *,
    penal: float,
    rho_min: float,
    linear_solver: str,
    linear_rtol: float,
    linear_maxiter: int,
    load_discretization: str = "exact",
) -> StateSolution:
    """Solve the linear elastic state problem on a triangular mesh."""

    E0, nu = problem.get_material_props()
    D = np.asarray(get_constitutive_matrix(E0, nu), dtype=float)

    rho_eff = np.clip(np.asarray(rho, dtype=float), float(rho_min), 1.0)
    areas = triangle_areas(mesh)

    row_idx: list[int] = []
    col_idx: list[int] = []
    data: list[float] = []
    ndof = 2 * mesh.num_nodes

    B_all = np.zeros((mesh.num_elems, 3, 6), dtype=float)
    K0_all = np.zeros((mesh.num_elems, 6, 6), dtype=float)

    for tri_idx, tri in enumerate(mesh.elems):
        coords = mesh.nodes[tri]
        area, B = _triangle_kinematics(coords)
        ke0 = float(problem.thickness) * area * (B.T @ D @ B)

        B_all[tri_idx] = B
        K0_all[tri_idx] = ke0

        scale = float(rho_eff[tri_idx] ** float(penal))
        ke = scale * ke0
        dofs = np.array(
            [
                2 * int(tri[0]),
                2 * int(tri[0]) + 1,
                2 * int(tri[1]),
                2 * int(tri[1]) + 1,
                2 * int(tri[2]),
                2 * int(tri[2]) + 1,
            ],
            dtype=np.int64,
        )
        ii, jj = np.meshgrid(dofs, dofs, indexing="ij")
        row_idx.extend(ii.ravel().tolist())
        col_idx.extend(jj.ravel().tolist())
        data.extend(ke.ravel().tolist())

    K = sparse.coo_matrix((data, (row_idx, col_idx)), shape=(ndof, ndof)).tocsr()
    F = assemble_load_vector(mesh, problem, load_discretization=load_discretization)

    fixed = np.unique(problem.get_fixed_dofs(mesh.nodes))
    all_dofs = np.arange(ndof, dtype=np.int64)
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed] = False
    free = all_dofs[free_mask]

    U = np.zeros(ndof, dtype=float)
    if free.size > 0:
        U[free] = solve_linear_system(
            K[free][:, free],
            F[free],
            rescale=True,
            solver=linear_solver,
            minres_rtol=linear_rtol,
            minres_maxiter=linear_maxiter,
        )

    compliance = float(F @ U)
    strains = np.zeros((mesh.num_elems, 3), dtype=float)
    stresses = np.zeros((mesh.num_elems, 3), dtype=float)
    energy_base = np.zeros(mesh.num_elems, dtype=float)

    for tri_idx, tri in enumerate(mesh.elems):
        dofs = np.array(
            [
                2 * int(tri[0]),
                2 * int(tri[0]) + 1,
                2 * int(tri[1]),
                2 * int(tri[1]) + 1,
                2 * int(tri[2]),
                2 * int(tri[2]) + 1,
            ],
            dtype=np.int64,
        )
        ue = U[dofs]
        strains[tri_idx] = B_all[tri_idx] @ ue
        stress0 = D @ strains[tri_idx]
        stresses[tri_idx] = float(rho_eff[tri_idx] ** float(penal)) * stress0
        energy_base[tri_idx] = float(ue @ (K0_all[tri_idx] @ ue))

    # Element design variables are piecewise-constant densities, so the raw
    # compliance derivative is the element-integrated quantity.
    sensitivities = -float(penal) * rho_eff ** (float(penal) - 1.0) * energy_base
    return StateSolution(
        displacement=U,
        compliance=compliance,
        sensitivities=sensitivities,
        densities=rho_eff,
        areas=areas,
        strains=strains,
        stresses=stresses,
        energy_base=energy_base,
    )
