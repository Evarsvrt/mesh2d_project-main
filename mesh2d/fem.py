from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from .triangulation import Mesh
from .boundary import (
    EPS,
    BIG,
    BoundaryCondition,
    local_boundary_matrices,
    apply_boundary_conditions,
)
from .solver import SolverResult, solve_slae


@dataclass
class Problem:
    a11: float
    a22: float
    d: float
    f: object
    bcs: dict = field(default_factory=dict)
    a12: float = 0.0

    def f_at(self, pts: np.ndarray) -> np.ndarray:
        if callable(self.f):
            return np.array([self.f(float(x), float(y)) for x, y in pts], dtype=float)
        return np.full(len(pts), float(self.f), dtype=float)


@dataclass
class FEMSolution:
    mesh: Mesh
    prob: Problem
    q: np.ndarray
    A: np.ndarray
    F: np.ndarray
    solver_result: SolverResult


def triangle_geometry_signed(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    (xi, yi), (xj, yj), (xm, ym) = xy
    b = np.array([yj - ym, ym - yi, yi - yj], dtype=float)
    c = np.array([xm - xj, xi - xm, xj - xi], dtype=float)
    delta_signed = float((xj - xi) * (ym - yi) - (xm - xi) * (yj - yi))
    return b, c, delta_signed


def triangle_geometry(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    b, c, delta_signed = triangle_geometry_signed(xy)
    return b, c, abs(delta_signed)


_MASS = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=float)


def local_matrices(
    xy: np.ndarray, prob: Problem, f_nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, c, delta = triangle_geometry(xy)
    if delta == 0.0:
        raise ValueError("Вироджений трикутник із нульовою площею.")
    K = (
        prob.a11 * np.outer(b, b)
        + prob.a12 * (np.outer(b, c) + np.outer(c, b))
        + prob.a22 * np.outer(c, c)
    ) / (2.0 * delta)
    M = prob.d * delta / 24.0 * _MASS
    Q = delta / 24.0 * (_MASS @ f_nodes)
    return K, M, Q


def assemble_interior(mesh: Mesh, prob: Problem) -> tuple[np.ndarray, np.ndarray]:
    n = mesh.n_nodes
    A = np.zeros((n, n), dtype=float)
    F = np.zeros(n, dtype=float)
    f_all = prob.f_at(mesh.nodes)

    for tri in mesh.triangles:
        K, M, Q = local_matrices(mesh.nodes[tri], prob, f_all[tri])
        A[np.ix_(tri, tri)] += K + M
        F[tri] += Q
    return A, F


def assemble(mesh: Mesh, prob: Problem) -> tuple[np.ndarray, np.ndarray]:
    A, F = assemble_interior(mesh, prob)
    return apply_boundary_conditions(A, F, mesh, prob.bcs)


def solve_problem(mesh: Mesh, prob: Problem) -> FEMSolution:
    A, F = assemble(mesh, prob)
    solver_res = solve_slae(A, F)
    return FEMSolution(
        mesh=mesh,
        prob=prob,
        q=solver_res.q,
        A=A,
        F=F,
        solver_result=solver_res,
    )


def solve(mesh: Mesh, prob: Problem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sol = solve_problem(mesh, prob)
    return sol.q, sol.A, sol.F
