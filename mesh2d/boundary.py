from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .triangulation import Mesh

EPS = 1e-5
BIG = 1e5


@dataclass
class BoundaryCondition:
    kind: str
    beta: float = 0.0
    sigma: float = 0.0
    psi: object = 0.0
    value: object = 0.0

    def eval_value(self, x: float, y: float) -> float:
        if callable(self.value):
            return float(self.value(x, y))
        return float(self.value)

    def eval_psi(self, x: float, y: float) -> float:
        if callable(self.psi):
            return float(self.psi(x, y))
        return float(self.psi)

    @staticmethod
    def dirichlet(value: object = 0.0) -> "BoundaryCondition":
        if callable(value):
            psi_fn = lambda x, y, fn=value: BIG * float(fn(x, y))
            return BoundaryCondition(kind="dirichlet", beta=EPS, sigma=BIG, psi=psi_fn, value=value)
        val = float(value)
        return BoundaryCondition(kind="dirichlet", beta=EPS, sigma=BIG, psi=BIG * val, value=val)

    @staticmethod
    def neumann(flux: object = 0.0) -> "BoundaryCondition":
        return BoundaryCondition(kind="neumann", beta=1.0, sigma=0.0, psi=flux, value=flux)

    @staticmethod
    def robin(beta: float, sigma: float, psi: object = 0.0) -> "BoundaryCondition":
        if beta <= 0.0:
            raise ValueError("Для умови Робіна параметр beta має бути строго додатним.")
        return BoundaryCondition(kind="robin", beta=float(beta), sigma=float(sigma), psi=psi, value=psi)


def local_boundary_matrices(xy: np.ndarray, bc: BoundaryCondition) -> tuple[np.ndarray, np.ndarray]:
    L = float(np.hypot(*(xy[1] - xy[0])))
    if bc.sigma != 0.0:
        R = (bc.sigma / bc.beta) * (L / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]], dtype=float)
    else:
        R = np.zeros((2, 2), dtype=float)

    if callable(bc.psi):
        mid = 0.5 * (xy[0] + xy[1])
        psi_val = bc.eval_psi(float(mid[0]), float(mid[1]))
        P = (psi_val / bc.beta) * (L / 2.0) * np.array([1.0, 1.0], dtype=float)
    elif float(bc.psi) != 0.0:
        P = (float(bc.psi) / bc.beta) * (L / 2.0) * np.array([1.0, 1.0], dtype=float)
    else:
        P = np.zeros(2, dtype=float)
    return R, P


def apply_boundary_conditions(
    A: np.ndarray,
    F: np.ndarray,
    mesh: Mesh,
    bcs: dict,
) -> tuple[np.ndarray, np.ndarray]:
    A_mod = np.array(A, dtype=float, copy=True)
    F_mod = np.array(F, dtype=float, copy=True)
    if mesh.edges is None or mesh.edge_markers is None:
        return A_mod, F_mod

    for edge, mk in zip(mesh.edges, mesh.edge_markers):
        mk_int = int(mk)
        if mk_int == 0 or mk_int not in bcs:
            continue
        bc = bcs[mk_int]
        if bc.kind == "neumann" and not callable(bc.psi) and float(bc.psi) == 0.0:
            continue
        R, P = local_boundary_matrices(mesh.nodes[edge], bc)
        A_mod[np.ix_(edge, edge)] += R
        F_mod[edge] += P
    return A_mod, F_mod
