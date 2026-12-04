from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np


@dataclass
class SolverResult:
    q: np.ndarray
    solve_time_ms: float
    n_dof: int
    bandwidth: int
    residual_l2: float
    residual_linf: float


def matrix_bandwidth(A: np.ndarray, tol: float = 1e-15) -> int:
    rows, cols = np.nonzero(np.abs(A) > tol)
    if len(rows) == 0:
        return 0
    return int(np.max(np.abs(rows - cols)))


def solve_slae(A: np.ndarray, F: np.ndarray) -> SolverResult:
    n = A.shape[0]
    bw = matrix_bandwidth(A)

    t0 = time.perf_counter()
    q = np.linalg.solve(A, F)
    solve_time_ms = (time.perf_counter() - t0) * 1000.0

    res = A @ q - F
    res_l2 = float(np.linalg.norm(res))
    res_linf = float(np.max(np.abs(res))) if n > 0 else 0.0

    return SolverResult(
        q=q,
        solve_time_ms=solve_time_ms,
        n_dof=n,
        bandwidth=bw,
        residual_l2=res_l2,
        residual_linf=res_linf,
    )
