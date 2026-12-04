from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np

from .geometry import variant1_domain
from .triangulation import DelaunayMesher, Mesh
from .connectivity import build_connectivity, compute_bandwidth, renumber_with_rcm
from .boundary import BoundaryCondition
from .fem import Problem, solve_problem, triangle_geometry_signed

_TRI_MID_BARY = np.array([
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
], dtype=float)


@dataclass
class ErrorMetrics:
    err_linf: float
    err_l2: float
    err_l2_rel: float
    h_max: float


@dataclass
class VerificationReport:
    u_min: float
    u_max: float
    u_min_point: tuple[float, float]
    u_max_point: tuple[float, float]
    dirichlet_max_err: float | None
    neumann_l2_err: float | None


def variant1_problem() -> Problem:
    return Problem(
        a11=1.0,
        a22=1.0,
        d=0.0,
        f=2.0,
        bcs={
            1: BoundaryCondition.dirichlet(0.0),
            2: BoundaryCondition.neumann(0.0),
        },
    )


def exact_variant1(x, y, nmax: int = 101):
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    orig_shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
    xf = np.broadcast_to(x_arr, orig_shape).ravel()
    yf = np.broadcast_to(y_arr, orig_shape).ravel()

    k = np.arange(1, nmax, 2, dtype=float)
    sin_mx = np.sin(np.pi * np.outer(k, xf))
    sin_ny = np.sin(np.pi * np.outer(k, yf))
    coef = 32.0 / (np.pi ** 4 * (k[:, None] * k[None, :]) * (k[:, None] ** 2 + k[None, :] ** 2))
    u = np.sum((sin_mx.T @ coef) * sin_ny.T, axis=1)
    return float(u[0]) if orig_shape == () else u.reshape(orig_shape)


def compute_element_gradients(mesh: Mesh, q: np.ndarray) -> np.ndarray:
    grads = np.zeros((mesh.n_triangles, 2), dtype=float)
    for t_idx, tri in enumerate(mesh.triangles):
        b, c, delta_signed = triangle_geometry_signed(mesh.nodes[tri])
        q_e = q[tri]
        grads[t_idx, 0] = float(np.dot(b, q_e)) / delta_signed
        grads[t_idx, 1] = float(np.dot(c, q_e)) / delta_signed
    return grads


def compute_errors(
    mesh: Mesh,
    q: np.ndarray,
    u_exact: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> ErrorMetrics:
    u_ex_nodes = np.asarray(u_exact(mesh.nodes[:, 0], mesh.nodes[:, 1]), dtype=float)
    err_linf = float(np.max(np.abs(q - u_ex_nodes)))

    coords = mesh.nodes[mesh.triangles]
    areas = mesh.triangle_areas()
    pts_q = np.einsum("ki,tie->tke", _TRI_MID_BARY, coords)
    uh_q = np.einsum("ki,ti->tk", _TRI_MID_BARY, q[mesh.triangles])
    uex_q = np.asarray(u_exact(pts_q[..., 0], pts_q[..., 1]), dtype=float)

    weights = areas[:, None] / 3.0
    l2_err_sq = float(np.sum(weights * (uh_q - uex_q) ** 2))
    l2_ex_sq = float(np.sum(weights * uex_q ** 2))
    err_l2 = float(np.sqrt(max(l2_err_sq, 0.0)))
    err_l2_rel = err_l2 / float(np.sqrt(l2_ex_sq)) if l2_ex_sq > 0.0 else err_l2

    return ErrorMetrics(
        err_linf=err_linf,
        err_l2=err_l2,
        err_l2_rel=err_l2_rel,
        h_max=mesh.characteristic_size(),
    )


def _find_edge_outward_normal_and_tri(
    edge: np.ndarray,
    mesh: Mesh,
    node_to_triangles: list[list[int]],
) -> tuple[int, np.ndarray, float]:
    n0, n1 = int(edge[0]), int(edge[1])
    common = set(node_to_triangles[n0]) & set(node_to_triangles[n1])
    if not common:
        raise ValueError(f"Граничне ребро ({n0}, {n1}) не належить жодному трикутнику.")
    t_idx = next(iter(common))
    tri = mesh.triangles[t_idx]
    opp = next(int(v) for v in tri if int(v) not in (n0, n1))

    p0, p1, p_opp = mesh.nodes[n0], mesh.nodes[n1], mesh.nodes[opp]
    d_edge = p1 - p0
    L = float(np.hypot(d_edge[0], d_edge[1]))
    nu = np.array([d_edge[1], -d_edge[0]], dtype=float) / L
    mid = 0.5 * (p0 + p1)
    if float(np.dot(nu, mid - p_opp)) < 0.0:
        nu = -nu
    return t_idx, nu, L


def verify_solution(mesh: Mesh, prob: Problem, q: np.ndarray) -> VerificationReport:
    idx_min = int(np.argmin(q))
    idx_max = int(np.argmax(q))
    grad_uh = compute_element_gradients(mesh, q)
    conn = build_connectivity(mesh)

    dir_max_err: float | None = None
    neu_l2_sq = 0.0
    has_neu = False

    if mesh.edges is not None and mesh.edge_markers is not None:
        for edge, mk in zip(mesh.edges, mesh.edge_markers):
            mk_int = int(mk)
            if mk_int == 0 or mk_int not in prob.bcs:
                continue
            bc = prob.bcs[mk_int]
            p0, p1 = mesh.nodes[edge[0]], mesh.nodes[edge[1]]
            if bc.kind == "dirichlet":
                e0 = abs(float(q[edge[0]]) - bc.eval_value(float(p0[0]), float(p0[1])))
                e1 = abs(float(q[edge[1]]) - bc.eval_value(float(p1[0]), float(p1[1])))
                emax = max(e0, e1)
                dir_max_err = emax if dir_max_err is None else max(dir_max_err, emax)
            elif bc.kind == "neumann":
                has_neu = True
                t_idx, nu, L = _find_edge_outward_normal_and_tri(edge, mesh, conn.node_to_triangles)
                gx, gy = grad_uh[t_idx]
                Nu_edge = (
                    (prob.a11 * gx + prob.a12 * gy) * nu[0]
                    + (prob.a12 * gx + prob.a22 * gy) * nu[1]
                )
                mid = 0.5 * (p0 + p1)
                g_val = bc.eval_value(float(mid[0]), float(mid[1]))
                neu_l2_sq += L * (Nu_edge - g_val) ** 2

    return VerificationReport(
        u_min=float(q[idx_min]),
        u_max=float(q[idx_max]),
        u_min_point=(float(mesh.nodes[idx_min, 0]), float(mesh.nodes[idx_min, 1])),
        u_max_point=(float(mesh.nodes[idx_max, 0]), float(mesh.nodes[idx_max, 1])),
        dirichlet_max_err=dir_max_err,
        neumann_l2_err=float(np.sqrt(max(neu_l2_sq, 0.0))) if has_neu else None,
    )


def run_convergence_study(
    max_areas: tuple[float, ...] = (0.02, 0.005, 0.00125, 0.0003),
    min_angle: float = 30.0,
    use_rcm: bool = True,
) -> list[dict]:
    prob = variant1_problem()
    records: list[dict] = []
    prev: dict | None = None

    for area in max_areas:
        dom = variant1_domain()
        mesh = DelaunayMesher(min_angle_deg=min_angle, max_area=area).triangulate(dom)
        bw_before = compute_bandwidth(build_connectivity(mesh).adjacency)
        bw_after = bw_before
        if use_rcm:
            mesh, bw_before, bw_after = renumber_with_rcm(mesh)

        sol = solve_problem(mesh, prob)
        errs = compute_errors(mesh, sol.q, exact_variant1)

        eoc_l2 = None
        if prev is not None and prev["err_l2"] > 1e-14 and errs.err_l2 > 1e-14 and prev["h"] > errs.h_max:
            eoc_l2 = float(np.log(prev["err_l2"] / errs.err_l2) / np.log(prev["h"] / errs.h_max))

        rec = {
            "max_area": float(area),
            "n_nodes": mesh.n_nodes,
            "n_triangles": mesh.n_triangles,
            "h": errs.h_max,
            "bw_before": bw_before,
            "bw_after": bw_after,
            "err_linf": errs.err_linf,
            "err_l2": errs.err_l2,
            "eoc_l2": eoc_l2,
            "solve_time_ms": sol.solver_result.solve_time_ms,
        }
        records.append(rec)
        prev = rec
    return records
