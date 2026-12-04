from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import numpy as np

from .triangulation import Mesh


@dataclass
class Connectivity:
    node_to_triangles: list
    triangle_to_nodes: np.ndarray
    adjacency: list


def build_connectivity(mesh: Mesh) -> Connectivity:
    n = mesh.n_nodes
    node_to_triangles = [[] for _ in range(n)]
    adjacency = [set() for _ in range(n)]

    for t_idx, tri in enumerate(mesh.triangles):
        for local_node in tri:
            node_to_triangles[local_node].append(t_idx)
        i, j, k = tri
        adjacency[i].update((j, k))
        adjacency[j].update((i, k))
        adjacency[k].update((i, j))

    return Connectivity(
        node_to_triangles=node_to_triangles,
        triangle_to_nodes=mesh.triangles.copy(),
        adjacency=adjacency,
    )


def compute_bandwidth(adjacency: list) -> int:
    bw = 0
    for i, neigh in enumerate(adjacency):
        if neigh:
            bw = max(bw, max(abs(i - j) for j in neigh))
    return bw


def compute_profile(adjacency: list) -> int:
    profile = 0
    for i, neigh in enumerate(adjacency):
        if neigh:
            profile += (i - min(neigh)) if min(neigh) < i else 0
    return profile


def _find_pseudo_peripheral_node(adjacency: list, start: int) -> int:
    current = start
    best_depth = -1

    while True:
        levels = _bfs_levels(adjacency, current)
        depth = len(levels) - 1
        last_level = levels[-1]
        candidate = min(last_level, key=lambda v: len(adjacency[v]))

        if depth <= best_depth:
            return current
        best_depth = depth
        current = candidate


def _bfs_levels(adjacency: list, start: int) -> list:
    n = len(adjacency)
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    levels = [[start]]
    while True:
        next_level = []
        for u in levels[-1]:
            for v in adjacency[u]:
                if not visited[v]:
                    visited[v] = True
                    next_level.append(v)
        if not next_level:
            break
        levels.append(next_level)
    return levels


def cuthill_mckee_order(adjacency: list) -> np.ndarray:
    n = len(adjacency)
    degree = np.array([len(adjacency[i]) for i in range(n)])
    visited = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=int)
    pos = 0

    remaining = set(range(n))
    while remaining:
        start = min(remaining, key=lambda v: degree[v])
        start = _find_pseudo_peripheral_node(adjacency, start)

        visited[start] = True
        queue = deque([start])
        order[pos] = start
        pos += 1
        remaining.discard(start)

        while queue:
            u = queue.popleft()
            neighbors = [v for v in adjacency[u] if not visited[v]]
            neighbors.sort(key=lambda v: degree[v])
            for v in neighbors:
                visited[v] = True
                order[pos] = v
                pos += 1
                remaining.discard(v)
                queue.append(v)

    return order


def reverse_cuthill_mckee_order(adjacency: list) -> np.ndarray:
    order = cuthill_mckee_order(adjacency)
    return order[::-1]


def permutation_to_mapping(order: np.ndarray) -> np.ndarray:
    n = len(order)
    old_to_new = np.empty(n, dtype=int)
    old_to_new[order] = np.arange(n)
    return old_to_new


def apply_renumbering(mesh: Mesh, order: np.ndarray) -> Mesh:
    old_to_new = permutation_to_mapping(order)
    new_nodes = mesh.nodes[order]
    new_markers = mesh.node_markers[order]
    new_triangles = old_to_new[mesh.triangles]
    new_edges = None if mesh.edges is None else old_to_new[mesh.edges]
    return Mesh(
        nodes=new_nodes,
        triangles=new_triangles,
        node_markers=new_markers,
        triangle_attributes=None
        if mesh.triangle_attributes is None
        else mesh.triangle_attributes.copy(),
        edges=new_edges,
        edge_markers=None if mesh.edge_markers is None else mesh.edge_markers.copy(),
        triangle_coordinates=new_nodes[new_triangles].copy(),
    )


def renumber_with_rcm(mesh: Mesh) -> tuple[Mesh, int, int]:
    conn = build_connectivity(mesh)
    bw_before = compute_bandwidth(conn.adjacency)
    order = reverse_cuthill_mckee_order(conn.adjacency)
    new_mesh = apply_renumbering(mesh, order)
    new_conn = build_connectivity(new_mesh)
    bw_after = compute_bandwidth(new_conn.adjacency)
    return new_mesh, bw_before, bw_after


def sparsity_pattern(adjacency: list) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = [], []
    for i, neigh in enumerate(adjacency):
        rows.append(i)
        cols.append(i)
        for j in neigh:
            rows.append(i)
            cols.append(j)
    return np.array(rows), np.array(cols)
