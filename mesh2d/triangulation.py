from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import triangle as tr

from .geometry import Domain


@dataclass
class Mesh:
    nodes: np.ndarray
    triangles: np.ndarray
    node_markers: np.ndarray
    triangle_attributes: np.ndarray = field(default=None)
    edges: np.ndarray = field(default=None)
    edge_markers: np.ndarray = field(default=None)
    triangle_coordinates: np.ndarray = field(default=None)

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_triangles(self) -> int:
        return self.triangles.shape[0]

    def boundary_nodes(self, marker: int | None = None) -> np.ndarray:
        if marker is None:
            return np.where(self.node_markers != 0)[0]
        return np.where(self.node_markers == marker)[0]

    def boundary_edges(self, marker: int | None = None) -> np.ndarray:
        if self.edges is None or len(self.edges) == 0:
            return np.empty((0, 2), dtype=int)
        if self.edge_markers is None:
            return self.edges.copy() if marker is None else np.empty((0, 2), dtype=int)
        mask = (self.edge_markers != 0) if marker is None else (self.edge_markers == marker)
        return self.edges[mask]

    def characteristic_size(self) -> float:
        if self.n_triangles == 0:
            return 0.0
        coords = self.triangle_coordinates
        if coords is None:
            coords = self.nodes[self.triangles]
        d01 = np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1)
        d12 = np.linalg.norm(coords[:, 2] - coords[:, 1], axis=1)
        d20 = np.linalg.norm(coords[:, 0] - coords[:, 2], axis=1)
        return float(np.max(np.maximum(np.maximum(d01, d12), d20)))

    def triangle_areas(self) -> np.ndarray:
        coords = self.triangle_coordinates
        if coords is None:
            coords = self.nodes[self.triangles]
        side_a = np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1)
        side_b = np.linalg.norm(coords[:, 2] - coords[:, 1], axis=1)
        side_c = np.linalg.norm(coords[:, 0] - coords[:, 2], axis=1)
        semiperimeter = (side_a + side_b + side_c) / 2.0
        heron_product = (
            semiperimeter
            * (semiperimeter - side_a)
            * (semiperimeter - side_b)
            * (semiperimeter - side_c)
        )
        return np.sqrt(np.maximum(heron_product, 0.0))

    def triangle_min_angles_deg(self) -> np.ndarray:
        p0 = self.nodes[self.triangles[:, 0]]
        p1 = self.nodes[self.triangles[:, 1]]
        p2 = self.nodes[self.triangles[:, 2]]

        def angle_at(a, b, c):
            v1 = b - a
            v2 = c - a
            cos_a = np.sum(v1 * v2, axis=1) / (
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-300
            )
            cos_a = np.clip(cos_a, -1.0, 1.0)
            return np.degrees(np.arccos(cos_a))

        a0 = angle_at(p0, p1, p2)
        a1 = angle_at(p1, p2, p0)
        a2 = angle_at(p2, p0, p1)
        return np.minimum(np.minimum(a0, a1), a2)

    def copy(self) -> "Mesh":
        return Mesh(
            nodes=self.nodes.copy(),
            triangles=self.triangles.copy(),
            node_markers=self.node_markers.copy(),
            triangle_attributes=None
            if self.triangle_attributes is None
            else self.triangle_attributes.copy(),
            edges=None if self.edges is None else self.edges.copy(),
            edge_markers=None if self.edge_markers is None else self.edge_markers.copy(),
            triangle_coordinates=None
            if self.triangle_coordinates is None
            else self.triangle_coordinates.copy(),
        )


def _orient_triangles_ccw(nodes: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    triangles = np.asarray(triangles, dtype=int).copy()
    p0 = nodes[triangles[:, 0]]
    p1 = nodes[triangles[:, 1]]
    p2 = nodes[triangles[:, 2]]
    signed_double_area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p2[:, 0] - p0[:, 0]
    ) * (p1[:, 1] - p0[:, 1])
    clockwise = signed_double_area < 0.0
    triangles[clockwise, 1], triangles[clockwise, 2] = (
        triangles[clockwise, 2],
        triangles[clockwise, 1],
    )
    return triangles


class DelaunayMesher:
    def __init__(
        self,
        min_angle_deg: float = 20.0,
        max_area: float | None = None,
        enforce_conforming_delaunay: bool = True,
    ):
        self.min_angle_deg = min_angle_deg
        self.max_area = max_area
        self.enforce_conforming_delaunay = enforce_conforming_delaunay

    def _build_switches(self, has_regions: bool) -> str:
        switches = "pz"
        if self.enforce_conforming_delaunay:
            switches += "D"
        if self.min_angle_deg is not None:
            switches += f"q{self.min_angle_deg:.4f}"
        if self.max_area is not None:
            switches += f"a{self.max_area:.8f}"
        if has_regions:
            switches += "A"
        return switches

    @staticmethod
    def _mesh_from_triangle_result(result: dict) -> Mesh:
        nodes = np.asarray(result["vertices"], dtype=float)
        triangles = _orient_triangles_ccw(nodes, result["triangles"])
        node_markers = np.asarray(
            result.get("vertex_markers", np.zeros((nodes.shape[0], 1), dtype=int))
        ).reshape(-1)
        tri_attrs = (
            np.asarray(result["triangle_attributes"]).reshape(-1)
            if "triangle_attributes" in result
            else None
        )
        edges = np.asarray(result["segments"], dtype=int) if "segments" in result else None
        edge_markers = (
            np.asarray(result["segment_markers"]).reshape(-1)
            if "segment_markers" in result
            else None
        )
        return Mesh(
            nodes=nodes,
            triangles=triangles,
            node_markers=node_markers,
            triangle_attributes=tri_attrs,
            edges=edges,
            edge_markers=edge_markers,
            triangle_coordinates=nodes[triangles].copy(),
        )

    def triangulate(self, domain: Domain) -> Mesh:
        tri_input = domain.to_triangle_input()
        has_regions = "regions" in tri_input
        switches = self._build_switches(has_regions)
        result = tr.triangulate(tri_input, switches)
        return self._mesh_from_triangle_result(result)

    def refine(
        self,
        mesh: Mesh,
        new_min_angle_deg: float | None = None,
        new_max_area: float | None = None,
    ) -> Mesh:
        min_angle = self.min_angle_deg if new_min_angle_deg is None else new_min_angle_deg
        max_area = self.max_area if new_max_area is None else new_max_area

        tri_input = {
            "vertices": mesh.nodes,
            "triangles": mesh.triangles,
            "vertex_markers": mesh.node_markers.reshape(-1, 1),
        }
        if mesh.triangle_attributes is not None:
            tri_input["triangle_attributes"] = mesh.triangle_attributes.reshape(-1, 1)
        if mesh.edges is not None and mesh.edge_markers is not None:
            tri_input["segments"] = mesh.edges
            tri_input["segment_markers"] = mesh.edge_markers.reshape(-1, 1)

        switches = "rpz"
        if self.enforce_conforming_delaunay:
            switches += "D"
        if min_angle is not None:
            switches += f"q{min_angle:.4f}"
        if max_area is not None:
            switches += f"a{max_area:.8f}"

        result = tr.triangulate(tri_input, switches)
        return self._mesh_from_triangle_result(result)


def verify_delaunay(mesh: Mesh, tol: float = 1e-9) -> tuple[bool, int]:
    nodes = mesh.nodes
    violations = 0
    for tri in mesh.triangles:
        a, b, c = nodes[tri[0]], nodes[tri[1]], nodes[tri[2]]
        ax, ay = a
        bx, by = b
        cx, cy = c
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-14:
            continue
        ux = (
            (ax ** 2 + ay ** 2) * (by - cy)
            + (bx ** 2 + by ** 2) * (cy - ay)
            + (cx ** 2 + cy ** 2) * (ay - by)
        ) / d
        uy = (
            (ax ** 2 + ay ** 2) * (cx - bx)
            + (bx ** 2 + by ** 2) * (ax - cx)
            + (cx ** 2 + cy ** 2) * (bx - ax)
        ) / d
        r2 = (ax - ux) ** 2 + (ay - uy) ** 2
        dist2 = (nodes[:, 0] - ux) ** 2 + (nodes[:, 1] - uy) ** 2
        inside = dist2 < (r2 - tol)
        inside[tri] = False
        if np.any(inside):
            violations += int(np.sum(inside))
    return violations == 0, violations
