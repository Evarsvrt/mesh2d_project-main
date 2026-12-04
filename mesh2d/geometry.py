from __future__ import annotations
import numpy as np


class Domain:
    def __init__(self):
        self._points: list[list[float]] = []
        self._segments: list[list[int]] = []
        self._segment_markers: list[int] = []
        self._holes: list[list[float]] = []
        self._regions: list[list[float]] = []

    def add_polyline(self, points_xy, marker: int = 1, closed: bool = True) -> list[int]:
        points_xy = np.asarray(points_xy, dtype=float)
        start_idx = len(self._points)
        idx = list(range(start_idx, start_idx + len(points_xy)))
        self._points.extend(points_xy.tolist())

        n = len(points_xy)
        rng = range(n) if closed else range(n - 1)
        for k in rng:
            i = idx[k]
            j = idx[(k + 1) % n]
            self._segments.append([i, j])
            self._segment_markers.append(marker)
        return idx

    def add_boundary(self, points_xy, markers) -> list[int]:
        points_xy = np.asarray(points_xy, dtype=float)
        n = len(points_xy)
        if np.isscalar(markers):
            markers = [markers] * n
        if len(markers) != n:
            raise ValueError("довжина markers має дорівнювати кількості вершин контуру")

        start_idx = len(self._points)
        idx = list(range(start_idx, start_idx + n))
        self._points.extend(points_xy.tolist())
        for k in range(n):
            i = idx[k]
            j = idx[(k + 1) % n]
            self._segments.append([i, j])
            self._segment_markers.append(int(markers[k]))
        return idx

    def add_hole(self, xy) -> None:
        self._holes.append([float(xy[0]), float(xy[1])])

    def add_region(self, xy, attribute: int, max_area: float) -> None:
        self._regions.append([float(xy[0]), float(xy[1]), float(attribute), float(max_area)])

    def add_refinement_zone_circle(
        self, cx, cy, r, max_area_inside, n_segments: int = 24, background_attr: int = 0
    ) -> None:
        ang = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
        pts = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])
        self.add_polyline(pts, marker=0, closed=True)
        self.add_region((cx, cy), attribute=background_attr + 1, max_area=max_area_inside)

    def add_refinement_zone_rect(
        self, x0, y0, x1, y1, max_area_inside, background_attr: int = 0
    ) -> None:
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        self.add_polyline(pts, marker=0, closed=True)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.add_region((cx, cy), attribute=background_attr + 1, max_area=max_area_inside)

    def add_background_region(self, xy, attribute: int, max_area: float) -> None:
        self.add_region(xy, attribute=attribute, max_area=max_area)

    def to_triangle_input(self) -> dict:
        data = {
            "vertices": np.asarray(self._points, dtype=float),
            "segments": np.asarray(self._segments, dtype=int),
            "segment_markers": np.asarray(self._segment_markers, dtype=int),
        }
        if self._holes:
            data["holes"] = np.asarray(self._holes, dtype=float)
        if self._regions:
            data["regions"] = np.asarray(self._regions, dtype=float)
        return data

    @property
    def n_points(self) -> int:
        return len(self._points)

    @property
    def boundary_markers(self) -> list[int]:
        return sorted({m for m in self._segment_markers if m != 0})


def rectangle_domain(
    width: float, height: float, x0: float = 0.0, y0: float = 0.0, markers=(1, 2, 3, 4)
) -> Domain:
    dom = Domain()
    pts = np.array([[x0, y0], [x0 + width, y0], [x0 + width, y0 + height], [x0, y0 + height]])
    edge_markers = [markers[0], markers[1], markers[2], markers[3]]
    dom.add_boundary(pts, edge_markers)
    return dom


def circle_domain(
    cx: float, cy: float, r: float, n_segments: int = 48, markers=(1, 2, 3, 4)
) -> Domain:
    dom = Domain()
    ang = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    pts = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])
    quarter = n_segments // 4
    edge_markers = [markers[min(k // quarter, len(markers) - 1)] for k in range(n_segments)]
    dom.add_boundary(pts, edge_markers)
    return dom


def polygon_domain(points_xy, marker: int = 1) -> Domain:
    dom = Domain()
    dom.add_polyline(points_xy, marker=marker, closed=True)
    return dom


def polygon_domain_multi_marker(edges_with_markers) -> Domain:
    all_points = []
    all_markers = []
    for run_points, marker in edges_with_markers:
        run_points = np.atleast_2d(np.asarray(run_points, dtype=float))
        for p in run_points:
            all_points.append(p)
            all_markers.append(marker)

    dom = Domain()
    dom.add_boundary(np.array(all_points), all_markers)
    return dom


def rectangle_with_hole_domain(
    width,
    height,
    hole_cx,
    hole_cy,
    hole_r,
    outer_markers=(1, 2, 3, 4),
    hole_marker=5,
    n_hole_segments=32,
) -> Domain:
    dom = rectangle_domain(width, height, markers=outer_markers)
    ang = np.linspace(0.0, 2.0 * np.pi, n_hole_segments, endpoint=False)
    hole_pts = np.column_stack([hole_cx + hole_r * np.cos(ang), hole_cy + hole_r * np.sin(ang)])
    dom.add_polyline(hole_pts, marker=hole_marker, closed=True)
    dom.add_hole((hole_cx, hole_cy))
    return dom


def variant1_domain() -> Domain:
    dom = Domain()
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
    dom.add_boundary(pts, markers=[1, 2, 1])
    return dom


def point_in_polygon(pt, poly) -> bool:
    x, y = float(pt[0]), float(pt[1])
    n = len(poly)
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-300)
            if x < x_int:
                inside = not inside
    return inside


def parse_polygon_text(text: str) -> np.ndarray:
    pts = []
    for line in text.strip().splitlines():
        line = line.strip().replace(";", ",")
        if not line:
            continue
        parts = [s.strip() for s in line.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Очікується пара координат 'x, y', отримано: {line!r}")
        pts.append([float(parts[0]), float(parts[1])])
    return np.array(pts, dtype=float)


def outer_polygon_points(kind: str, params: dict) -> list[tuple[float, float]]:
    if kind == "Варіант 1 (трикутник)":
        return [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    if kind in ("Прямокутник", "Прямокутник з отвором"):
        w, h = float(params["w"]), float(params["h"])
        return [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    if kind == "Круг":
        r = float(params["radius"])
        ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        return [(float(r * np.cos(a)), float(r * np.sin(a))) for a in ang]
    return [(float(p[0]), float(p[1])) for p in params["poly_points"]]


def validate_refine_zone(kind: str, params: dict) -> None:
    outer = outer_polygon_points(kind, params)

    if params["refine_shape"] == "коло":
        cx, cy, r = float(params["rz_cx"]), float(params["rz_cy"]), float(params["rz_r"])
        ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        zone_pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
    else:
        x0, y0 = float(params["rz_x0"]), float(params["rz_y0"])
        x1, y1 = float(params["rz_x1"]), float(params["rz_y1"])
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Прямокутна зона згущення: X0<X1 та Y0<Y1 мають виконуватись.")
        zone_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    for p in zone_pts:
        if not point_in_polygon(p, outer):
            raise ValueError(
                "Зона згущення виходить за межі області (або торкається її межі). "
                "Зменшіть розмір зони чи перемістіть її ближче до центру області."
            )

    if kind == "Прямокутник з отвором":
        hcx, hcy, hr = float(params["hole_cx"]), float(params["hole_cy"]), float(params["hole_r"])
        for p in zone_pts:
            if (p[0] - hcx) ** 2 + (p[1] - hcy) ** 2 <= hr ** 2:
                raise ValueError("Зона згущення перетинає отвір у пластині.")


def pick_background_point(kind: str, params: dict, outer_poly) -> tuple[float, float]:
    if params["refine_shape"] == "коло":
        rz_cx, rz_cy, rz_r2 = float(params["rz_cx"]), float(params["rz_cy"]), float(params["rz_r"]) ** 2
        rz_check = lambda p: (p[0] - rz_cx) ** 2 + (p[1] - rz_cy) ** 2 <= rz_r2
    else:
        x0, y0 = float(params["rz_x0"]), float(params["rz_y0"])
        x1, y1 = float(params["rz_x1"]), float(params["rz_y1"])
        rz_check = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1

    if kind == "Прямокутник з отвором":
        hcx, hcy, hr2 = float(params["hole_cx"]), float(params["hole_cy"]), float(params["hole_r"]) ** 2
        hole_check = lambda p: (p[0] - hcx) ** 2 + (p[1] - hcy) ** 2 <= hr2
    else:
        hole_check = lambda p: False

    outer_arr = np.asarray(outer_poly, dtype=float)
    centroid = outer_arr.mean(axis=0)
    candidates = [(float(centroid[0]), float(centroid[1]))]
    for t in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95):
        for v in outer_arr:
            pt = v * (1.0 - t) + centroid * t
            candidates.append((float(pt[0]), float(pt[1])))

    for pt in candidates:
        if point_in_polygon(pt, outer_poly) and not rz_check(pt) and not hole_check(pt):
            return pt
    raise ValueError(
        "Не вдалося підібрати точку для фонової підобласті густини сітки "
        "-- спробуйте зменшити зону згущення."
    )


def build_domain_from_params(params: dict) -> Domain:
    kind = params["kind"]

    if kind == "Варіант 1 (трикутник)":
        dom = variant1_domain()
    elif kind == "Прямокутник":
        dom = rectangle_domain(params["w"], params["h"], markers=(1, 2, 3, 4))
    elif kind == "Прямокутник з отвором":
        dom = rectangle_with_hole_domain(
            params["w"], params["h"], params["hole_cx"], params["hole_cy"],
            params["hole_r"], outer_markers=(1, 2, 3, 4), hole_marker=5,
        )
    elif kind == "Круг":
        dom = circle_domain(0.0, 0.0, params["radius"], n_segments=64, markers=(1, 2, 3, 4))
    else:
        dom = polygon_domain(params["poly_points"], marker=1)

    if params.get("use_refine_zone"):
        validate_refine_zone(kind, params)
        if params["refine_shape"] == "коло":
            dom.add_refinement_zone_circle(
                params["rz_cx"], params["rz_cy"], params["rz_r"],
                max_area_inside=params["rz_area"], n_segments=24,
            )
        else:
            dom.add_refinement_zone_rect(
                params["rz_x0"], params["rz_y0"], params["rz_x1"], params["rz_y1"],
                max_area_inside=params["rz_area"],
            )
        outer_poly = outer_polygon_points(kind, params)
        background_pt = pick_background_point(kind, params, outer_poly)
        dom.add_background_region(background_pt, attribute=0, max_area=params["max_area"])

    return dom
