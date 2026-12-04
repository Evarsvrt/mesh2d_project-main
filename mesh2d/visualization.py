from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d import Axes3D

from .triangulation import Mesh
from .connectivity import sparsity_pattern

PINK_BG = "#fff7fa"
PINK_GRID = "#f4c2d7"
PINK_TEXT = "#5c0b30"
PINK_EDGE = "#ad1457"
PINK_NODE = "#e91e63"
PINK_DARK = "#4a0724"

PINK_CMAP_SOLUTION = "RdPu"
PINK_CMAP_ERROR = LinearSegmentedColormap.from_list(
    "pink_error", ["#fff5f8", "#f8bbd0", "#f06292", "#d81b60", "#880e4f"]
)
PINK_CMAP_REGIONS = LinearSegmentedColormap.from_list(
    "pink_regions", ["#fce4ec", "#f8bbd0", "#f48fb1", "#ec407a"]
)

_MARKER_COLORS = [
    "#f48fb1", "#e91e63", "#8e24aa", "#ff5c8a",
    "#c2185b", "#ab47bc", "#ff80ab", "#880e4f",
]


def _style_pink_axes(ax, grid: bool = False):
    ax.set_facecolor(PINK_BG)
    if ax.figure is not None:
        ax.figure.patch.set_facecolor("#fffafc")
    for spine in ax.spines.values():
        spine.set_color("#d884a6")
        spine.set_linewidth(0.9)
    ax.tick_params(colors=PINK_TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(PINK_TEXT)
    ax.yaxis.label.set_color(PINK_TEXT)
    ax.title.set_color(PINK_TEXT)
    ax.title.set_fontweight("bold")
    if grid:
        ax.grid(True, color=PINK_GRID, linestyle="--", linewidth=0.6, alpha=0.75)


def plot_mesh(
    mesh: Mesh,
    ax=None,
    show_nodes: bool = True,
    show_node_ids: bool = False,
    show_tri_ids: bool = False,
    title: str = "Сітка скінченних елементів",
    color_by_attribute: bool = False,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)

    if color_by_attribute and mesh.triangle_attributes is not None:
        ax.tripcolor(
            tri, facecolors=mesh.triangle_attributes, cmap=PINK_CMAP_REGIONS,
            edgecolors="#880e4f", linewidth=0.45, alpha=0.92,
        )
    else:
        ax.triplot(tri, color=PINK_EDGE, linewidth=0.55)

    if show_nodes:
        ax.plot(
            mesh.nodes[:, 0], mesh.nodes[:, 1], "o", color=PINK_NODE,
            markersize=2.5, zorder=3,
        )

    if show_node_ids and mesh.n_nodes <= 300:
        for i, (x, y) in enumerate(mesh.nodes):
            ax.annotate(
                str(i), (x, y), fontsize=6, color="#880e4f",
                xytext=(2, 2), textcoords="offset points",
            )

    if show_tri_ids and mesh.n_triangles <= 300:
        centroids = mesh.nodes[mesh.triangles].mean(axis=1)
        for i, (x, y) in enumerate(centroids):
            ax.annotate(str(i), (x, y), fontsize=6, color="#ab47bc", ha="center")

    ax.set_aspect("equal")
    ax.set_title(title)
    _style_pink_axes(ax)
    return ax


def plot_boundary_markers(mesh: Mesh, ax=None, title: str = "Маркування граничних умов"):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)
    ax.triplot(tri, color="#f8bbd0", linewidth=0.5, zorder=1)

    markers_set = set(int(m) for m in mesh.node_markers if m != 0)
    if mesh.edge_markers is not None:
        markers_set.update(int(m) for m in mesh.edge_markers if m != 0)
    markers = sorted(markers_set)

    for m in markers:
        color = _MARKER_COLORS[m % len(_MARKER_COLORS)]
        labeled = False
        if mesh.edges is not None and mesh.edge_markers is not None:
            edge_idx = np.where(mesh.edge_markers == m)[0]
            for e in mesh.edges[edge_idx]:
                pts = mesh.nodes[e]
                ax.plot(
                    pts[:, 0], pts[:, 1], "-", color=color, linewidth=2.4,
                    label=f"маркер {m}" if not labeled else None, zorder=2,
                )
                labeled = True
        idx = np.where(mesh.node_markers == m)[0]
        if len(idx) > 0:
            ax.plot(
                mesh.nodes[idx, 0], mesh.nodes[idx, 1], "o", color=color,
                markersize=4.8, label=f"маркер {m}" if not labeled else None, zorder=3,
            )

    ax.set_aspect("equal")
    ax.set_title(title)
    _style_pink_axes(ax)
    if markers:
        ax.legend(loc="best", fontsize=8, facecolor=PINK_BG, edgecolor=PINK_GRID)
    return ax


def plot_sparsity(adjacency, ax=None, title: str = "Портрет матриці"):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    rows, cols = sparsity_pattern(adjacency)
    ax.scatter(cols, rows, s=1.4, color="#c2185b", alpha=0.85)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("номер стовпця (вузол j)")
    ax.set_ylabel("номер рядка (вузол i)")
    _style_pink_axes(ax, grid=True)
    return ax


def plot_solution_2d(
    mesh: Mesh,
    q: np.ndarray,
    ax=None,
    levels: int = 20,
    show_mesh: bool = False,
    show_contours: bool = True,
    title: str = "Розв'язок МСЕ u_h",
):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5.5))
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)
    cs = ax.tricontourf(tri, q, levels=levels, cmap=PINK_CMAP_SOLUTION)
    if show_contours:
        ax.tricontour(
            tri, q, levels=min(10, levels), colors="#6a0b37",
            linewidths=0.45, alpha=0.45,
        )
    if show_mesh:
        ax.triplot(tri, color="#880e4f", linewidth=0.25, alpha=0.35)
    cb = ax.figure.colorbar(cs, ax=ax, shrink=0.9)
    cb.ax.tick_params(colors=PINK_TEXT, labelsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title)
    _style_pink_axes(ax)
    return ax


def plot_solution_3d(
    mesh: Mesh,
    q: np.ndarray,
    ax=None,
    title: str = "3D-поверхня розв'язку u_h",
):
    if ax is None:
        fig = plt.figure(figsize=(7, 5.5), facecolor="#fffafc")
        ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(PINK_BG)
    if ax.figure is not None:
        ax.figure.patch.set_facecolor("#fffafc")

    surf = ax.plot_trisurf(
        mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles, q,
        cmap=PINK_CMAP_SOLUTION, edgecolor="#880e4f", linewidth=0.18, alpha=0.96,
    )
    ax.xaxis.set_pane_color((1.0, 0.96, 0.98, 1.0))
    ax.yaxis.set_pane_color((1.0, 0.96, 0.98, 1.0))
    ax.zaxis.set_pane_color((0.99, 0.93, 0.96, 1.0))
    ax.tick_params(colors=PINK_TEXT, labelsize=8)
    ax.set_xlabel("x₁", color=PINK_TEXT, labelpad=6)
    ax.set_ylabel("x₂", color=PINK_TEXT, labelpad=6)
    ax.set_zlabel("u_h", color=PINK_TEXT, labelpad=6)
    ax.set_title(title, color=PINK_TEXT, fontweight="bold")
    cb = ax.figure.colorbar(surf, ax=ax, shrink=0.68, pad=0.14)
    cb.ax.tick_params(colors=PINK_TEXT, labelsize=8)
    return ax


def plot_error_2d(
    mesh: Mesh,
    err_nodes: np.ndarray,
    ax=None,
    levels: int = 20,
    title: str = "Абсолютна похибка |u_h - u_точне|",
):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5.5))
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)
    cs = ax.tricontourf(tri, err_nodes, levels=levels, cmap=PINK_CMAP_ERROR)
    cb = ax.figure.colorbar(cs, ax=ax, shrink=0.9)
    cb.ax.tick_params(colors=PINK_TEXT, labelsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title)
    _style_pink_axes(ax)
    return ax


def plot_convergence(
    records: list[dict],
    ax=None,
    title: str = "Збіжність похибки від кроку h (log-log)",
):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    h = np.array([r["h"] for r in records], dtype=float)
    e_inf = np.array([r["err_linf"] for r in records], dtype=float)
    e_l2 = np.array([r["err_l2"] for r in records], dtype=float)

    valid_inf = e_inf > 1e-15
    valid_l2 = e_l2 > 1e-15
    if np.any(valid_inf):
        ax.loglog(h[valid_inf], e_inf[valid_inf], "o-", color="#e91e63", linewidth=2.0, label="L_∞ (вузли)")
    if np.any(valid_l2):
        ax.loglog(h[valid_l2], e_l2[valid_l2], "s-", color="#ad1457", linewidth=2.0, label="L₂")
        ref2 = e_l2[valid_l2][0] * (h / h[valid_l2][0]) ** 2
        ax.loglog(h, ref2, ":", color="#f06292", linewidth=1.6, label="Опора O(h²)")

    ax.set_xlabel("Характерний крок сітки h")
    ax.set_ylabel("Норма похибки")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8.5, facecolor=PINK_BG, edgecolor=PINK_GRID)
    _style_pink_axes(ax, grid=True)
    return ax


def plot_variant1_summary(
    mesh: Mesh,
    q: np.ndarray,
    ex: np.ndarray,
    conv_records: list[dict],
):
    fig = plt.figure(figsize=(13.5, 10.5), facecolor="#fffafc")
    ax00 = fig.add_subplot(2, 2, 1)
    ax01 = fig.add_subplot(2, 2, 2, projection="3d")
    ax10 = fig.add_subplot(2, 2, 3)
    ax11 = fig.add_subplot(2, 2, 4)

    plot_solution_2d(
        mesh, q, ax=ax00, show_mesh=True,
        title=f"Розв'язок МСЕ u_h ({mesh.n_triangles} трик.)",
    )
    plot_solution_3d(mesh, q, ax=ax01, title="3D-поверхня u_h(x₁, x₂)")
    plot_error_2d(mesh, np.abs(q - ex), ax=ax10, title="Похибка |u_h - u_точне|")
    plot_convergence(conv_records, ax=ax11, title="Збіжність норм L_∞ та L₂")

    fig.tight_layout(pad=2.0)
    return fig
