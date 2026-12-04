from .geometry import (
    Domain,
    rectangle_domain,
    circle_domain,
    polygon_domain,
    polygon_domain_multi_marker,
    rectangle_with_hole_domain,
    variant1_domain,
    point_in_polygon,
    parse_polygon_text,
    outer_polygon_points,
    validate_refine_zone,
    pick_background_point,
    build_domain_from_params,
)
from .triangulation import DelaunayMesher, Mesh, verify_delaunay
from .connectivity import (
    Connectivity,
    build_connectivity,
    compute_bandwidth,
    compute_profile,
    cuthill_mckee_order,
    reverse_cuthill_mckee_order,
    apply_renumbering,
    renumber_with_rcm,
    sparsity_pattern,
)
from .boundary import (
    EPS,
    BIG,
    BoundaryCondition,
    local_boundary_matrices,
    apply_boundary_conditions,
)
from .solver import (
    SolverResult,
    matrix_bandwidth,
    solve_slae,
)
from .fem import (
    Problem,
    FEMSolution,
    triangle_geometry,
    triangle_geometry_signed,
    local_matrices,
    assemble_interior,
    assemble,
    solve_problem,
    solve,
)
from .analysis import (
    ErrorMetrics,
    VerificationReport,
    variant1_problem,
    exact_variant1,
    compute_element_gradients,
    compute_errors,
    verify_solution,
    run_convergence_study,
)
from .visualization import (
    plot_mesh,
    plot_boundary_markers,
    plot_sparsity,
    plot_solution_2d,
    plot_solution_3d,
    plot_error_2d,
    plot_convergence,
    plot_variant1_summary,
)

__all__ = [
    "Domain", "rectangle_domain", "circle_domain", "polygon_domain",
    "polygon_domain_multi_marker", "rectangle_with_hole_domain", "variant1_domain",
    "point_in_polygon", "parse_polygon_text", "outer_polygon_points",
    "validate_refine_zone", "pick_background_point", "build_domain_from_params",
    "DelaunayMesher", "Mesh", "verify_delaunay",
    "Connectivity", "build_connectivity", "compute_bandwidth", "compute_profile",
    "cuthill_mckee_order", "reverse_cuthill_mckee_order",
    "apply_renumbering", "renumber_with_rcm", "sparsity_pattern",
    "EPS", "BIG", "BoundaryCondition", "local_boundary_matrices",
    "apply_boundary_conditions",
    "SolverResult", "matrix_bandwidth", "solve_slae",
    "Problem", "FEMSolution", "triangle_geometry", "triangle_geometry_signed",
    "local_matrices", "assemble_interior", "assemble", "solve_problem", "solve",
    "ErrorMetrics", "VerificationReport", "variant1_problem", "exact_variant1",
    "compute_element_gradients", "compute_errors", "verify_solution", "run_convergence_study",
    "plot_mesh", "plot_boundary_markers", "plot_sparsity",
    "plot_solution_2d", "plot_solution_3d", "plot_error_2d",
    "plot_convergence", "plot_variant1_summary",
]
