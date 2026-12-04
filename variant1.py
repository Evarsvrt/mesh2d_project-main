import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mesh2d import (
    DelaunayMesher,
    build_connectivity,
    compute_bandwidth,
    compute_errors,
    exact_variant1,
    plot_variant1_summary,
    renumber_with_rcm,
    run_convergence_study,
    solve_problem,
    variant1_domain,
    variant1_problem,
    verify_solution,
)


def _fmt_opt(val, fmt=".2e"):
    return "—" if val is None else format(val, fmt)


def main(save_plot: bool = False) -> None:
    prob = variant1_problem()

    print("=" * 72)
    print("ЗАВДАННЯ №4: ВАРІАНТ №1 (-Δu = 2, катети u=0, гіпотенуза ∂u/∂ν=0)")
    print("=" * 72)

    mesh = DelaunayMesher(min_angle_deg=30.0, max_area=0.002).triangulate(variant1_domain())
    bw_before = compute_bandwidth(build_connectivity(mesh).adjacency)
    mesh, bw_before, bw_after = renumber_with_rcm(mesh)

    sol = solve_problem(mesh, prob)
    sr = sol.solver_result
    rep = verify_solution(mesh, prob, sol.q)
    ex = exact_variant1(mesh.nodes[:, 0], mesh.nodes[:, 1])
    errs = compute_errors(mesh, sol.q, exact_variant1)

    print("\n1) Сітка та СЛАР (штрафний метод, RCM):")
    print(f"   Вузлів={mesh.n_nodes}, трикутників={mesh.n_triangles}, h={errs.h_max:.4f}")
    print(f"   Ширина стрічки RCM: {bw_before} -> {bw_after}")
    print(f"   Нев'язка ||Aq - F||_2 = {sr.residual_l2:.2e}, час = {sr.solve_time_ms:.2f} мс")

    print("\n2) Вірогідність і виконання граничних умов:")
    print(f"   u_min = {rep.u_min:.6f} у ({rep.u_min_point[0]:.3f}, {rep.u_min_point[1]:.3f})")
    print(f"   u_max = {rep.u_max:.6f} (точне={ex.max():.6f}) у "
          f"({rep.u_max_point[0]:.3f}, {rep.u_max_point[1]:.3f})")
    print(f"   Похибка Діріхле (катети)     = {_fmt_opt(rep.dirichlet_max_err)}")
    print(f"   Нев'язка Неймана (гіпотенуза) = {_fmt_opt(rep.neumann_l2_err)}")

    print("\n3) Збіжність при згущенні сітки (порівняння з точним розв'язком):")
    conv = run_convergence_study(max_areas=(0.02, 0.005, 0.00125, 0.0003))
    print("   max_area | вузлів |  трик. |   h    |  L_inf   |   L_2    | EOC_L2")
    for r in conv:
        print(
            f"   {r['max_area']:<8.5f} | {r['n_nodes']:>6} | {r['n_triangles']:>6} | "
            f"{r['h']:6.4f} | {r['err_linf']:8.2e} | {r['err_l2']:8.2e} | {_fmt_opt(r['eoc_l2'], '6.2f')}"
        )

    if save_plot:
        fig = plot_variant1_summary(mesh, sol.q, ex, conv)
        fig.savefig("variant1_result.png", dpi=130)
        plt.close(fig)
        print("\nЗбережено зведену візуалізацію: variant1_result.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Розв'язання Варіанта №1 (Завдання №4)")
    parser.add_argument("--save", action="store_true", help="Зберегти variant1_result.png")
    args = parser.parse_args()
    main(save_plot=args.save)
