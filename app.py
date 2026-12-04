import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from mesh2d import (
    DelaunayMesher,
    build_connectivity,
    build_domain_from_params,
    compute_bandwidth,
    compute_errors,
    exact_variant1,
    outer_polygon_points,
    parse_polygon_text,
    plot_boundary_markers,
    plot_convergence,
    plot_error_2d,
    plot_mesh,
    plot_solution_2d,
    plot_solution_3d,
    plot_sparsity,
    renumber_with_rcm,
    run_convergence_study,
    solve_problem,
    variant1_domain,
    variant1_problem,
    verify_delaunay,
    verify_solution,
)

st.set_page_config(page_title="МСЕ та Тріангуляція Делоне 2D", layout="wide")
st.title("🌸 Скінченні елементи та тріангуляція Делоне 2D")
st.caption("Варіант №1: тріангуляція Делоне, RCM-нумерація та розв'язання крайової задачі МСЕ.")

DOMAIN_KINDS = [
    "Варіант 1 (трикутник)",
    "Прямокутник",
    "Прямокутник з отвором",
    "Круг",
    "Довільний багатокутник",
]


def sidebar_geometry_inputs(
    label_suffix: str = "",
    defaults: dict | None = None,
    allow_refine_zone: bool = True,
    default_kind: str = "Прямокутник",
    default_area: float = 0.05,
) -> dict:
    d = defaults or {}
    p: dict = {}
    st.markdown(f"##### Геометрія області {label_suffix}")
    chosen_default = d.get("kind", default_kind)
    p["kind"] = st.selectbox(
        "Тип області", DOMAIN_KINDS,
        index=DOMAIN_KINDS.index(chosen_default),
        key=f"kind{label_suffix}",
    )

    if p["kind"] == "Прямокутник":
        c1, c2 = st.columns(2)
        p["w"] = c1.number_input("Ширина", 0.1, 20.0, d.get("w", 2.0), key=f"w{label_suffix}")
        p["h"] = c2.number_input("Висота", 0.1, 20.0, d.get("h", 1.0), key=f"h{label_suffix}")

    elif p["kind"] == "Прямокутник з отвором":
        c1, c2 = st.columns(2)
        p["w"] = c1.number_input("Ширина", 0.1, 20.0, d.get("w", 2.0), key=f"w{label_suffix}")
        p["h"] = c2.number_input("Висота", 0.1, 20.0, d.get("h", 1.0), key=f"h{label_suffix}")
        c3, c4, c5 = st.columns(3)
        p["hole_cx"] = c3.number_input("Отвір: X", 0.0, p["w"], d.get("hole_cx", p["w"] / 2), key=f"hx{label_suffix}")
        p["hole_cy"] = c4.number_input("Отвір: Y", 0.0, p["h"], d.get("hole_cy", p["h"] / 2), key=f"hy{label_suffix}")
        p["hole_r"] = c5.number_input("Отвір: радіус", 0.01, min(p["w"], p["h"]) / 2.5, d.get("hole_r", 0.2), key=f"hr{label_suffix}")

    elif p["kind"] == "Круг":
        p["radius"] = st.number_input("Радіус", 0.1, 20.0, d.get("radius", 1.0), key=f"r{label_suffix}")

    elif p["kind"] == "Довільний багатокутник":
        default_txt = d.get("poly_text", "0,0\n2,0\n2.5,1\n1,2\n-0.5,1")
        txt = st.text_area(
            "Вершини багатокутника (x, y на кожному рядку)",
            value=default_txt, height=110, key=f"poly{label_suffix}",
        )
        try:
            pts = parse_polygon_text(txt)
            if len(pts) < 3:
                st.error("Потрібно щонайменше 3 точки.")
                pts = parse_polygon_text(default_txt)
        except Exception as exc:
            st.error(f"Помилка розбору точок: {exc}")
            pts = parse_polygon_text(default_txt)
        p["poly_points"] = pts

    else:
        st.caption("Трикутник (0,0)-(1,0)-(0,1): катети (маркер 1), гіпотенуза (маркер 2).")

    st.markdown(f"##### Параметри сітки {label_suffix}")
    p["min_angle"] = st.slider(
        "Мінімальний кут трикутників, °", 10.0, 33.0,
        d.get("min_angle", 28.0), 0.5, key=f"ang{label_suffix}",
        help="Контроль якості сітки (алгоритм Рупперта). Надійна верхня межа ~33-34°.",
    )
    area_guess = d.get("max_area", default_area)
    p["max_area"] = st.number_input(
        "Максимальна площа трикутника",
        min_value=1e-5, max_value=10.0, value=area_guess,
        step=0.001, format="%.5f", key=f"area{label_suffix}",
        help="Менше значення -> дрібніша (густіша) сітка.",
    )

    p["use_refine_zone"] = False
    if allow_refine_zone:
        st.markdown(f"##### Локальне згущення {label_suffix} (опційно)")
        p["use_refine_zone"] = st.checkbox(
            "Додати зону локального згущення",
            key=f"urz{label_suffix}", value=d.get("use_refine_zone", False),
        )
        if p["use_refine_zone"]:
            outer = np.asarray(outer_polygon_points(p["kind"], p), dtype=float)
            centroid = outer.mean(axis=0)
            span = outer.max(axis=0) - outer.min(axis=0)
            def_cx, def_cy, def_r = float(centroid[0]), float(centroid[1]), float(min(span)) * 0.14
            if p["kind"] == "Прямокутник з отвором":
                def_cx, def_cy, def_r = p["w"] * 0.2, p["h"] * 0.8, min(p["w"], p["h"]) * 0.1

            p["refine_shape"] = st.radio(
                "Форма зони", ["коло", "прямокутник"], horizontal=True, key=f"rzshape{label_suffix}"
            )
            if p["refine_shape"] == "коло":
                c1, c2, c3 = st.columns(3)
                p["rz_cx"] = c1.number_input("Xц", value=d.get("rz_cx", def_cx), key=f"rzcx{label_suffix}")
                p["rz_cy"] = c2.number_input("Yц", value=d.get("rz_cy", def_cy), key=f"rzcy{label_suffix}")
                p["rz_r"] = c3.number_input("Радіус", 0.001, 1000.0, d.get("rz_r", def_r), key=f"rzr{label_suffix}")
            else:
                c1, c2, c3, c4 = st.columns(4)
                p["rz_x0"] = c1.number_input("X0", value=d.get("rz_x0", def_cx - def_r), key=f"rzx0{label_suffix}")
                p["rz_y0"] = c2.number_input("Y0", value=d.get("rz_y0", def_cy - def_r), key=f"rzy0{label_suffix}")
                p["rz_x1"] = c3.number_input("X1", value=d.get("rz_x1", def_cx + def_r), key=f"rzx1{label_suffix}")
                p["rz_y1"] = c4.number_input("Y1", value=d.get("rz_y1", def_cy + def_r), key=f"rzy1{label_suffix}")
            p["rz_area"] = st.number_input(
                "Макс. площа в зоні", 1e-6, 1.0,
                d.get("rz_area", 0.002), step=0.0005, format="%.5f", key=f"rzarea{label_suffix}",
            )
    return p


def run_mesh_pipeline(params: dict) -> dict:
    dom = build_domain_from_params(params)
    mesh = DelaunayMesher(min_angle_deg=params["min_angle"], max_area=params["max_area"]).triangulate(dom)
    delaunay_ok, delaunay_violations = verify_delaunay(mesh) if mesh.n_nodes <= 2500 else (None, None)
    conn = build_connectivity(mesh)
    bw_before = compute_bandwidth(conn.adjacency)
    new_mesh, _, bw_after = renumber_with_rcm(mesh)
    return dict(
        mesh=mesh, new_mesh=new_mesh, conn=conn,
        bw_before=bw_before, bw_after=bw_after,
        delaunay_ok=delaunay_ok, delaunay_violations=delaunay_violations,
        min_angle_achieved=float(mesh.triangle_min_angles_deg().min()),
        max_area_achieved=float(mesh.triangle_areas().max()),
    )


def render_mesh_result(res: dict, label: str):
    mesh, new_mesh = res["mesh"], res["new_mesh"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Вузлів", mesh.n_nodes)
    c2.metric("Трикутників", mesh.n_triangles)
    c3.metric("Мін. кут, °", f"{res['min_angle_achieved']:.1f}")
    c4.metric("Ширина стрічки до RCM", res["bw_before"])
    c5.metric(
        "Ширина стрічки після RCM", res["bw_after"],
        delta=f"-{100 * (1 - res['bw_after'] / max(res['bw_before'], 1)):.0f}%",
        delta_color="inverse",
    )

    if res["delaunay_ok"] is not None:
        if res["delaunay_ok"]:
            st.success("✅ Умова Делоне виконується для всіх трикутників.")
        else:
            st.warning(f"⚠️ Знайдено {res['delaunay_violations']} порушень умови Делоне.")

    tab1, tab2, tab3 = st.tabs(["Сітка", "Граничні умови", "Нумерація вузлів (RCM)"])
    with tab1:
        show_ids = mesh.n_nodes <= 150
        show_ids_ui = st.checkbox("Показати номери вузлів", value=False, key=f"showid_{label}") if show_ids else False
        fig, ax = plt.subplots(figsize=(7, 5.5))
        plot_mesh(
            mesh, ax=ax, show_nodes=True, show_node_ids=show_ids_ui,
            color_by_attribute=mesh.triangle_attributes is not None,
            title=f"Сітка ({label}): {mesh.n_nodes} вузлів, {mesh.n_triangles} трикутників",
        )
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        plot_boundary_markers(mesh, ax=ax, title=f"Граничні умови ({label})")
        st.pyplot(fig)
        plt.close(fig)
        markers = sorted(set(int(m) for m in mesh.node_markers if m != 0))
        st.caption(f"Виявлені маркери граничних умов: {markers}.")

    with tab3:
        conn = res["conn"]
        new_conn = build_connectivity(new_mesh)
        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(5, 5))
            plot_sparsity(conn.adjacency, ax=ax, title=f"До RCM (bw={res['bw_before']})")
            st.pyplot(fig)
            plt.close(fig)
        with col_b:
            fig, ax = plt.subplots(figsize=(5, 5))
            plot_sparsity(new_conn.adjacency, ax=ax, title=f"Після RCM (bw={res['bw_after']})")
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("Фрагмент масиву зв'язності (перші 10 трикутників)"):
            st.dataframe({
                "triangle_id": list(range(min(10, mesh.n_triangles))),
                "nodes": [list(t) for t in mesh.triangles[:10]],
            })

    csv_lines = ["# nodes: id,x,y,boundary_marker"]
    for i, (xy, m) in enumerate(zip(new_mesh.nodes, new_mesh.node_markers)):
        csv_lines.append(f"{i},{xy[0]:.6f},{xy[1]:.6f},{int(m)}")
    csv_lines.append("# triangles: id,n0,n1,n2")
    for i, t in enumerate(new_mesh.triangles):
        csv_lines.append(f"{i},{t[0]},{t[1]},{t[2]}")
    st.download_button(
        f"⬇️ Завантажити сітку ({label}) як .txt",
        data="\n".join(csv_lines), file_name=f"mesh_{label}.txt",
        mime="text/plain", key=f"dl_{label}",
    )


def _solve_fem_pipeline(min_angle: float, max_area: float, use_rcm: bool) -> dict:
    prob = variant1_problem()
    mesh = DelaunayMesher(min_angle_deg=min_angle, max_area=max_area).triangulate(variant1_domain())
    bw_before = compute_bandwidth(build_connectivity(mesh).adjacency)
    if use_rcm:
        mesh, bw_before, bw_after = renumber_with_rcm(mesh)
    else:
        bw_after = bw_before

    sol = solve_problem(mesh, prob)
    report = verify_solution(mesh, prob, sol.q)
    ex_nodes = exact_variant1(mesh.nodes[:, 0], mesh.nodes[:, 1])
    errors = compute_errors(mesh, sol.q, exact_variant1)
    conv = run_convergence_study(min_angle=min_angle, use_rcm=use_rcm)

    return dict(
        mesh=mesh,
        bw_before=bw_before,
        bw_after=bw_after,
        use_rcm=use_rcm,
        sol=sol,
        report=report,
        ex_nodes=ex_nodes,
        errors=errors,
        conv=conv,
    )


def _fmt_num(v, fmt=".2e"):
    return "—" if v is None else format(v, fmt)


def render_fem_results(state: dict):
    mesh = state["mesh"]
    sol = state["sol"]
    sr = sol.solver_result
    rep = state["report"]
    errs = state["errors"]
    ex_nodes = state["ex_nodes"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Вузлів", mesh.n_nodes)
    c2.metric("Трикутників", mesh.n_triangles)
    c3.metric("max u_h (МСЕ)", f"{rep.u_max:.5f}")
    c4.metric("max u (точне)", f"{float(np.max(ex_nodes)):.5f}")

    tab1, tab2, tab3 = st.tabs([
        "1. Розв'язок 2D / 3D",
        "2. СЛАР і граничні умови",
        "3. Аналітичне порівняння і збіжність",
    ])

    with tab1:
        show_mesh_overlay = st.checkbox("Накласти трикутну сітку поверх ізоліній", value=False)
        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = plt.subplots(figsize=(6.8, 5.4))
            plot_solution_2d(
                mesh, sol.q, ax=ax, show_mesh=show_mesh_overlay,
                title=f"Розв'язок МСЕ u_h ({mesh.n_triangles} трик.)",
            )
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            fig = plt.figure(figsize=(6.8, 5.4))
            ax3d = fig.add_subplot(111, projection="3d")
            plot_solution_3d(mesh, sol.q, ax=ax3d, title="3D-поверхня z = u_h(x₁, x₂)")
            st.pyplot(fig)
            plt.close(fig)

        v1, v2, v3, v4 = st.columns(4)
        v1.metric("min u_h", f"{rep.u_min:.5f}")
        v2.metric("max u_h", f"{rep.u_max:.5f}")
        v3.metric("Похибка Діріхле (катети)", _fmt_num(rep.dirichlet_max_err))
        v4.metric("Нев'язка Неймана (гіпотенуза)", _fmt_num(rep.neumann_l2_err))
        st.caption(
            f"Мінімум у точці ({rep.u_min_point[0]:.3f}, {rep.u_min_point[1]:.3f}) на катеті, "
            f"максимум у точці ({rep.u_max_point[0]:.3f}, {rep.u_max_point[1]:.3f}) поблизу центру ізольованої гіпотенузи."
        )

    with tab2:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Розмір СЛАР", f"{sr.n_dof} × {sr.n_dof}")
        s2.metric("Ширина стрічки", sr.bandwidth)
        s3.metric("Нев'язка ||Aq - F||₂", f"{sr.residual_l2:.2e}")
        s4.metric("Час СЛАР, мс", f"{sr.solve_time_ms:.2f}")

        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            plot_boundary_markers(mesh, ax=ax, title="Маркування граничних умов (1: Діріхле, 2: Нейман)")
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            fig, ax = plt.subplots(figsize=(5.4, 5.2))
            conn = build_connectivity(mesh)
            rcm_title = f"Портрет матриці після RCM (bw={state['bw_after']})" if state["use_rcm"] else f"Портрет матриці (bw={state['bw_after']})"
            plot_sparsity(conn.adjacency, ax=ax, title=rcm_title)
            st.pyplot(fig)
            plt.close(fig)
        if state["use_rcm"]:
            st.caption(f"RCM-перенумерація зменшила ширину стрічки матриці з {state['bw_before']} до {state['bw_after']}.")

    with tab3:
        e1, e2, e3 = st.columns(3)
        e1.metric("Крок сітки h", f"{errs.h_max:.4f}")
        e2.metric("Макс. похибка L_∞", f"{errs.err_linf:.3e}")
        e3.metric("Похибка L₂", f"{errs.err_l2:.3e}", delta=f"{errs.err_l2_rel * 100:.2f}% відн.")

        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = plt.subplots(figsize=(6.6, 5.0))
            plot_error_2d(mesh, np.abs(sol.q - ex_nodes), ax=ax, title="|u_h - u_точне| у вузлах")
            st.pyplot(fig)
            plt.close(fig)
        with col_r:
            fig, ax = plt.subplots(figsize=(6.6, 5.0))
            plot_convergence(state["conv"], ax=ax, title="Збіжність похибки (log-log)")
            st.pyplot(fig)
            plt.close(fig)

        conv_rows = []
        for r in state["conv"]:
            conv_rows.append({
                "max_area": f"{r['max_area']:.5f}",
                "Вузлів": r["n_nodes"],
                "Трикутників": r["n_triangles"],
                "h": f"{r['h']:.4f}",
                "L_∞": f"{r['err_linf']:.2e}",
                "L₂": f"{r['err_l2']:.2e}",
                "EOC(L₂)": _fmt_num(r["eoc_l2"], ".2f"),
            })
        st.table(conv_rows)


with st.sidebar:
    st.header("⚙️ Режим роботи")
    app_mode = st.radio(
        "Розділ проєкту",
        ["МСЕ-розв'язок і СЛАР (Завдання №3–4)", "Тріангуляція та RCM (Завдання №1)"],
        index=0,
    )
    st.divider()

    if app_mode == "МСЕ-розв'язок і СЛАР (Завдання №3–4)":
        st.markdown("##### Варіант №1")
        st.caption("-Δu = 2 у трикутнику (0,0)–(1,0)–(0,1); катети: u = 0 (Діріхле), гіпотенуза: ∂u/∂ν = 0 (Нейман).")
        fem_min_angle = st.slider("Мінімальний кут, °", 10.0, 33.0, 30.0, 0.5, key="fem_ang")
        fem_max_area = st.number_input(
            "Макс. площа трикутника", 1e-5, 1.0, 0.002, step=0.0005, format="%.5f", key="fem_area"
        )
        fem_use_rcm = st.checkbox("Оптимізувати нумерацію (RCM)", value=True, key="fem_rcm")
        go_fem = st.button("🚀 Розв'язати задачу МСЕ", type="primary", use_container_width=True)

    else:
        compare_mode = st.checkbox("Режим порівняння двох варіантів", value=False)
        st.divider()
        st.subheader("Варіант А" if compare_mode else "Параметри")
        params_a = sidebar_geometry_inputs(" (А)" if compare_mode else "")
        params_b = None
        if compare_mode:
            st.divider()
            st.subheader("Варіант Б")
            params_b = sidebar_geometry_inputs(" (Б)", defaults=params_a)
        st.divider()
        go_mesh = st.button("🚀 Побудувати сітку", type="primary", use_container_width=True)


if app_mode == "МСЕ-розв'язок і СЛАР (Завдання №3–4)":
    if go_fem:
        with st.spinner("Тріангуляція, збірка МСЕ та розв'язання СЛАР..."):
            try:
                st.session_state["fem_state"] = _solve_fem_pipeline(
                    fem_min_angle, fem_max_area, fem_use_rcm
                )
                st.session_state["fem_error"] = None
            except Exception as exc:
                st.session_state["fem_error"] = str(exc)

    if st.session_state.get("fem_error"):
        st.error(f"Помилка розв'язання МСЕ: {st.session_state['fem_error']}")

    if "fem_state" not in st.session_state:
        st.info("⬅️ Налаштуйте параметри сітки для Варіанта №1 і натисніть **«Розв'язати задачу МСЕ»**.")
        st.stop()

    render_fem_results(st.session_state["fem_state"])

else:
    if go_mesh:
        with st.spinner("Тріангуляція..."):
            try:
                st.session_state["result_a"] = run_mesh_pipeline(params_a)
                st.session_state["mesh_error"] = None
            except Exception as exc:
                st.session_state["mesh_error"] = str(exc)
            if compare_mode and st.session_state.get("mesh_error") is None:
                try:
                    st.session_state["result_b"] = run_mesh_pipeline(params_b)
                except Exception as exc:
                    st.session_state["mesh_error"] = str(exc)

    if st.session_state.get("mesh_error"):
        st.error(f"Помилка побудови сітки: {st.session_state['mesh_error']}")

    if "result_a" not in st.session_state:
        st.info("⬅️ Налаштуйте параметри області на бічній панелі й натисніть **«Побудувати сітку»**.")
        st.stop()

    if compare_mode and "result_b" in st.session_state:
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("### Варіант А")
            render_mesh_result(st.session_state["result_a"], "А")
        with col_r:
            st.markdown("### Варіант Б")
            render_mesh_result(st.session_state["result_b"], "Б")

        st.divider()
        st.markdown("### 📊 Пряме порівняння")
        ra, rb = st.session_state["result_a"], st.session_state["result_b"]
        st.table({
            "Показник": [
                "Кількість вузлів", "Кількість трикутників", "Мінімальний кут, °",
                "Ширина стрічки (до RCM)", "Ширина стрічки (після RCM)",
                "Коефіцієнт зменшення стрічки",
            ],
            "Варіант А": [
                str(ra["mesh"].n_nodes), str(ra["mesh"].n_triangles),
                f"{ra['min_angle_achieved']:.2f}", str(ra["bw_before"]), str(ra["bw_after"]),
                f"{ra['bw_before'] / max(ra['bw_after'], 1):.2f}x",
            ],
            "Варіант Б": [
                str(rb["mesh"].n_nodes), str(rb["mesh"].n_triangles),
                f"{rb['min_angle_achieved']:.2f}", str(rb["bw_before"]), str(rb["bw_after"]),
                f"{rb['bw_before'] / max(rb['bw_after'], 1):.2f}x",
            ],
        })
    else:
        render_mesh_result(st.session_state["result_a"], "A")
