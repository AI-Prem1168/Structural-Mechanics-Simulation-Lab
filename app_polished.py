import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="BeamLab | Structural Mechanics Studio",
    page_icon="🏗️",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:1500px;}
div[data-testid="stMetric"] {
    background:rgba(120,120,120,.08); padding:12px;
    border-radius:12px; border:1px solid rgba(100,120,140,.18);
}
.stPlotlyChart {border-radius:12px; overflow:hidden;}
.stApp {background:linear-gradient(180deg, rgba(30,90,130,.035), transparent 22rem);}
h1,h2,h3 {letter-spacing:-.025em;}
div[data-testid="stTabs"] button {border-radius:10px 10px 0 0; font-weight:600;}
div[data-testid="stButton"] button,
div[data-testid="stDownloadButton"] button {
    border-radius:10px; min-height:2.7rem; font-weight:600;
}
div[data-testid="stExpander"] {border:1px solid rgba(100,120,140,.2); border-radius:12px;}
@media (max-width:700px) {
  .block-container {padding-left:.65rem; padding-right:.65rem; padding-top:.65rem;}
  h1 {font-size:1.55rem !important; line-height:1.2 !important;}
  h2 {font-size:1.25rem !important;}
  [data-testid="stSlider"] {padding-top:.35rem; padding-bottom:.55rem;}
  [data-testid="stNumberInput"] button {min-width:2.25rem; min-height:2.25rem;}
  [data-testid="stCheckbox"] label,[data-testid="stRadio"] label {font-size:1rem;}
  [data-testid="stExpander"] summary {font-size:1.05rem; min-height:3rem;}
  .stPlotlyChart {width:100% !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("🏗️ BeamLab — Structural Mechanics Studio")
st.caption("Interactive beam laboratory • 3D response • Loads • SFD • BMD • Deflection • Real-world applications")
st.info(
    "Educational sign convention: downward loads are entered as positive; "
    "counterclockwise applied couples are positive; sagging bending moment is positive."
)


def cumulative_trapezoid(y, x):
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum((y[:-1] + y[1:]) * 0.5 * np.diff(x))
    return out


def solve_beam(L, n, point_on, P, aP, udl_on, w, ua, ub,
               uvl_on, q0, q1, va, vb, moment_on, C, aC, direction):
    x = np.linspace(0, L, n)
    q_udl = np.zeros(n)
    q_uvl = np.zeros(n)

    if udl_on and ub > ua:
        q_udl[(x >= ua) & (x <= ub)] = w

    if uvl_on and vb > va:
        mask = (x >= va) & (x <= vb)
        q_uvl[mask] = q0 + (q1-q0)*(x[mask]-va)/(vb-va)

    q = q_udl + q_uvl
    Q = cumulative_trapezoid(q, x)
    S = cumulative_trapezoid(q*x, x)
    total_dist, moment_dist = Q[-1], S[-1]
    point_force = P if point_on else 0.0
    point_moment = P*aP if point_on else 0.0
    couple = (C if direction == "Counterclockwise" else -C) if moment_on else 0.0

    RB = (moment_dist + point_moment - couple)/L
    RA = total_dist + point_force - RB
    V = RA - Q
    M = RA*x - (x*Q-S)

    if point_on:
        V -= P*(x >= aP)
        M -= P*np.maximum(x-aP, 0)
    if moment_on:
        M -= couple*(x >= aC)

    return x, q, q_udl, q_uvl, V, M, RA, RB, total_dist+point_force, couple


def integrate_deflection(x, M, EI):
    curvature = M/EI
    slope = cumulative_trapezoid(curvature, x)
    y0 = cumulative_trapezoid(slope, x)
    return y0 - (x/x[-1])*y0[-1]


def arrow3d(fig, x0, z0, length, color="#d62728", y0=0):
    fig.add_trace(go.Cone(
        x=[x0], y=[y0], z=[z0], u=[0], v=[0], w=[-length],
        anchor="tail", sizemode="absolute", sizeref=0.16,
        colorscale=[[0, color], [1, color]], showscale=False,
        hoverinfo="skip", name="Load arrow"
    ))


def add_support_3d(fig, x0, kind, beam_width):
    half_y = max(beam_width * 0.62, 0.16)

    def triangular_prism(z_top, z_base, half_x, color, name):
        xs = [x0, x0-half_x, x0+half_x, x0, x0-half_x, x0+half_x]
        ys = [-half_y, -half_y, -half_y, half_y, half_y, half_y]
        zs = [z_top, z_base, z_base, z_top, z_base, z_base]
        faces = (
            [0,0,0,3,3,3,0,0,1,1,2,2],
            [1,2,1,4,5,4,3,4,4,5,5,3],
            [2,1,4,5,4,5,4,1,5,2,3,0]
        )
        fig.add_trace(go.Mesh3d(
            x=xs, y=ys, z=zs, i=faces[0], j=faces[1], k=faces[2],
            color=color, opacity=1, flatshading=True, showscale=False,
            name=name, showlegend=False, hoverinfo="skip"
        ))

    def base_plate(zc, half_x):
        hx, hy, hz = half_x, half_y*1.12, 0.045
        vx = [x0-hx,x0+hx,x0+hx,x0-hx,x0-hx,x0+hx,x0+hx,x0-hx]
        vy = [-hy,-hy,hy,hy,-hy,-hy,hy,hy]
        vz = [zc-hz]*4 + [zc+hz]*4
        ii = [0,0,4,4,0,0,1,1,2,2,3,3]
        jj = [1,2,5,6,1,5,2,6,3,7,0,4]
        kk = [2,3,6,7,5,4,6,5,7,6,4,7]
        fig.add_trace(go.Mesh3d(
            x=vx, y=vy, z=vz, i=ii, j=jj, k=kk,
            color="#455A64", opacity=1, flatshading=True,
            showscale=False, showlegend=False, hoverinfo="skip"
        ))

    if kind == "PIN":
        top, base, half_x = -0.025, -0.57, 0.34
        triangular_prism(top, base, half_x, "#78909C", "Solid pin support")
        base_plate(base-0.06, half_x+0.12)
    else:
        top, base, half_x = -0.025, -0.43, 0.34
        triangular_prism(top, base, half_x, "#90A4AE", "Solid roller rocker")
        for dx in (-0.14, 0.14):
            cx, cz, radius = x0+dx, base-0.105, 0.085
            theta = np.linspace(0, 2*np.pi, 32)
            yy = np.array([-half_y*0.78, half_y*0.78])
            Xc = np.array([[cx+radius*np.cos(t) for t in theta] for _ in yy])
            Zc = np.array([[cz+radius*np.sin(t) for t in theta] for _ in yy])
            Yc = np.array([[yyi]*len(theta) for yyi in yy])
            xx, yv, zv = Xc.ravel().tolist(), Yc.ravel().tolist(), Zc.ravel().tolist()
            ii, jj, kk = [], [], []
            for k0 in range(len(theta)):
                k1 = (k0+1) % len(theta)
                ii.extend([k0, k0+len(theta), k0])
                jj.extend([k1, k1+len(theta), k1+len(theta)])
                kk.extend([k1+len(theta), k1, k0+len(theta)])
            fig.add_trace(go.Mesh3d(
                x=xx, y=yv, z=zv, i=ii, j=jj, k=kk,
                color="#37474F", opacity=1, flatshading=True,
                showscale=False, showlegend=False, hoverinfo="skip"
            ))
        base_plate(base-0.245, half_x+0.12)


# ---------------------------------------------------------------------
# EXISTING BEAM SIMULATOR CONTROLS
# ---------------------------------------------------------------------
with st.expander("⚙️ Simulation controls — adjust beam, loads and material", expanded=True):
    st.caption("Touch-friendly controls: change any value or drag a slider; calculations and diagrams update automatically.")
    st.header("Beam & material")
    L = st.slider("Beam span L (m)", 2.0, 20.0, 8.0, 0.5)
    EI = st.number_input("Flexural rigidity EI (kN·m²)", min_value=1.0, value=20000.0, step=1000.0)
    n = st.select_slider("Calculation resolution", options=[201, 401, 801, 1201], value=801)

    st.divider()
    st.subheader("1 • Point load")
    point_on = st.checkbox("Enable point load", True)
    P = st.number_input("P (kN)", min_value=0.0, value=20.0, step=1.0, disabled=not point_on)
    aP = st.slider("Point load position (m)", 0.0, float(L), float(L/2), 0.1, disabled=not point_on)

    st.divider()
    st.subheader("2 • Uniformly distributed load")
    udl_on = st.checkbox("Enable UDL", False)
    w = st.number_input("UDL intensity (kN/m)", min_value=0.0, value=5.0, step=0.5, disabled=not udl_on)
    ua = st.slider("UDL start (m)", 0.0, float(L), 0.0, 0.1, disabled=not udl_on)
    ub = st.slider("UDL end (m)", 0.0, float(L), float(L), 0.1, disabled=not udl_on)

    st.divider()
    st.subheader("3 • Uniformly varying load")
    uvl_on = st.checkbox("Enable UVL", False)
    q0 = st.number_input("UVL start intensity (kN/m)", min_value=0.0, value=0.0, step=0.5, disabled=not uvl_on)
    q1 = st.number_input("UVL end intensity (kN/m)", min_value=0.0, value=8.0, step=0.5, disabled=not uvl_on)
    va = st.slider("UVL start (m)", 0.0, float(L), 0.0, 0.1, disabled=not uvl_on)
    vb = st.slider("UVL end (m)", 0.0, float(L), float(L), 0.1, disabled=not uvl_on)

    st.divider()
    st.subheader("4 • Applied couple")
    moment_on = st.checkbox("Enable applied moment", False)
    C = st.number_input("Moment magnitude (kN·m)", min_value=0.0, value=15.0, step=1.0, disabled=not moment_on)
    aC = st.slider("Moment position (m)", 0.0, float(L), float(L/2), 0.1, disabled=not moment_on)
    direction = st.radio("Moment direction", ["Clockwise", "Counterclockwise"], horizontal=True, disabled=not moment_on)

    st.divider()
    st.subheader("3D display")
    exaggeration = st.slider("Deflection visual exaggeration", 1, 100, 25)
    beam_width = st.slider("Beam width (visual units)", 0.12, 0.60, 0.28, 0.02)
    st.caption("The 3D shape is exaggerated for visibility. Calculated deflection remains based on EI.")


x, q, q_udl, q_uvl, V, M, RA, RB, total, couple = solve_beam(
    L, n, point_on, P, aP, udl_on, w, ua, ub,
    uvl_on, q0, q1, va, vb, moment_on, C, aC, direction
)
d = integrate_deflection(x, M, EI)
eq_error = RA + RB - total
iV = int(np.argmax(np.abs(V)))
iM = int(np.argmax(np.abs(M)))
id_ = int(np.argmax(np.abs(d)))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Left reaction Rₐ", f"{RA:.3f} kN")
c2.metric("Right reaction Rᵦ", f"{RB:.3f} kN")
c3.metric("Maximum |V|", f"{abs(V[iV]):.3f} kN", f"x = {x[iV]:.2f} m")
c4.metric("Maximum |M|", f"{abs(M[iM]):.3f} kN·m", f"x = {x[iM]:.2f} m")

tabs = st.tabs([
    "🌐 3D beam model",
    "📈 2D engineering diagrams",
    "🧮 Calculations",
    "📘 Theory & assumptions",
    "🚆 Real-World Applications"
])


# ---------------------------------------------------------------------
# TAB 1 — EXISTING 3D BEAM MODEL
# ---------------------------------------------------------------------
with tabs[0]:
    st.subheader("Interactive 3D beam response")
    st.caption("Phone: drag with one finger to rotate, pinch with two fingers to zoom. Desktop: drag to rotate and scroll to zoom.")
    dmax = max(float(np.max(np.abs(d))), 1e-12)
    zdef = -d/dmax * (0.42*exaggeration/25)
    yy = np.linspace(-beam_width/2, beam_width/2, 9)
    Xg, Yg = np.meshgrid(x, yy)
    Zg = np.tile(zdef, (len(yy), 1))
    Cg = np.tile(M, (len(yy), 1))

    fig3 = go.Figure()
    fig3.add_trace(go.Surface(
        x=Xg, y=Yg, z=Zg, surfacecolor=Cg,
        colorscale="RdYlBu_r",
        colorbar=dict(title="Bending<br>moment<br>(kN·m)", len=0.65),
        opacity=0.96, showscale=True, name="Beam surface",
        hovertemplate="x=%{x:.2f} m<br>y=%{y:.2f}<br>z=%{z:.4f} (scaled)<br>M=%{surfacecolor:.3f} kN·m<extra></extra>"
    ))
    fig3.add_trace(go.Scatter3d(
        x=x, y=np.zeros_like(x), z=np.zeros_like(x),
        mode="lines", line=dict(color="gray", width=3, dash="dash"),
        name="Undeformed axis"
    ))
    add_support_3d(fig3, 0.0, "PIN", beam_width)
    add_support_3d(fig3, float(L), "ROLLER", beam_width)
    fig3.add_trace(go.Scatter3d(
        x=[0, L], y=[0, 0], z=[-0.83, -0.83],
        mode="text", text=["PIN", "ROLLER"], textposition="bottom center",
        textfont=dict(size=11, color="#263238"), showlegend=False
    ))

    if point_on and P > 0:
        point_tip = float(np.interp(aP, x, zdef)) + 0.018
        point_arrow_len = 0.58
        arrow3d(fig3, float(aP), point_tip+point_arrow_len, point_arrow_len)
        fig3.add_trace(go.Scatter3d(
            x=[aP], y=[0], z=[point_tip+point_arrow_len+0.08],
            mode="text", text=[f"P = {P:g} kN"],
            textfont=dict(color="#ff6b6b", size=12),
            showlegend=False, hoverinfo="skip"
        ))

    if udl_on and w > 0 and ub > ua:
        udl_indices = np.where((x >= ua) & (x <= ub))[0]
        if len(udl_indices) > 25:
            udl_indices = udl_indices[np.linspace(0, len(udl_indices)-1, 25, dtype=int)]
        for j in udl_indices:
            tip = float(zdef[j]) + 0.018
            arrow3d(fig3, float(x[j]), tip+0.42, 0.42, "#1976D2", -beam_width*0.32)

    if uvl_on and max(q0, q1) > 0 and vb > va:
        uvl_indices = np.where((x >= va) & (x <= vb) & (q_uvl > 0))[0]
        if len(uvl_indices) > 25:
            uvl_indices = uvl_indices[np.linspace(0, len(uvl_indices)-1, 25, dtype=int)]
        for j in uvl_indices:
            tip = float(zdef[j]) + 0.018
            arrow_len = 0.12 + 0.48*float(q_uvl[j])/max(q0, q1)
            arrow3d(fig3, float(x[j]), tip+arrow_len, arrow_len, "#E65100", beam_width*0.32)

    if udl_on and w > 0 and ub > ua:
        fig3.add_trace(go.Scatter3d(
            x=[(ua+ub)/2], y=[-beam_width*0.32], z=[0.78],
            mode="text", text=["UDL"], textfont=dict(size=11, color="#1976D2"),
            showlegend=False, hoverinfo="skip"
        ))
    if uvl_on and max(q0, q1) > 0 and vb > va:
        fig3.add_trace(go.Scatter3d(
            x=[(va+vb)/2], y=[beam_width*0.32], z=[0.92],
            mode="text", text=["UVL"], textfont=dict(size=11, color="#E65100"),
            showlegend=False, hoverinfo="skip"
        ))

    if moment_on and C > 0:
        theta = np.linspace(0, 1.65*np.pi, 60)
        radius = 0.24
        fig3.add_trace(go.Scatter3d(
            x=aC+radius*np.cos(theta), y=np.zeros_like(theta),
            z=0.22+radius*np.sin(theta), mode="lines",
            line=dict(color="#a855f7", width=7),
            name=f"Applied couple ({direction.lower()})"
        ))
        fig3.add_trace(go.Scatter3d(
            x=[aC+radius*np.cos(theta[-1])], y=[0],
            z=[0.22+radius*np.sin(theta[-1])],
            mode="markers", marker=dict(size=5, color="#a855f7"),
            showlegend=False
        ))

    fig3.update_layout(
        height=440, margin=dict(l=0, r=0, t=8, b=4),
        scene=dict(
            xaxis_title="Beam span x (m)", yaxis_title="Beam width y",
            zaxis_title="Vertical response (scaled)",
            aspectmode="manual", aspectratio=dict(x=1.75, y=0.82, z=0.78),
            camera=dict(eye=dict(x=1.55, y=1.65, z=1.0)),
            zaxis=dict(range=[-1.0, 1.15]), bgcolor="rgba(0,0,0,0)"
        ),
        legend=dict(orientation="h", y=1.02, x=0, font=dict(size=10)),
        template="plotly_white", hovermode="closest"
    )
    st.plotly_chart(fig3, use_container_width=True, config={
        "responsive": True, "displaylogo": False,
        "scrollZoom": True, "doubleClick": "reset", "displayModeBar": True
    })
    st.caption("Color represents calculated bending moment. Vertical displacement is exaggerated for visibility.")
    a, b, c = st.columns(3)
    a.metric("Maximum downward deflection", f"{d[id_]:.6f} m", f"x = {x[id_]:.2f} m")
    b.metric("Maximum absolute moment", f"{abs(M[iM]):.3f} kN·m")
    c.metric("Maximum absolute shear", f"{abs(V[iV]):.3f} kN")


# ---------------------------------------------------------------------
# TAB 2 — EXISTING 2D ENGINEERING DIAGRAMS
# ---------------------------------------------------------------------
with tabs[1]:
    st.subheader("Conventional 2D analysis diagrams")
    st.caption("Separate diagrams keep axes, labels and curves readable on phones and laptops.")

    figload = go.Figure()
    figload.add_trace(go.Scatter(
        x=[0, L], y=[0, 0], mode="lines",
        line=dict(color="#263238", width=9), name="Beam"
    ))
    if udl_on and w > 0 and ub > ua:
        figload.add_trace(go.Scatter(
            x=x, y=q_udl, mode="lines", fill="tozeroy",
            fillcolor="rgba(25,118,210,0.16)",
            line=dict(color="#1976D2", width=3), name="UDL - Constant load"
        ))
    if uvl_on and max(q0, q1) > 0 and vb > va:
        figload.add_trace(go.Scatter(
            x=x, y=q_uvl, mode="lines", fill="tozeroy",
            fillcolor="rgba(230,81,0,0.16)",
            line=dict(color="#E65100", width=3, dash="dash"),
            name="UVL - Varying load"
        ))
    if point_on and P > 0:
        figload.add_annotation(
            x=aP, y=0, ax=aP, ay=max(1, P*0.045),
            text=f"P = {P:g} kN", showarrow=True,
            arrowhead=2, arrowcolor="#C62828"
        )
    if moment_on:
        figload.add_annotation(
            x=aC, y=0.1,
            text=("↺ " if direction == "Counterclockwise" else "↻ ")+f"{C:g} kN·m",
            showarrow=False
        )

    figload.add_trace(go.Scatter(
        x=[0, -0.28, 0.28, 0], y=[0, -0.48, -0.48, 0],
        mode="lines", fill="toself", fillcolor="#90A4AE",
        line=dict(color="#455A64", width=1.5), name="Pin support",
        hoverinfo="skip"
    ))
    figload.add_trace(go.Scatter(
        x=[L, L-0.28, L+0.28, L], y=[0, -0.38, -0.38, 0],
        mode="lines", fill="toself", fillcolor="#90A4AE",
        line=dict(color="#455A64", width=1.5), name="Roller support",
        hoverinfo="skip"
    ))
    figload.add_trace(go.Scatter(
        x=[L-0.13, L+0.13], y=[-0.46, -0.46],
        mode="markers", marker=dict(size=9, color="#37474F", symbol="circle"),
        showlegend=False, hoverinfo="skip"
    ))
    figload.add_trace(go.Scatter(
        x=[-0.42, 0.42], y=[-0.52, -0.52],
        mode="lines", line=dict(color="#455A64", width=3),
        showlegend=False, hoverinfo="skip"
    ))
    figload.add_trace(go.Scatter(
        x=[L-0.42, L+0.42], y=[-0.58, -0.58],
        mode="lines", line=dict(color="#455A64", width=3),
        showlegend=False, hoverinfo="skip"
    ))
    figload.add_annotation(x=0, y=-0.62, text=f"PIN · Rₐ {RA:.2f} kN", showarrow=False, yanchor="top")
    figload.add_annotation(x=L, y=-0.68, text=f"ROLLER · Rᵦ {RB:.2f} kN", showarrow=False, yanchor="top")
    figload.update_yaxes(range=[-0.9, max(1.5, float(np.max(q))*1.25 if np.max(q) > 0 else 1.5)])
    figload.update_layout(
        title="Applied loading and supports", height=330, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", y=-0.25, x=0, font=dict(size=10)),
        xaxis_title="Position x (m)", yaxis_title="Load intensity / schematic"
    )
    st.plotly_chart(figload, use_container_width=True, config={"responsive": True, "displaylogo": False})

    fV = go.Figure()
    fV.add_trace(go.Scatter(
        x=x, y=V, mode="lines", fill="tozeroy",
        line=dict(color="#1565C0", width=2.5), name="Shear V(x)"
    ))
    fV.add_hline(y=0, line_dash="dash", line_color="gray")
    fV.update_layout(
        title="Shear Force Diagram (SFD)", height=360, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=25), showlegend=False,
        xaxis_title="Position x (m)", yaxis_title="Shear force V (kN)"
    )
    st.plotly_chart(fV, use_container_width=True, config={"responsive": True, "displaylogo": False})

    fM = go.Figure()
    fM.add_trace(go.Scatter(
        x=x, y=M, mode="lines", fill="tozeroy",
        line=dict(color="#EF6C00", width=2.5), name="Moment M(x)"
    ))
    fM.add_hline(y=0, line_dash="dash", line_color="gray")
    fM.update_layout(
        title="Bending Moment Diagram (BMD)", height=360, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=25), showlegend=False,
        xaxis_title="Position x (m)", yaxis_title="Bending moment M (kN·m)"
    )
    st.plotly_chart(fM, use_container_width=True, config={"responsive": True, "displaylogo": False})

    fd = go.Figure()
    fd.add_trace(go.Scatter(
        x=x, y=-d, mode="lines",
        line=dict(color="#8E24AA", width=3), name="Deflected shape"
    ))
    fd.add_trace(go.Scatter(
        x=[0, L], y=[0, 0], mode="lines",
        line=dict(color="gray", dash="dash"), name="Original axis"
    ))
    fd.update_layout(
        title="Deflection curve (visually scaled)", height=340, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", y=-0.3, x=0, font=dict(size=10)),
        xaxis_title="Position x (m)", yaxis_title="Relative vertical displacement"
    )
    st.plotly_chart(fd, use_container_width=True, config={"responsive": True, "displaylogo": False})


# ---------------------------------------------------------------------
# TAB 3 — EXISTING CALCULATIONS
# ---------------------------------------------------------------------
with tabs[2]:
    st.subheader("Equilibrium and numerical results")
    st.latex(r"\sum F_y=0:\quad R_A+R_B=\sum P_i+\int_0^L q(x)\,dx")
    st.latex(r"\sum M_A=0:\quad R_B L=\sum(P_i a_i)+\int_0^L xq(x)\,dx-\sum C_i")
    k1, k2, k3 = st.columns(3)
    k1.metric("Total downward load", f"{total:.4f} kN")
    k2.metric("Net applied couple (CCW +)", f"{couple:.4f} kN·m")
    k3.metric("Vertical equilibrium error", f"{eq_error:.2e} kN")
    st.write(f"**Support reactions:** Rₐ = {RA:.4f} kN; Rᵦ = {RB:.4f} kN")
    st.write(f"**Maximum absolute shear:** {abs(V[iV]):.4f} kN at x = {x[iV]:.3f} m")
    st.write(f"**Maximum absolute bending moment:** {abs(M[iM]):.4f} kN·m at x = {x[iM]:.3f} m")
    st.write(f"**Maximum downward deflection:** {d[id_]:.6f} m at x = {x[id_]:.3f} m")
    table = np.column_stack((x, q, V, M, d))
    csv = (
        "x_m,distributed_load_kN_per_m,shear_kN,moment_kN_m,downward_deflection_m\n"
        + "\n".join(",".join(f"{v:.9g}" for v in row) for row in table)
    )
    st.download_button(
        "⬇️ Download analysis data (CSV)", csv,
        "beam_analysis.csv", "text/csv", use_container_width=True
    )


# ---------------------------------------------------------------------
# TAB 4 — EXISTING THEORY
# ---------------------------------------------------------------------
with tabs[3]:
    st.subheader("Theory and assumptions")
    st.markdown("""
**Simply supported beam:** one pin support and one roller support. Both provide vertical reactions while allowing end rotation.

**Point load:** a concentrated force applied at a selected location.

**UDL:** a constant load intensity over a selected part of the span. Its resultant equals intensity multiplied by loaded length and acts at the loaded region's midpoint.

**UVL:** a linearly varying distributed load. Its resultant is the area under the load-intensity diagram and acts through that area's centroid.

**Applied moment:** a pure couple. It changes the bending-moment diagram by a jump but does not directly change the shear-force diagram.

**Engineering assumptions**
- Prismatic, linearly elastic beam following Euler–Bernoulli beam theory.
- Small deflections and constant flexural rigidity EI.
- Ideal pin and roller supports; statically determinate system.
- Self-weight is omitted unless entered as a distributed load.
- Deflection is estimated by numerical double integration of curvature.
- One instance of each load type can be combined in this educational model.
""")
    st.warning("Educational simulation only—not a certified structural-design tool. Verify units, sign conventions and results before applying them to real structures.")


# ---------------------------------------------------------------------
# TAB 5 — NEW REAL-WORLD APPLICATIONS: RAILWAY BRIDGE
# ---------------------------------------------------------------------
with tabs[4]:
    st.header("🚆 Real-World Applications Studio")
    st.subheader("Railway Bridge — Simply Supported Girder")
    st.caption(
        "Explore how a simplified simply supported railway bridge girder "
        "responds as an equivalent train load moves across the span."
    )
    st.info(
        "Educational model: the bridge girder is idealized as a simply supported "
        "beam with a single equivalent moving point load. A real railway bridge "
        "has multiple axles, rails, sleepers, deck components and dynamic effects."
    )

    st.markdown("### ⚙️ Railway simulation controls")
    rail_col1, rail_col2 = st.columns(2)

    with rail_col1:
        bridge_span = st.slider(
            "Bridge span (m)", 5.0, 30.0, 15.0, 1.0, key="rail_bridge_span"
        )
        train_load = st.slider(
            "Equivalent train load (kN)", 100.0, 2000.0, 600.0, 50.0,
            key="rail_train_load"
        )

    with rail_col2:
        train_position = st.slider(
            "Train load position (m)", 0.0, float(bridge_span),
            float(bridge_span/2), 0.1, key="rail_train_position"
        )
        bridge_EI = st.number_input(
            "Bridge girder flexural rigidity EI (kN·m²)",
            min_value=1000.0, value=500000.0, step=10000.0,
            key="rail_bridge_EI"
        )

    # The same beam solver is reused so the new scenario stays consistent
    # with the main BeamLab sign convention and analysis engine.
    rx, rq, rqudl, rquvl, rV, rM, rRA, rRB, rtotal, rcouple = solve_beam(
        bridge_span, 801,
        True, train_load, train_position,
        False, 0.0, 0.0, bridge_span,
        False, 0.0, 0.0, 0.0, bridge_span,
        False, 0.0, bridge_span/2, "Counterclockwise"
    )
    rd = integrate_deflection(rx, rM, bridge_EI)
    r_iV = int(np.argmax(np.abs(rV)))
    r_iM = int(np.argmax(np.abs(rM)))
    r_id = int(np.argmax(np.abs(rd)))

    st.divider()
    st.markdown("### 📊 Live bridge response")
    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.metric("Left reaction", f"{rRA:.2f} kN")
    rm2.metric("Right reaction", f"{rRB:.2f} kN")
    rm3.metric("Maximum |moment|", f"{abs(rM[r_iM]):.2f} kN·m")
    rm4.metric("Maximum deflection", f"{abs(rd[r_id])*1000:.3f} mm")

    st.divider()
    st.markdown("### 🌉 Interactive 3D railway bridge")
    st.caption(
        "Move the train-load position slider above. The train marker and "
        "the engineering response update when the slider changes."
    )

    # Deflection is intentionally exaggerated in the 3D scene.
    rail_deflection_scale = (
        -rd / max(float(np.max(np.abs(rd))), 1e-12) * 0.32
    )
    rail_fig = go.Figure()

    # Bridge deck surface
    deck_y = np.linspace(-0.62, 0.62, 8)
    deck_X, deck_Y = np.meshgrid(rx, deck_y)
    deck_Z = np.tile(rail_deflection_scale, (len(deck_y), 1))
    rail_fig.add_trace(go.Surface(
        x=deck_X, y=deck_Y, z=deck_Z,
        colorscale="Blues", showscale=False, opacity=0.92,
        name="Bridge deck", hoverinfo="skip"
    ))

    # Two rails
    for track_y in (-0.34, 0.34):
        rail_fig.add_trace(go.Scatter3d(
            x=[0, bridge_span], y=[track_y, track_y], z=[0.10, 0.10],
            mode="lines", line=dict(color="#37474F", width=8),
            name="Rail track", showlegend=False, hoverinfo="skip"
        ))

    # Sleepers
    for sleeper_x in np.linspace(0, bridge_span, 36):
        rail_fig.add_trace(go.Scatter3d(
            x=[sleeper_x, sleeper_x], y=[-0.53, 0.53],
            z=[0.065, 0.065], mode="lines",
            line=dict(color="#795548", width=4),
            showlegend=False, hoverinfo="skip"
        ))

    # Simplified train body: locomotive + two coaches.
    # Their positions follow the moving load marker, but the structural
    # calculation currently uses one equivalent point load.
    train_units = [
        (train_position, "Locomotive", "#D84315"),
        (train_position-1.35, "Coach 1", "#1565C0"),
        (train_position-2.70, "Coach 2", "#1565C0")
    ]
    for unit_x, unit_name, unit_color in train_units:
        if 0 <= unit_x <= bridge_span:
            rail_fig.add_trace(go.Scatter3d(
                x=[unit_x], y=[0], z=[0.53],
                mode="markers+text",
                marker=dict(size=16 if unit_name == "Locomotive" else 13,
                            color=unit_color, symbol="square"),
                text=[unit_name], textposition="top center",
                textfont=dict(size=10, color=unit_color),
                showlegend=False, name=unit_name
            ))

    # Mark the equivalent load location on the deck.
    rail_fig.add_trace(go.Scatter3d(
        x=[train_position], y=[0], z=[0.78],
        mode="markers+text",
        marker=dict(size=7, color="#C62828", symbol="diamond"),
        text=[f"Equivalent load: {train_load:.0f} kN"],
        textposition="top center",
        textfont=dict(size=10, color="#C62828"),
        showlegend=False, name="Equivalent train load"
    ))

    # Simplified support markers
    rail_fig.add_trace(go.Scatter3d(
        x=[0, bridge_span], y=[0, 0], z=[-0.30, -0.30],
        mode="markers+text",
        marker=dict(size=10, color="#263238"),
        text=["PIN SUPPORT", "ROLLER SUPPORT"],
        textposition="bottom center",
        textfont=dict(size=10, color="#263238"),
        showlegend=False, name="Supports"
    ))

    # Original undeformed reference line
    rail_fig.add_trace(go.Scatter3d(
        x=[0, bridge_span], y=[0, 0], z=[0, 0],
        mode="lines", line=dict(color="gray", width=2, dash="dash"),
        showlegend=False, name="Undeformed reference"
    ))

    rail_fig.update_layout(
        height=470,
        template="plotly_white",
        margin=dict(l=0, r=0, t=12, b=0),
        scene=dict(
            xaxis_title="Bridge span (m)",
            yaxis_title="Bridge width",
            zaxis_title="Vertical position (scaled)",
            aspectmode="manual",
            aspectratio=dict(x=2.0, y=0.8, z=0.7),
            camera=dict(eye=dict(x=1.6, y=1.5, z=1.0)),
            bgcolor="rgba(0,0,0,0)"
        )
    )
    st.plotly_chart(
        rail_fig, use_container_width=True,
        config={"responsive": True, "displaylogo": False,
                "scrollZoom": True, "displayModeBar": True}
    )
    st.caption(
        "Schematic 3D scene. The bridge deflection is visually exaggerated. "
        "The train graphic is illustrative; it is not a multi-axle load model."
    )

    st.divider()
    st.markdown("### 📈 Live Shear Force Diagram (SFD)")
    railway_sfd = go.Figure()
    railway_sfd.add_trace(go.Scatter(
        x=rx, y=rV, mode="lines", fill="tozeroy",
        line=dict(color="#1565C0", width=3), name="Shear force"
    ))
    railway_sfd.add_hline(y=0, line_dash="dash", line_color="gray")
    railway_sfd.update_layout(
        title="Railway bridge — Shear Force Diagram",
        height=330, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=35),
        xaxis_title="Bridge position (m)",
        yaxis_title="Shear force (kN)", showlegend=False
    )
    st.plotly_chart(railway_sfd, use_container_width=True,
                    config={"responsive": True, "displaylogo": False})

    st.markdown("### 📉 Live Bending Moment Diagram (BMD)")
    railway_bmd = go.Figure()
    railway_bmd.add_trace(go.Scatter(
        x=rx, y=rM, mode="lines", fill="tozeroy",
        line=dict(color="#EF6C00", width=3), name="Bending moment"
    ))
    railway_bmd.add_hline(y=0, line_dash="dash", line_color="gray")
    railway_bmd.update_layout(
        title="Railway bridge — Bending Moment Diagram",
        height=330, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=35),
        xaxis_title="Bridge position (m)",
        yaxis_title="Bending moment (kN·m)", showlegend=False
    )
    st.plotly_chart(railway_bmd, use_container_width=True,
                    config={"responsive": True, "displaylogo": False})

    st.markdown("### ↕️ Bridge girder deflection")
    railway_deflection = go.Figure()
    railway_deflection.add_trace(go.Scatter(
        x=rx, y=-rd*1000, mode="lines",
        line=dict(color="#8E24AA", width=3), name="Deflection"
    ))
    railway_deflection.add_hline(y=0, line_dash="dash", line_color="gray")
    railway_deflection.update_layout(
        title="Vertical deflection of bridge girder",
        height=320, template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=35),
        xaxis_title="Bridge position (m)",
        yaxis_title="Downward deflection (mm)", showlegend=False
    )
    st.plotly_chart(railway_deflection, use_container_width=True,
                    config={"responsive": True, "displaylogo": False})

    st.divider()
    st.markdown("### 🧠 Engineering observations")
    obs1, obs2 = st.columns(2)
    with obs1:
        st.write(f"**Bridge span:** {bridge_span:.1f} m")
        st.write(f"**Equivalent moving load:** {train_load:.1f} kN")
        st.write(f"**Load position:** {train_position:.2f} m")
        st.write(f"**Left reaction:** {rRA:.2f} kN")
    with obs2:
        st.write(f"**Right reaction:** {rRB:.2f} kN")
        st.write(f"**Maximum absolute shear:** {abs(rV[r_iV]):.2f} kN")
        st.write(f"**Maximum absolute moment:** {abs(rM[r_iM]):.2f} kN·m")
        st.write(f"**Maximum downward deflection:** {abs(rd[r_id])*1000:.3f} mm")

    st.success(
        "Change the train-load position to see how the support reactions, "
        "shear force, bending moment and deflection respond."
    )

    with st.expander("📘 Railway model assumptions"):
        st.markdown("""
- The bridge girder is represented as one simply supported beam.
- One equivalent vertical point load represents the train for this first version.
- The load is moved along the span using the position slider.
- The beam is assumed prismatic, linearly elastic and governed by Euler–Bernoulli beam theory.
- Dynamic impact, braking, lateral forces, multiple axle spacing, track interaction and self-weight are not included.
- The 3D train and bridge are schematic educational graphics, not construction drawings.
- This is not a certified railway bridge design or safety assessment.
""")


st.divider()
st.caption(
    "BeamLab • Built for phone, tablet and desktop • Interactive 3D beam • "
    "Numerical analysis • Real-world railway bridge learning model"
)
