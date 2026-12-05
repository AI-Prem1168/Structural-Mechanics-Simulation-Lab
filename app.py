import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Structural Mechanics Simulation Lab", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.metric-card {background: rgba(120,120,120,.08); padding: 12px 16px; border-radius: 12px;}
.small-note {font-size: .88rem; opacity: .78;}
</style>
""", unsafe_allow_html=True)

st.title("🏗️ Structural Mechanics Simulation Lab")
st.caption("Simply supported beam • Point load • UDL • UVL • Applied moment • SFD • BMD • Deflection")
st.info("Sign convention: downward forces are positive inputs; sagging bending moment is positive; counterclockwise applied couples are positive.")

def cumtrapz(y, x):
    result = np.zeros_like(y, dtype=float)
    result[1:] = np.cumsum((y[:-1] + y[1:]) * 0.5 * np.diff(x))
    return result

def build_loads(L, n, point_on, P, aP, udl_on, w, udl_a, udl_b,
                uvl_on, q0, q1, uvl_a, uvl_b, moment_on, C, aC, moment_direction):
    x = np.linspace(0, L, n)
    q = np.zeros(n)
    if udl_on and udl_b > udl_a:
        q[(x >= udl_a) & (x <= udl_b)] += w
    if uvl_on and uvl_b > uvl_a:
        mask = (x >= uvl_a) & (x <= uvl_b)
        q[mask] += q0 + (q1 - q0) * (x[mask] - uvl_a) / (uvl_b - uvl_a)

    Q = cumtrapz(q, x)
    S = cumtrapz(q * x, x)
    distributed_total = Q[-1]
    distributed_moment_A = S[-1]

    point_total = P if point_on else 0.0
    point_moment_A = P * aP if point_on else 0.0
    couple = (C if moment_direction == "Counterclockwise" else -C) if moment_on else 0.0

    RB = (distributed_moment_A + point_moment_A - couple) / L
    RA = distributed_total + point_total - RB

    V = RA - Q
    M = RA * x - (x * Q - S)

    if point_on:
        V -= P * (x >= aP)
        M -= P * np.maximum(x - aP, 0)
    if moment_on:
        M -= couple * (x >= aC)

    # Integrate curvature to obtain downward-positive deflection.
    # EI is applied later; this function returns the moment diagram.
    return x, q, V, M, RA, RB, distributed_total + point_total, couple

def integrate_deflection(x, M, EI):
    curvature = M / EI
    slope_raw = cumtrapz(curvature, x)
    y_raw = cumtrapz(slope_raw, x)
    y = y_raw - (x / x[-1]) * y_raw[-1]
    return y

def fmt(v, unit):
    return f"{v:,.3f} {unit}"

with st.sidebar:
    st.header("⚙️ Simulation controls")
    L = st.slider("Beam span, L (m)", 2.0, 20.0, 8.0, 0.5)
    EI = st.number_input("Flexural rigidity, EI (kN·m²)", min_value=1.0, value=20000.0, step=1000.0)
    resolution = st.select_slider("Diagram resolution", options=[201, 401, 801, 1201], value=801)
    st.divider()

    st.subheader("1. Point load")
    point_on = st.checkbox("Enable point load", value=True)
    P = st.number_input("Point load, P (kN)", min_value=0.0, value=20.0, step=1.0, disabled=not point_on)
    aP = st.slider("Position from left support (m)", 0.0, float(L), float(L/2), 0.1, disabled=not point_on)
    st.divider()

    st.subheader("2. Uniformly distributed load")
    udl_on = st.checkbox("Enable UDL", value=False)
    w = st.number_input("UDL intensity, w (kN/m)", min_value=0.0, value=5.0, step=0.5, disabled=not udl_on)
    udl_a = st.slider("UDL start (m)", 0.0, float(L), 0.0, 0.1, disabled=not udl_on)
    udl_b = st.slider("UDL end (m)", 0.0, float(L), float(L), 0.1, disabled=not udl_on)
    st.divider()

    st.subheader("3. Uniformly varying load")
    uvl_on = st.checkbox("Enable UVL", value=False)
    q0 = st.number_input("UVL intensity at start (kN/m)", min_value=0.0, value=0.0, step=0.5, disabled=not uvl_on)
    q1 = st.number_input("UVL intensity at end (kN/m)", min_value=0.0, value=8.0, step=0.5, disabled=not uvl_on)
    uvl_a = st.slider("UVL start (m)", 0.0, float(L), 0.0, 0.1, disabled=not uvl_on)
    uvl_b = st.slider("UVL end (m)", 0.0, float(L), float(L), 0.1, disabled=not uvl_on)
    st.divider()

    st.subheader("4. Applied moment")
    moment_on = st.checkbox("Enable applied moment", value=False)
    C = st.number_input("Moment magnitude (kN·m)", min_value=0.0, value=15.0, step=1.0, disabled=not moment_on)
    aC = st.slider("Moment position (m)", 0.0, float(L), float(L/2), 0.1, disabled=not moment_on)
    moment_direction = st.radio("Moment direction", ["Clockwise", "Counterclockwise"], horizontal=True, disabled=not moment_on)

    st.divider()
    st.caption("Tip: turn on several load types together to study combined loading.")

x, q, V, M, RA, RB, total_load, applied_couple = build_loads(
    L, resolution, point_on, P, aP, udl_on, w, udl_a, udl_b,
    uvl_on, q0, q1, uvl_a, uvl_b, moment_on, C, aC, moment_direction
)
deflection = integrate_deflection(x, M, EI)

# Global checks and extrema
equilibrium_error = RA + RB - total_load
max_shear_i = int(np.argmax(np.abs(V)))
max_moment_i = int(np.argmax(np.abs(M)))
max_deflection_i = int(np.argmax(np.abs(deflection)))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Left reaction, Rₐ", fmt(RA, "kN"))
m2.metric("Right reaction, Rᵦ", fmt(RB, "kN"))
m3.metric("Maximum |shear|", fmt(abs(V[max_shear_i]), "kN"))
m4.metric("Maximum |moment|", fmt(abs(M[max_moment_i]), "kN·m"))

tabs = st.tabs(["📊 Live diagrams", "🧮 Calculations", "📘 Theory & assumptions"])
with tabs[0]:
    st.subheader("Beam, loading and response")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.075,
                        subplot_titles=("Applied loading and supports", "Shear force diagram (SFD)",
                                        "Bending moment diagram (BMD)", "Deflected shape (illustrative)"))
    # Beam and supports
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#263238", width=9),
                             name="Beam"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0], y=[-0.22], mode="markers", marker_symbol="triangle-up",
                             marker_size=17, marker_color="#1976D2", name="Pin support"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[L], y=[-0.22], mode="markers", marker_symbol="circle",
                             marker_size=13, marker_color="#2E7D32", name="Roller support"), row=1, col=1)

    # Distributed load arrows
    if np.max(q) > 0:
        scale = 0.55 / np.max(q)
        indices = np.linspace(0, len(x)-1, 35, dtype=int)
        for i in indices:
            if q[i] > 0:
                fig.add_annotation(x=float(x[i]), y=0.12, ax=float(x[i]), ay=float(0.12 + q[i]*scale),
                                   xref="x", yref="y", axref="x", ayref="y",
                                   showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2,
                                   arrowcolor="#D97706")
    if point_on:
        fig.add_annotation(x=aP, y=0.05, ax=aP, ay=0.8, xref="x", yref="y", axref="x", ayref="y",
                           text=f"P = {P:g} kN", showarrow=True, arrowhead=2, arrowcolor="#C62828",
                           font=dict(color="#C62828"))
    if moment_on:
        fig.add_annotation(x=aC, y=0.28, text=f"↺ {C:g} kN·m" if moment_direction=="Counterclockwise" else f"↻ {C:g} kN·m",
                           showarrow=False, font=dict(color="#7B1FA2", size=15))
    fig.add_annotation(x=0, y=-0.48, text=f"Rₐ = {RA:.2f} kN", showarrow=False, font=dict(color="#1976D2"))
    fig.add_annotation(x=L, y=-0.48, text=f"Rᵦ = {RB:.2f} kN", showarrow=False, font=dict(color="#2E7D32"))

    fig.add_trace(go.Scatter(x=x, y=V, mode="lines", fill="tozeroy", line=dict(color="#1565C0", width=2),
                             name="Shear V(x)"), row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=M, mode="lines", fill="tozeroy", line=dict(color="#EF6C00", width=2),
                             name="Moment M(x)"), row=3, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)

    # Scale deflection only for visibility; label reports actual value.
    dmax = max(float(np.max(np.abs(deflection))), 1e-9)
    visual_scale = 0.65 / dmax
    fig.add_trace(go.Scatter(x=x, y=-deflection*visual_scale, mode="lines",
                             line=dict(color="#8E24AA", width=3), name="Deflected shape"), row=4, col=1)
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="gray", dash="dot"),
                             name="Undeformed axis"), row=4, col=1)

    fig.update_yaxes(title_text="Load", range=[-0.75, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="V (kN)", row=2, col=1)
    fig.update_yaxes(title_text="M (kN·m)", row=3, col=1)
    fig.update_yaxes(title_text="Shape*", row=4, col=1)
    fig.update_xaxes(title_text="Position along beam, x (m)", row=4, col=1)
    fig.update_layout(height=1000, template="plotly_white", margin=dict(l=25, r=25, t=65, b=35),
                      legend=dict(orientation="h", y=1.02, x=0), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("*Deflection shape is visually amplified for clarity. Numerical deflection below is in metres and depends on the EI value entered.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Maximum |bending moment|", fmt(abs(M[max_moment_i]), "kN·m"),
              f"at x = {x[max_moment_i]:.2f} m")
    c2.metric("Maximum |shear force|", fmt(abs(V[max_shear_i]), "kN"),
              f"at x = {x[max_shear_i]:.2f} m")
    c3.metric("Maximum downward deflection", fmt(deflection[max_deflection_i], "m"),
              f"at x = {x[max_deflection_i]:.2f} m")

with tabs[1]:
    st.subheader("Support reaction calculations")
    st.latex(r"\\sum F_y=0:\\quad R_A+R_B=\\sum P+\\int_0^L q(x)\\,dx")
    st.latex(r"\\sum M_A=0:\\quad R_B L=\\sum(P_i a_i)+\\int_0^L xq(x)\\,dx-\\sum C_i")
    st.write(f"Total applied downward load: **{total_load:.4f} kN**")
    st.write(f"Net applied couple (CCW positive): **{applied_couple:.4f} kN·m**")
    st.write(f"Calculated reactions: **Rₐ = {RA:.4f} kN**, **Rᵦ = {RB:.4f} kN**")
    st.write(f"Vertical equilibrium check (Rₐ + Rᵦ − total load): **{equilibrium_error:.3e} kN**")
    st.divider()
    st.subheader("Governing response values")
    st.write(f"- Maximum absolute shear: **{abs(V[max_shear_i]):.4f} kN** at **x = {x[max_shear_i]:.3f} m**")
    st.write(f"- Maximum absolute bending moment: **{abs(M[max_moment_i]):.4f} kN·m** at **x = {x[max_moment_i]:.3f} m**")
    st.write(f"- Maximum downward deflection: **{deflection[max_deflection_i]:.6f} m** at **x = {x[max_deflection_i]:.3f} m**")
    st.caption("Numerical integration is used for distributed loads and deflection; results converge as diagram resolution increases.")

    data = np.column_stack((x, q, V, M, deflection))
    csv = "x_m,distributed_load_kN_per_m,shear_kN,moment_kN_m,downward_deflection_m\n" + "\n".join(
        ",".join(f"{v:.8g}" for v in row) for row in data)
    st.download_button("⬇️ Download analysis data (CSV)", csv, "beam_analysis.csv", "text/csv")

with tabs[2]:
    st.subheader("Theory and assumptions")
    st.markdown("""
**Simply supported beam:** one pin support and one roller support. The supports provide vertical reactions and allow end rotation.

**Point load:** a concentrated force applied at a selected position.

**UDL:** a constant load intensity over a selected part of the span. Its resultant is the load intensity multiplied by the loaded length and acts at the loaded region's midpoint.

**UVL:** a linearly varying distributed load. Its resultant is the area under the load-intensity diagram and acts through that area's centroid.

**Applied moment:** a pure couple that changes the bending-moment diagram by a jump but does not directly change the shear-force diagram.

**Sign convention:** downward load inputs are positive. Counterclockwise couples are positive in the global equilibrium equation. Positive bending moment is sagging.
""")
    st.markdown("""
**Engineering assumptions**
- Beam is prismatic, linearly elastic and follows Euler–Bernoulli beam theory.
- Small deflections; constant flexural rigidity `EI`.
- Supports are ideal and the beam is statically determinate.
- Self-weight is not included unless entered as a distributed load.
- Deflection is estimated by numerical double integration of curvature.
- The current interface provides one editable instance of each load type; they can be combined.
""")
    st.warning("This is an educational simulation, not a certified structural-design tool. Check units, sign conventions and results before using them in engineering work.")

st.divider()
st.markdown("<div class='small-note'>Built for Mechanics learning • Adjust the controls in the sidebar to explore how loading changes reactions, shear, bending moment and deflection.</div>", unsafe_allow_html=True)
