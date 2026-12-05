import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Structural Mechanics Lab 2.0", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:1500px;}
div[data-testid="stMetric"] {background:rgba(120,120,120,.08); padding:12px; border-radius:12px;}
.stPlotlyChart {border-radius:12px; overflow:hidden;}
@media (max-width: 700px) {
  .block-container {padding-left: .8rem; padding-right: .8rem;}
  h1 {font-size:1.65rem !important;}
}
</style>
""", unsafe_allow_html=True)

st.title("🏗️ Structural Mechanics Simulation Lab")
st.caption("Version 2.0 • Interactive 3D beam • Point load • UDL • UVL • Applied moment • SFD • BMD")
st.info("Educational sign convention: downward loads are entered as positive; counterclockwise applied couples are positive; sagging bending moment is positive.")

def cumulative_trapezoid(y, x):
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum((y[:-1] + y[1:]) * 0.5 * np.diff(x))
    return out

def solve_beam(L, n, point_on, P, aP, udl_on, w, ua, ub,
               uvl_on, q0, q1, va, vb, moment_on, C, aC, direction):
    x = np.linspace(0, L, n)
    q = np.zeros(n)
    if udl_on and ub > ua:
        q[(x >= ua) & (x <= ub)] += w
    if uvl_on and vb > va:
        mask = (x >= va) & (x <= vb)
        q[mask] += q0 + (q1-q0)*(x[mask]-va)/(vb-va)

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
    return x, q, V, M, RA, RB, total_dist+point_force, couple

def integrate_deflection(x, M, EI):
    curvature = M/EI
    slope = cumulative_trapezoid(curvature, x)
    y0 = cumulative_trapezoid(slope, x)
    return y0 - (x/x[-1])*y0[-1]

def arrow3d(fig, x0, z0=0.85, length=0.62, color="#d62728"):
    fig.add_trace(go.Cone(x=[x0], y=[0], z=[z0], u=[0], v=[0], w=[-length],
                          anchor="tail", sizemode="absolute", sizeref=0.22,
                          colorscale=[[0,color],[1,color]], showscale=False,
                          hoverinfo="skip", name="Load arrow"))

with st.sidebar:
    st.header("⚙️ Beam & material")
    L = st.slider("Beam span L (m)", 2.0, 20.0, 8.0, 0.5)
    EI = st.number_input("Flexural rigidity EI (kN·m²)", min_value=1.0, value=20000.0, step=1000.0)
    n = st.select_slider("Calculation resolution", options=[201,401,801,1201], value=801)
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
    direction = st.radio("Moment direction", ["Clockwise","Counterclockwise"], horizontal=True, disabled=not moment_on)
    st.divider()
    st.subheader("3D display")
    exaggeration = st.slider("Deflection visual exaggeration", 1, 100, 25)
    beam_width = st.slider("Beam width (visual units)", 0.12, 0.60, 0.28, 0.02)
    st.caption("The 3D shape is exaggerated for visibility. Calculated deflection remains based on EI.")

x,q,V,M,RA,RB,total,couple = solve_beam(
    L,n,point_on,P,aP,udl_on,w,ua,ub,uvl_on,q0,q1,va,vb,moment_on,C,aC,direction
)
d = integrate_deflection(x,M,EI)
eq_error = RA+RB-total
iV = int(np.argmax(np.abs(V)))
iM = int(np.argmax(np.abs(M)))
id_ = int(np.argmax(np.abs(d)))

c1,c2,c3,c4 = st.columns(4)
c1.metric("Left reaction Rₐ",f"{RA:.3f} kN")
c2.metric("Right reaction Rᵦ",f"{RB:.3f} kN")
c3.metric("Maximum |V|",f"{abs(V[iV]):.3f} kN",f"x = {x[iV]:.2f} m")
c4.metric("Maximum |M|",f"{abs(M[iM]):.3f} kN·m",f"x = {x[iM]:.2f} m")

tabs = st.tabs(["🌐 3D beam model","📈 2D engineering diagrams","🧮 Calculations","📘 Theory & assumptions"])

with tabs[0]:
    st.subheader("Interactive 3D beam response")
    st.caption("Drag to rotate • Pinch or scroll to zoom • Double-tap/double-click to reset view")
    dmax = max(float(np.max(np.abs(d))),1e-12)
    zdef = -d/dmax * (0.42*exaggeration/25)
    # Rectangular beam surface: length x width, with vertical position from computed deflection.
    yy = np.linspace(-beam_width/2,beam_width/2,9)
    Xg,Yg = np.meshgrid(x,yy)
    Zg = np.tile(zdef,(len(yy),1))
    Cg = np.tile(M,(len(yy),1))
    fig3 = go.Figure()
    fig3.add_trace(go.Surface(x=Xg,y=Yg,z=Zg,surfacecolor=Cg,
        colorscale="RdYlBu_r",colorbar=dict(title="Bending<br>moment<br>(kN·m)",len=0.65),
        opacity=0.96,showscale=True,name="Beam surface",
        hovertemplate="x=%{x:.2f} m<br>y=%{y:.2f}<br>z=%{z:.4f} (scaled)<br>M=%{surfacecolor:.3f} kN·m<extra></extra>"))
    # Undeformed reference centreline
    fig3.add_trace(go.Scatter3d(x=x,y=np.zeros_like(x),z=np.zeros_like(x),mode="lines",
        line=dict(color="gray",width=3,dash="dash"),name="Undeformed axis"))
    # Supports
    fig3.add_trace(go.Scatter3d(x=[0,L],y=[0,0],z=[-0.10,-0.10],mode="markers+text",
        marker=dict(size=[8,8],symbol="diamond",color=["#1976D2","#2E7D32"]),
        text=["PIN","ROLLER"],textposition="bottom center",name="Supports"))
    # Point load
    if point_on and P > 0:
        arrow3d(fig3,aP)
        fig3.add_trace(go.Scatter3d(x=[aP],y=[0],z=[0.98],mode="text",
            text=[f"P = {P:g} kN"],textfont=dict(color="#ff6b6b",size=12),showlegend=False,hoverinfo="skip"))
    # Distributed load arrows, sampled for clarity
    if np.max(q)>0:
        sample=np.linspace(0,n-1, min(25,n),dtype=int)
        for j in sample:
            if q[j] > 0:
                arrow3d(fig3,float(x[j]),z0=0.62,length=0.42,color="#E69F00")
    # Applied couple shown as a curved arrow in the x-z plane
    if moment_on and C>0:
        theta=np.linspace(0,1.65*np.pi,60)
        radius=0.24
        fig3.add_trace(go.Scatter3d(x=aC+radius*np.cos(theta),y=np.zeros_like(theta),
            z=0.22+radius*np.sin(theta),mode="lines",line=dict(color="#a855f7",width=7),
            name=f"Applied couple ({direction.lower()})"))
        fig3.add_trace(go.Scatter3d(x=[aC+radius*np.cos(theta[-1])],y=[0],
            z=[0.22+radius*np.sin(theta[-1])],mode="markers",
            marker=dict(size=5,color="#a855f7"),showlegend=False))
    fig3.update_layout(height=620,margin=dict(l=0,r=0,t=25,b=0),
        scene=dict(xaxis_title="Beam span x (m)",yaxis_title="Beam width y",zaxis_title="Vertical response (scaled)",
        aspectmode="manual",aspectratio=dict(x=2.8,y=0.65,z=0.9),
        camera=dict(eye=dict(x=1.65,y=1.5,z=1.05)),
        bgcolor="rgba(0,0,0,0)"),
        legend=dict(orientation="h",y=1.02,x=0,font=dict(size=10)),
        template="plotly_white",hovermode="closest")
    st.plotly_chart(fig3,use_container_width=True,config={"responsive":True,"displaylogo":False})
    st.caption("Color represents the calculated bending-moment value along the beam. Vertical displacement is visually exaggerated; the displayed shape is not to physical scale.")
    st.markdown("**Peak response**")
    a,b,c=st.columns(3)
    a.metric("Maximum downward deflection",f"{d[id_]:.6f} m",f"x = {x[id_]:.2f} m")
    b.metric("Maximum absolute moment",f"{abs(M[iM]):.3f} kN·m")
    c.metric("Maximum absolute shear",f"{abs(V[iV]):.3f} kN")

with tabs[1]:
    st.subheader("Conventional 2D analysis diagrams")
    st.caption("Each diagram is separated to keep axes, labels and curves readable on phones and laptops.")
    figload=go.Figure()
    figload.add_trace(go.Scatter(x=[0,L],y=[0,0],mode="lines",line=dict(color="#263238",width=9),name="Beam"))
    if np.max(q)>0:
        figload.add_trace(go.Scatter(x=x,y=q,mode="lines",fill="tozeroy",line=dict(color="#E69F00",width=2),name="Distributed load q(x)"))
    if point_on and P>0:
        figload.add_annotation(x=aP,y=0,ax=aP,ay=max(1,P*0.045),text=f"P = {P:g} kN",showarrow=True,arrowhead=2,arrowcolor="#C62828")
    if moment_on:
        figload.add_annotation(x=aC,y=0.1,text=("↺ " if direction=="Counterclockwise" else "↻ ")+f"{C:g} kN·m",showarrow=False)
    figload.add_trace(go.Scatter(x=[0,L],y=[0,0],mode="markers+text",text=[f"Rₐ {RA:.2f} kN",""],textposition="bottom center",marker=dict(size=12,color="#1976D2"),name="Left support"))
    figload.update_layout(title="Applied loading and supports",height=330,template="plotly_white",
        margin=dict(l=20,r=20,t=55,b=25),legend=dict(orientation="h",y=-0.25,x=0,font=dict(size=10)),
        xaxis_title="Position x (m)",yaxis_title="Load intensity / schematic",showlegend=True)
    st.plotly_chart(figload,use_container_width=True,config={"responsive":True,"displaylogo":False})

    fV=go.Figure()
    fV.add_trace(go.Scatter(x=x,y=V,mode="lines",fill="tozeroy",line=dict(color="#1565C0",width=2.5),name="Shear V(x)"))
    fV.add_hline(y=0,line_dash="dash",line_color="gray")
    fV.update_layout(title="Shear Force Diagram (SFD)",height=360,template="plotly_white",
        margin=dict(l=20,r=20,t=55,b=25),showlegend=False,xaxis_title="Position x (m)",yaxis_title="Shear force V (kN)")
    st.plotly_chart(fV,use_container_width=True,config={"responsive":True,"displaylogo":False})

    fM=go.Figure()
    fM.add_trace(go.Scatter(x=x,y=M,mode="lines",fill="tozeroy",line=dict(color="#EF6C00",width=2.5),name="Moment M(x)"))
    fM.add_hline(y=0,line_dash="dash",line_color="gray")
    fM.update_layout(title="Bending Moment Diagram (BMD)",height=360,template="plotly_white",
        margin=dict(l=20,r=20,t=55,b=25),showlegend=False,xaxis_title="Position x (m)",yaxis_title="Bending moment M (kN·m)")
    st.plotly_chart(fM,use_container_width=True,config={"responsive":True,"displaylogo":False})

    fd=go.Figure()
    fd.add_trace(go.Scatter(x=x,y=-d,mode="lines",line=dict(color="#8E24AA",width=3),name="Deflected shape"))
    fd.add_trace(go.Scatter(x=[0,L],y=[0,0],mode="lines",line=dict(color="gray",dash="dash"),name="Original axis"))
    fd.update_layout(title="Deflection curve (visually scaled)",height=340,template="plotly_white",
        margin=dict(l=20,r=20,t=55,b=25),legend=dict(orientation="h",y=-0.3,x=0,font=dict(size=10)),
        xaxis_title="Position x (m)",yaxis_title="Relative vertical displacement")
    st.plotly_chart(fd,use_container_width=True,config={"responsive":True,"displaylogo":False})

with tabs[2]:
    st.subheader("Equilibrium and numerical results")
    st.latex(r"\\sum F_y=0:\\quad R_A+R_B=\\sum P_i+\\int_0^L q(x)\\,dx")
    st.latex(r"\\sum M_A=0:\\quad R_B L=\\sum(P_i a_i)+\\int_0^L xq(x)\\,dx-\\sum C_i")
    k1,k2,k3=st.columns(3)
    k1.metric("Total downward load",f"{total:.4f} kN")
    k2.metric("Net applied couple (CCW +)",f"{couple:.4f} kN·m")
    k3.metric("Vertical equilibrium error",f"{eq_error:.2e} kN")
    st.write(f"**Support reactions:** Rₐ = {RA:.4f} kN; Rᵦ = {RB:.4f} kN")
    st.write(f"**Maximum absolute shear:** {abs(V[iV]):.4f} kN at x = {x[iV]:.3f} m")
    st.write(f"**Maximum absolute bending moment:** {abs(M[iM]):.4f} kN·m at x = {x[iM]:.3f} m")
    st.write(f"**Maximum downward deflection:** {d[id_]:.6f} m at x = {x[id_]:.3f} m")
    table=np.column_stack((x,q,V,M,d))
    csv="x_m,distributed_load_kN_per_m,shear_kN,moment_kN_m,downward_deflection_m\n"+"\n".join(",".join(f"{v:.9g}" for v in row) for row in table)
    st.download_button("⬇️ Download analysis data (CSV)",csv,"beam_analysis.csv","text/csv",use_container_width=True)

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

st.divider()
st.caption("Structural Mechanics Simulation Lab 2.0 • Responsive charts • Interactive 3D beam • Numerical analysis")
