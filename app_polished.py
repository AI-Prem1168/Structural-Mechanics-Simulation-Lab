import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="BeamLab | Structural Mechanics Studio", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:1500px;}
div[data-testid="stMetric"] {background:rgba(120,120,120,.08); padding:12px; border-radius:12px;}
.stPlotlyChart {border-radius:12px; overflow:hidden;}
@media (max-width: 700px) {
  .block-container {padding-left: .65rem; padding-right: .65rem; padding-top: .65rem;}
  h1 {font-size:1.55rem !important; line-height:1.2 !important;}
  h2 {font-size:1.25rem !important;}
  [data-testid="stSlider"] {padding-top:.35rem; padding-bottom:.55rem;}
  [data-testid="stNumberInput"] button {min-width:2.25rem; min-height:2.25rem;}
  [data-testid="stCheckbox"] label, [data-testid="stRadio"] label {font-size:1rem;}
  [data-testid="stExpander"] summary {font-size:1.05rem; min-height:3rem;}
  .stPlotlyChart {width:100% !important;}
}
/* BeamLab visual polish */
:root { color-scheme: light; }
.stApp { background: linear-gradient(180deg, rgba(30, 90, 130, .035), transparent 22rem); }
h1, h2, h3 { letter-spacing: -0.025em; }
div[data-testid="stMetric"] { border: 1px solid rgba(100,120,140,.18); box-shadow: 0 2px 10px rgba(20,40,60,.045); }
div[data-testid="stTabs"] button { border-radius: 10px 10px 0 0; font-weight: 600; }
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button { border-radius: 10px; min-height: 2.7rem; font-weight: 600; }
div[data-testid="stExpander"] { border: 1px solid rgba(100,120,140,.2); border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("🏗️ BeamLab — Structural Mechanics Studio")
st.caption("Interactive beam laboratory • 3D response • Loads • SFD • BMD • Deflection")
st.info("Educational sign convention: downward loads are entered as positive; counterclockwise applied couples are positive; sagging bending moment is positive.")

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
    """Draw a downward 3D load arrow with an optional width offset."""
    fig.add_trace(go.Cone(x=[x0], y=[y0], z=[z0], u=[0], v=[0], w=[-length],
                          anchor="tail", sizemode="absolute", sizeref=0.16,
                          colorscale=[[0,color],[1,color]], showscale=False,
                          hoverinfo="skip", name="Load arrow"))

def add_support_3d(fig, x0, kind, beam_width):
    """Draw solid, closed support bodies with a ground/base plate."""
    half_y = max(beam_width * 0.62, 0.16)

    def triangular_prism(z_top, z_base, half_x, color, name):
        # Six vertices: triangular front and rear faces, joined into a closed prism.
        xs = [x0, x0-half_x, x0+half_x, x0, x0-half_x, x0+half_x]
        ys = [-half_y, -half_y, -half_y, half_y, half_y, half_y]
        zs = [z_top, z_base, z_base, z_top, z_base, z_base]
        faces = ([0,0,0,3,3,3,0,0,1,1,2,2],
                 [1,2,1,4,5,4,3,4,4,5,5,3],
                 [2,1,4,5,4,5,4,1,5,2,3,0])
        fig.add_trace(go.Mesh3d(x=xs,y=ys,z=zs,i=faces[0],j=faces[1],k=faces[2],
            color=color,opacity=1,flatshading=True,showscale=False,
            name=name,showlegend=False,hoverinfo="skip"))

    def base_plate(zc, half_x):
        # Solid rectangular plate under the support.
        hx, hy, hz = half_x, half_y*1.12, 0.045
        vx=[x0-hx,x0+hx,x0+hx,x0-hx,x0-hx,x0+hx,x0+hx,x0-hx]
        vy=[-hy,-hy,hy,hy,-hy,-hy,hy,hy]
        vz=[zc-hz]*4+[zc+hz]*4
        ii=[0,0,4,4,0,0,1,1,2,2,3,3]
        jj=[1,2,5,6,1,5,2,6,3,7,0,4]
        kk=[2,3,6,7,5,4,6,5,7,6,4,7]
        fig.add_trace(go.Mesh3d(x=vx,y=vy,z=vz,i=ii,j=jj,k=kk,
            color="#455A64",opacity=1,flatshading=True,showscale=False,
            showlegend=False,hoverinfo="skip"))

    if kind == "PIN":
        top, base, half_x = -0.025, -0.57, 0.34
        triangular_prism(top, base, half_x, "#78909C", "Solid pin support")
        base_plate(base-0.06, half_x+0.12)
    else:
        top, base, half_x = -0.025, -0.43, 0.34
        triangular_prism(top, base, half_x, "#90A4AE", "Solid roller rocker")
        # Two solid rollers, modelled as short cylinders with axes across beam width.
        for dx in (-0.14, 0.14):
            cx, cz, radius = x0+dx, base-0.105, 0.085
            theta=np.linspace(0,2*np.pi,32)
            yy=np.array([-half_y*0.78, half_y*0.78])
            Xc=np.array([[cx+radius*np.cos(t) for t in theta] for _ in yy])
            Zc=np.array([[cz+radius*np.sin(t) for t in theta] for _ in yy])
            Yc=np.array([[yyi]*len(theta) for yyi in yy])
            # Closed cylinder mesh with side quads triangulated.
            xx=Xc.ravel().tolist(); yv=Yc.ravel().tolist(); zv=Zc.ravel().tolist()
            ii=[]; jj=[]; kk=[]
            for k0 in range(len(theta)):
                k1=(k0+1)%len(theta)
                ii.extend([k0,k0+len(theta),k0]); jj.extend([k1,k1+len(theta),k1+len(theta)]); kk.extend([k1+len(theta),k1,k0+len(theta)])
            fig.add_trace(go.Mesh3d(x=xx,y=yv,z=zv,i=ii,j=jj,k=kk,
                color="#37474F",opacity=1,flatshading=True,showscale=False,
                showlegend=False,hoverinfo="skip"))
        base_plate(base-0.245, half_x+0.12)

with st.expander("⚙️ Simulation controls — adjust beam, loads and material", expanded=True):
    st.caption("Touch-friendly controls: change any value or drag a slider; the calculations and diagrams update automatically.")
    st.header("Beam & material")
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

x,q,q_udl,q_uvl,V,M,RA,RB,total,couple = solve_beam(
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

tabs = st.tabs(["🌐 3D beam model","📈 2D engineering diagrams","🧮 Calculations","📘 Theory & assumptions","🚆 Railway bridge • Moving train"])

with tabs[0]:
    st.subheader("Interactive 3D beam response")
    st.caption("Phone: drag with one finger to rotate, pinch with two fingers to zoom. Desktop: drag to rotate and scroll to zoom. Use the reset-camera control to return to the starting view.")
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
    # Realistic support symbols, aligned directly beneath the beam ends.
    add_support_3d(fig3, 0.0, "PIN", beam_width)
    add_support_3d(fig3, float(L), "ROLLER", beam_width)
    fig3.add_trace(go.Scatter3d(x=[0,L],y=[0,0],z=[-0.83,-0.83],mode="text",
        text=["PIN", "ROLLER"],textposition="bottom center",
        textfont=dict(size=11,color="#263238"),name="Support labels",showlegend=False))
    # Point load
    if point_on and P > 0:
        point_tip = float(np.interp(aP, x, zdef)) + 0.018
        point_arrow_len = 0.58
        arrow3d(fig3, float(aP), z0=point_tip + point_arrow_len,
                length=point_arrow_len, color="#d62728")
        fig3.add_trace(go.Scatter3d(x=[aP],y=[0],z=[point_tip + point_arrow_len + 0.08],mode="text",
            text=[f"P = {P:g} kN"],textfont=dict(color="#ff6b6b",size=12),showlegend=False,hoverinfo="skip"))
    # UDL: blue arrows with equal height over its loaded region.
    if udl_on and w > 0 and ub > ua:
        udl_indices = np.where((x >= ua) & (x <= ub))[0]
        if len(udl_indices) > 25:
            udl_indices = udl_indices[np.linspace(0, len(udl_indices)-1, 25, dtype=int)]
        for j in udl_indices:
            tip = float(zdef[j]) + 0.018
            arrow_len = 0.42
            arrow3d(fig3, float(x[j]), tip + arrow_len, arrow_len,
                    color="#1976D2", y0=-beam_width * 0.32)

    # UVL: orange arrows whose height follows the varying load intensity.
    if uvl_on and max(q0, q1) > 0 and vb > va:
        uvl_indices = np.where((x >= va) & (x <= vb) & (q_uvl > 0))[0]
        if len(uvl_indices) > 25:
            uvl_indices = uvl_indices[np.linspace(0, len(uvl_indices)-1, 25, dtype=int)]
        for j in uvl_indices:
            tip = float(zdef[j]) + 0.018
            arrow_len = 0.12 + 0.48 * float(q_uvl[j]) / max(q0, q1)
            arrow3d(fig3, float(x[j]), tip + arrow_len, arrow_len,
                    color="#E65100", y0=beam_width * 0.32)

    # Labels identify the two distributed-load types in the 3D view.
    if udl_on and w > 0 and ub > ua:
        fig3.add_trace(go.Scatter3d(x=[(ua+ub)/2], y=[-beam_width*0.32], z=[0.78],
            mode="text", text=["UDL"], textfont=dict(size=11,color="#1976D2"),
            showlegend=False, hoverinfo="skip"))
    if uvl_on and max(q0,q1) > 0 and vb > va:
        fig3.add_trace(go.Scatter3d(x=[(va+vb)/2], y=[beam_width*0.32], z=[0.92],
            mode="text", text=["UVL"], textfont=dict(size=11,color="#E65100"),
            showlegend=False, hoverinfo="skip"))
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
    fig3.update_layout(height=440,margin=dict(l=0,r=0,t=8,b=4),
        scene=dict(xaxis_title="Beam span x (m)",yaxis_title="Beam width y",zaxis_title="Vertical response (scaled)",
        aspectmode="manual",aspectratio=dict(x=1.75,y=0.82,z=0.78),
        camera=dict(eye=dict(x=1.55,y=1.65,z=1.0)),
        zaxis=dict(range=[-1.0,1.15]),bgcolor="rgba(0,0,0,0)"),
        legend=dict(orientation="h",y=1.02,x=0,font=dict(size=10)),
        template="plotly_white",hovermode="closest")
    st.plotly_chart(fig3,use_container_width=True,config={"responsive":True,"displaylogo":False,"scrollZoom":True,"doubleClick":"reset","displayModeBar":True})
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
    # UDL is shown as a constant blue rectangular distribution.
    if udl_on and w > 0 and ub > ua:
        figload.add_trace(go.Scatter(x=x,y=q_udl,mode="lines",fill="tozeroy",
            fillcolor="rgba(25,118,210,0.16)",line=dict(color="#1976D2",width=3),
            name="UDL - Constant load"))

    # UVL is shown separately as a varying orange distribution.
    if uvl_on and max(q0,q1) > 0 and vb > va:
        figload.add_trace(go.Scatter(x=x,y=q_uvl,mode="lines",fill="tozeroy",
            fillcolor="rgba(230,81,0,0.16)",line=dict(color="#E65100",width=3,dash="dash"),
            name="UVL - Varying load"))
    if point_on and P>0:
        figload.add_annotation(x=aP,y=0,ax=aP,ay=max(1,P*0.045),text=f"P = {P:g} kN",showarrow=True,arrowhead=2,arrowcolor="#C62828")
    if moment_on:
        figload.add_annotation(x=aC,y=0.1,text=("↺ " if direction=="Counterclockwise" else "↻ ")+f"{C:g} kN·m",showarrow=False)
    # Conventional 2D support symbols, touching the beam underside.
    figload.add_trace(go.Scatter(x=[0,-0.28,0.28,0],y=[0,-0.48,-0.48,0],
        mode="lines",fill="toself",fillcolor="#90A4AE",line=dict(color="#455A64",width=1.5),
        name="Pin support",hoverinfo="skip"))
    figload.add_trace(go.Scatter(x=[L,L-0.28,L+0.28,L],y=[0,-0.38,-0.38,0],
        mode="lines",fill="toself",fillcolor="#90A4AE",line=dict(color="#455A64",width=1.5),
        name="Roller support",hoverinfo="skip"))
    figload.add_trace(go.Scatter(x=[L-0.13,L+0.13],y=[-0.46,-0.46],mode="markers",
        marker=dict(size=9,color="#37474F",symbol="circle"),showlegend=False,hoverinfo="skip"))
    figload.add_trace(go.Scatter(x=[-0.42,0.42],y=[-0.52,-0.52],mode="lines",
        line=dict(color="#455A64",width=3),showlegend=False,hoverinfo="skip"))
    figload.add_trace(go.Scatter(x=[L-0.42,L+0.42],y=[-0.58,-0.58],mode="lines",
        line=dict(color="#455A64",width=3),showlegend=False,hoverinfo="skip"))
    figload.add_annotation(x=0,y=-0.62,text=f"PIN · Rₐ {RA:.2f} kN",showarrow=False,yanchor="top")
    figload.add_annotation(x=L,y=-0.68,text=f"ROLLER · Rᵦ {RB:.2f} kN",showarrow=False,yanchor="top")
    figload.update_yaxes(range=[-0.9,max(1.5,float(np.max(q))*1.25 if np.max(q)>0 else 1.5)])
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
    st.latex(r"\sum F_y=0:\quad R_A+R_B=\sum P_i+\int_0^L q(x)\,dx")
    st.latex(r"\sum M_A=0:\quad R_B L=\sum(P_i a_i)+\int_0^L xq(x)\,dx-\sum C_i")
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


# -----------------------------------------------------------------------------
# Moving train / railway bridge demonstration (quasi-static moving axle loads)
# -----------------------------------------------------------------------------
def add_box3d(fig, cx, cy, cz, sx, sy, sz, color, name, opacity=1.0):
    hx, hy, hz = sx/2, sy/2, sz/2
    xx=[cx-hx,cx+hx,cx+hx,cx-hx,cx-hx,cx+hx,cx+hx,cx-hx]
    yy=[cy-hy,cy-hy,cy+hy,cy+hy,cy-hy,cy-hy,cy+hy,cy+hy]
    zz=[cz-hz,cz-hz,cz-hz,cz-hz,cz+hz,cz+hz,cz+hz,cz+hz]
    ii=[0,0,4,4,0,0,1,1,2,2,3,3]
    jj=[1,2,5,6,1,5,2,6,3,7,0,4]
    kk=[2,3,6,7,5,4,6,5,7,6,4,7]
    fig.add_trace(go.Mesh3d(x=xx,y=yy,z=zz,i=ii,j=jj,k=kk,color=color,
        opacity=opacity,flatshading=True,showscale=False,name=name,showlegend=False,
        hovertemplate=name+'<extra></extra>'))

def add_wheel3d(fig, cx, cy, cz, radius=0.29, width=0.16):
    # Wheel axis runs across the track (y direction).
    theta=np.linspace(0,2*np.pi,32)
    ys=[cy-width/2,cy+width/2]
    X=np.array([[cx+radius*np.cos(t) for t in theta] for _ in ys])
    Z=np.array([[cz+radius*np.sin(t) for t in theta] for _ in ys])
    Y=np.array([[yy]*len(theta) for yy in ys])
    xx=X.ravel().tolist(); yy=Y.ravel().tolist(); zz=Z.ravel().tolist()
    ii=[]; jj=[]; kk=[]
    for k in range(len(theta)):
        kn=(k+1)%len(theta)
        ii.extend([k,k+len(theta)]); jj.extend([kn,kn+len(theta)]); kk.extend([kn+len(theta),k])
    fig.add_trace(go.Mesh3d(x=xx,y=yy,z=zz,i=ii,j=jj,k=kk,color="#263238",
        flatshading=True,showscale=False,showlegend=False,name="Steel wheel"))
    # Bright hub ring makes the wheelset visible at phone scale.
    fig.add_trace(go.Scatter3d(x=cx+radius*.55*np.cos(theta),
        y=np.full_like(theta,cy+width/2+.006),z=cz+radius*.55*np.sin(theta),
        mode="lines",line=dict(color="#B0BEC5",width=3),showlegend=False,hoverinfo="skip"))

def moving_axle_analysis(L, n, axle_x, axle_load, EI):
    valid=[(float(a),float(p)) for a,p in zip(axle_x,axle_load) if 0 <= a <= L]
    total=sum(p for _,p in valid)
    moment=sum(p*a for a,p in valid)
    RB=moment/L if L else 0.0
    RA=total-RB
    xx=np.linspace(0,L,n)
    V=np.full(n,RA,dtype=float)
    M=RA*xx
    for a,p in valid:
        V-=p*(xx>=a)
        M-=p*np.maximum(xx-a,0)
    d=integrate_deflection(xx,M,EI)
    return xx,V,M,d,RA,RB,total,valid

with tabs[4]:
    st.subheader("🚆 Railway bridge — automatic moving train")
    st.markdown("Start the train and watch it repeatedly cross the bridge. The support reactions, SFD, BMD and estimated deflection recalculate at every animation step; pause whenever you like.")
    st.info("Engineering model: quasi-static moving axle loads. The animation updates the structural response, but does not simulate vibration, impact or resonance.")
    if "train_lead" not in st.session_state:
        st.session_state["train_lead"] = float(L / 2)
    if "train_auto" not in st.session_state:
        st.session_state["train_auto"] = False
    if "train_speed" not in st.session_state:
        st.session_state["train_speed"] = 2
    def reset_train_position():
        # Button callbacks run before the next script rerun, so widget state
        # can be safely updated here.
        st.session_state["train_auto"] = False
        st.session_state["train_lead"] = -5.0

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1, 1])
    with ctrl1:
        auto_on = st.toggle("▶ Start automatic movement", key="train_auto")
    with ctrl2:
        speed = st.select_slider("Train speed", options=[1, 2, 3, 4, 5], key="train_speed", help="1 = slow, 5 = fast")
    with ctrl3:
        st.button("↺ Reset position", use_container_width=True, on_click=reset_train_position)

    max_lead = float(L + 5)

    @st.fragment(run_every=0.20 if auto_on else None)
    def render_moving_train():
        # Advance the train on each timed fragment rerun.
        if auto_on:
            step = 0.08 * float(speed)
            next_lead = st.session_state["train_lead"] + step
            # Loop the train back to the approach side after it clears the bridge.
            st.session_state["train_lead"] = -5.0 if next_lead > max_lead else next_lead
        show_forces=st.checkbox("Show downward axle-force arrows",True)
        # The slider remains available for precise manual positioning when paused.
        lead=st.slider("Train position — leading axle (m)",-5.0,max_lead,float(L/2),0.1,
            key="train_lead",help="Pause automatic movement to position the train manually.")
        st.caption(f"{'🟢 Train moving' if auto_on else '⏸️ Train paused'} • Leading axle at {lead:.2f} m • Speed {st.session_state['train_speed']}×")
        # Slider is deliberately the direct control so it works consistently on mobile browsers.
        axle_offsets=np.array([0.0,1.55,5.1,6.65,10.2,11.75,15.3,16.85])
        axle_loads=np.array([115.0,115.0,82.0,82.0,82.0,82.0,82.0,82.0])
        axle_positions=lead-axle_offsets
        tx,tV,tM,td,tRA,tRB,ttotal,valid_axles=moving_axle_analysis(L,n,axle_positions,axle_loads,EI)
        tiM=int(np.argmax(np.abs(tM))); tiV=int(np.argmax(np.abs(tV))); tid=int(np.argmax(np.abs(td)))
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Bridge reaction Rₐ",f"{tRA:.2f} kN")
        m2.metric("Bridge reaction Rᵦ",f"{tRB:.2f} kN")
        m3.metric("Peak |B.M.|",f"{abs(tM[tiM]):.2f} kN·m")
        m4.metric("Peak deflection",f"{td[tid]:.5f} m")

        # 3D bridge deck, rails, sleepers and a multi-car passenger train.
        figtrain=go.Figure()
        add_box3d(figtrain,L/2,0,-0.20,L+0.6,1.65,0.30,"#607D8B","Bridge deck")
        # Rails extend slightly beyond the bridge span.
        for yy in (-0.48,0.48):
            add_box3d(figtrain,L/2,yy,0.015,L+0.9,0.10,0.10,"#455A64","Steel rail")
        sleeper_x=np.arange(-0.2,L+0.21,0.55)
        for sx in sleeper_x:
            add_box3d(figtrain,float(sx),0,-0.055,0.18,1.45,0.12,"#795548","Railway sleeper")
        # Axle positions: two locomotive bogies and three coach bogies.
        # Vehicle body locations follow the leading axle; all dimensions are schematic.
        vehicles=[(lead-0.80,3.15,1.35,2.25,"#F9A825","Locomotive"),
                  (lead-5.95,4.65,1.30,1.95,"#D84315","Passenger coach 1"),
                  (lead-11.05,4.65,1.30,1.95,"#1565C0","Passenger coach 2"),
                  (lead-16.15,4.65,1.30,1.95,"#00897B","Passenger coach 3")]
        for cx,length,width,height,color,label in vehicles:
            # Keep a vehicle in view while any part overlaps the bridge scene window.
            if cx+length/2 < -2 or cx-length/2 > L+2:
                continue
            base_z=0.93
            add_box3d(figtrain,cx,0,base_z,length,width,height,color,label)
            # Roof and lower chassis details.
            add_box3d(figtrain,cx,0,base_z+height/2+0.035,length*.92,width*.94,.09,"#CFD8DC",label+" roof")
            add_box3d(figtrain,cx,0,0.48,length*.90,width*.86,.16,"#263238",label+" chassis")
            # Windows on both sides.
            window_count=6 if "coach" in label else 3
            for side in (-1,1):
                for wi in range(window_count):
                    wx=cx-length*.36+wi*(length*.72/max(window_count-1,1))
                    add_box3d(figtrain,wx,side*(width/2+.012),1.18,.38,.025,.34,"#B3E5FC",label+" window")
            if "coach" in label:
                for side in (-1,1):
                    add_box3d(figtrain,cx+length*.43,side*(width/2+.018),.92,.28,.035,.88,"#ECEFF1",label+" door")
            else:
                # Cab windshield and front lamps on the locomotive nose.
                add_box3d(figtrain,cx+length*.34,0,1.25,.34,width*.78,.48,"#90CAF9","Locomotive windshield")
                for side in (-1,1):
                    figtrain.add_trace(go.Scatter3d(x=[cx+length*.49],y=[side*.30],z=[.78],mode="markers",
                        marker=dict(size=7,color="#FFF59D",line=dict(color="#F9A825",width=1)),
                        showlegend=False,name="Headlight"))
        # Draw wheels at every axle that is currently near the scene.
        for ax in axle_positions:
            if -2 <= ax <= L+2:
                for side in (-1,1):
                    add_wheel3d(figtrain,float(ax),side*.48,.31)
        if show_forces:
            for ax,p in valid_axles:
                figtrain.add_trace(go.Scatter3d(x=[ax,ax],y=[0,0],z=[1.85,0.52],mode="lines+markers",
                    line=dict(color="#D32F2F",width=5),marker=dict(size=[0,5],color="#D32F2F"),
                    showlegend=False,hovertemplate=f"Axle load: {p:.0f} kN<extra></extra>"))
                figtrain.add_trace(go.Cone(x=[ax],y=[0],z=[.70],u=[0],v=[0],w=[-.18],
                    anchor="tail",sizemode="absolute",sizeref=.14,colorscale=[[0,"#D32F2F"],[1,"#D32F2F"]],
                    showscale=False,showlegend=False,hoverinfo="skip"))
        figtrain.update_layout(title="3D passenger train crossing the bridge (schematic engineering model)",
            height=510,margin=dict(l=0,r=0,t=45,b=0),template="plotly_white",
            scene=dict(xaxis_title="Bridge span (m)",yaxis_title="Track width",zaxis_title="Height",
                xaxis=dict(range=[-1,L+1]),yaxis=dict(range=[-1.25,1.25]),zaxis=dict(range=[-0.5,2.25]),
                aspectmode="manual",aspectratio=dict(x=2.1,y=.65,z=.65),camera=dict(eye=dict(x=1.55,y=1.65,z=1.05))))
        st.plotly_chart(figtrain,use_container_width=True,config={"responsive":True,"displaylogo":False,"scrollZoom":True})
        st.caption("The train is a detailed schematic 3D model with a locomotive, passenger coaches, windows, doors, bogie positions, wheels, rails and sleepers. Geometry is illustrative, not manufacturing-scale CAD.")

        st.markdown("#### Live structural response to the moving axles")
        r1,r2=st.columns(2)
        with r1:
            fsv=go.Figure(go.Scatter(x=tx,y=tV,mode="lines",fill="tozeroy",line=dict(color="#1565C0",width=2.5)))
            fsv.add_hline(y=0,line_dash="dash",line_color="gray")
            fsv.update_layout(title="Shear Force Diagram",height=300,template="plotly_white",margin=dict(l=15,r=15,t=45,b=25),xaxis_title="x (m)",yaxis_title="V (kN)")
            st.plotly_chart(fsv,use_container_width=True,config={"displayModeBar":False,"responsive":True})
        with r2:
            fsm=go.Figure(go.Scatter(x=tx,y=tM,mode="lines",fill="tozeroy",line=dict(color="#EF6C00",width=2.5)))
            fsm.add_hline(y=0,line_dash="dash",line_color="gray")
            fsm.update_layout(title="Bending Moment Diagram",height=300,template="plotly_white",margin=dict(l=15,r=15,t=45,b=25),xaxis_title="x (m)",yaxis_title="M (kN·m)")
            st.plotly_chart(fsm,use_container_width=True,config={"displayModeBar":False,"responsive":True})
        fdef=go.Figure()
        fdef.add_trace(go.Scatter(x=tx,y=-td,mode="lines",line=dict(color="#8E24AA",width=3),name="Deflected shape"))
        fdef.add_hline(y=0,line_dash="dash",line_color="gray")
        fdef.update_layout(title="Estimated bridge deflection",height=280,template="plotly_white",margin=dict(l=15,r=15,t=45,b=25),xaxis_title="x (m)",yaxis_title="Relative deflection (m)")
        st.plotly_chart(fdef,use_container_width=True,config={"displayModeBar":False,"responsive":True})
        st.write(f"**Axles currently on the bridge:** {len(valid_axles)} of {len(axle_positions)}")
        st.write(f"**Total load currently on the bridge:** {ttotal:.2f} kN")
        st.write(f"**Maximum moment:** {abs(tM[tiM]):.2f} kN·m at x = {tx[tiM]:.2f} m")
        st.write(f"**Maximum shear:** {abs(tV[tiV]):.2f} kN at x = {tx[tiV]:.2f} m")
        st.write(f"**Maximum estimated deflection:** {td[tid]:.6f} m at x = {tx[tid]:.2f} m")
        if valid_axles:
            st.dataframe({"Axle position on bridge (m)":[round(a,3) for a,_ in valid_axles],
                          "Axle load (kN)":[p for _,p in valid_axles]},use_container_width=True,hide_index=True)
        else:
            st.caption("The train is currently outside the bridge span. Move the position slider to bring its axles onto the bridge.")

    render_moving_train()

st.divider()
st.caption("BeamLab • Built for phone, tablet and desktop • Interactive 3D beam • Numerical analysis")
