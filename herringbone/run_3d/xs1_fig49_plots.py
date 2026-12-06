# ===================== ittime.py =====================
import numpy as np
def seed_time(st, to_ms):
    """time along each streamline in ms, counted from its upstream end.
    VTK gives IntegrationTime from the seed (negative for the backward part, possibly as a separate line);
    shift all points of one seed so that the upstream end is t=0."""
    IT=np.asarray(st["IntegrationTime"],float)*to_ms
    sid=np.asarray(st["SeedIds"]).astype(int) if "SeedIds" in st.cell_data else None
    t=np.empty_like(IT); L=st.lines; i=0; cell=0; mins={}
    cells=[]
    while i<len(L):
        m=L[i]; idx=L[i+1:i+1+m]; i+=1+m; k=sid[cell] if sid is not None else cell
        cells.append((k,idx)); mins[k]=min(mins.get(k,np.inf),IT[idx].min()); cell+=1
    for k,idx in cells: t[idx]=IT[idx]-mins[k]
    return t

# ===================== probe.py =====================
import os,sys,numpy as np
os.environ["TP"]="4.9"
sys.path.insert(0,"/mnt/user-data/uploads/herringbone")
from herringbone_idealised import Herringbone, herringbone_mask
XN,YN,ZN=736,64,64; DX=1.2/YN; TAU_F,NU=0.6,1e-6
TO=(DX*1e-3)/((1/3)*(TAU_F-0.5)*(DX*1e-3)**2/NU)*1000
solid=herringbone_mask(XN,YN,ZN,Herringbone())[1:XN+1,1:YN+1,1:ZN+1]
d=np.load("/mnt/user-data/uploads/herringbone/run_3d/fields3d/fields3d_iter_010200.npz")
phi=d["phi"].astype(float); u=d["u"].astype(float)*TO
liq=(phi>=0.5)&~solid
np.savez_compressed("field.npz",u=u.astype(np.float32),phi=phi.astype(np.float32),solid=solid)
print("speed max",np.linalg.norm(u[:,liq],axis=0).max())
for y in (10,22,32,42,54):
    xs=np.where(~solid[:,y,8])[0]; cut=np.where(np.diff(xs)>1)[0]+1
    runs=[(r[0],r[-1]) for r in np.split(xs,cut)][:3]
    print("y",y,"grooves (x cells, z=8):",runs)
    for a,b in runs[:2]:
        ux=u[0,a:b+1,y,1:15]; m=liq[a:b+1,y,1:15]
        print("   groove x%d-%d: min u_x %.2f mm/s, frac cells u_x<0 %.2f"%(a,b,ux[m].min(),(ux[m]<0).mean()))
# film surface height
h=np.array([np.where(phi[x,32]>=0.5)[0].max() for x in range(40,160)])
print("surface z cell at y=32, x40-160:",h.min(),h.max(),"floor z=15")

# ===================== section.py =====================
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator as RGI
from matplotlib.colors import LogNorm
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
DX=1.2/64; ZF=15
n=np.array([1,-1])/np.sqrt(2)
P0=np.array([91.5,52.0])                 # groove 1 centre on the arm t > t_apex (index coords)
sig=np.arange(-16,44.01,0.25); zz=np.arange(0,30.01,0.25)
X=P0[0]+sig[None,:]*n[0]; Y=P0[1]+sig[None,:]*n[1]; Z=np.repeat(zz[:,None],len(sig),1)
X=np.repeat(X,len(zz),0); Y=np.repeat(Y,len(zz),0)
pts=np.stack([X,Y,Z],-1)
ax_=(np.arange(736),np.arange(64),np.arange(64))
I=lambda a,m="linear": RGI(ax_,a,method=m,bounds_error=False,fill_value=np.nan)(pts)
ux,uy,uz=(I(u[k]) for k in range(3)); ph=I(phi); so=I(solid.astype(float),"nearest")>0.5
un=ux*n[0]+uy*n[1]
liq=(ph>=0.5)&~so
U=np.where(liq,un,np.nan); W=np.where(liq,uz,np.nan)
s_mm=sig*DX; z_mm=(zz-ZF+0.5)*DX
np.savez("section.npz",s=s_mm,z=z_mm,U=U,W=W,ph=ph,so=so)
spd=np.hypot(U,W)
fig,a=plt.subplots(figsize=(7,3))
a.pcolormesh(s_mm,z_mm,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
sp=a.streamplot(s_mm,z_mm,np.nan_to_num(U),np.nan_to_num(W),density=(4.5,2.5),color=np.nan_to_num(spd,nan=1e-3)+1e-3,
                cmap="turbo",norm=LogNorm(0.3,60),linewidth=0.6,arrowsize=0.5,broken_streamlines=False)
a.contour(s_mm,z_mm,ph,[0.5],colors="k",linewidths=1)
a.set_aspect("equal"); a.set_xlabel("s across the grooves (mm)"); a.set_ylabel("z (mm)")
fig.colorbar(sp.lines,ax=a,label="in-plane speed (mm/s)")
fig.tight_layout(); fig.savefig("section_test.png",dpi=200)

# ===================== sectionD.py =====================
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
DX=1.2/64; ZF=15
# left-hand arm looking downstream (+x): y > apex. Groove direction a=(1,1)/sqrt2, groove 1 centre P0 as in plane A-A
a=np.array([1,1])/np.sqrt(2); P0=np.array([91.5,52.0])
tA=(21.0-P0[1])/a[1]; tW=(63.5-P0[1])/a[1]          # apex (y=21) to side wall (y=63.5)
t=np.arange(tA,tW,0.25); z=np.arange(0,30.01,0.25)
X=P0[0]+t*a[0]; Y=P0[1]+t*a[1]
pts=np.stack(np.broadcast_arrays(X[None,:],Y[None,:],z[:,None]),-1)
ax=(np.arange(736),np.arange(64),np.arange(64))
I=lambda q,m="linear":RGI(ax,q,method=m,bounds_error=False,fill_value=np.nan)(pts)
ux,uy,uz=(I(u[k]) for k in range(3)); ph=I(phi); so=I(solid.astype(float),"nearest")>0.5
ua=ux*a[0]+uy*a[1]; liq=(ph>=0.5)&~so
np.savez("sectionD.npz",d=(t-t[0])*DX,z=(z+0.5-ZF)*DX,U=np.where(liq,ua,np.nan),W=np.where(liq,uz,np.nan),ph=ph,so=so,p0=[X[0],Y[0]],p1=[X[-1],Y[-1]])
print("from",X[0],Y[0],"to",X[-1],Y[-1],"len mm",(t[-1]-t[0])*DX)
print("gas in groove?",((ph<0.5)&~so&(z[:,None]<ZF)).sum())

# ===================== groove_proj.py =====================
import numpy as np, pyvista as pv
from ittime import seed_time
from scipy.interpolate import RegularGridInterpolator as RGI
pv.OFF_SCREEN=True
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
DX=1.2/64; ZF=15; X0,X1=30,200; YA=21.0            # apex of train 1 at y = 0.4 mm -> cell 21
sl=slice(X0,X1); ph=phi[sl]; so=solid[sl]; uu=u[:,sl]; liq=(ph>=0.5)&~so; NX=X1-X0
g=pv.ImageData(dimensions=(NX,64,64),spacing=(1,1,1),origin=(X0,0,0))   # index units
fl=lambda a:a.ravel(order="F").astype(np.float32)
g["u"]=np.stack([fl(np.where(liq,uu[k],0)) for k in range(3)],1); g["speed"]=np.linalg.norm(g["u"],axis=1)
out={}
for side,n,ysel in (("left",np.array([1,1])/np.sqrt(2),lambda y:y<YA-1),("right",np.array([1,-1])/np.sqrt(2),lambda y:y>YA+1)):
    # grooves 1 and 2 of this arm: open cells below the floor, within the first two grooves (s window)
    P0=np.array([91.5,52.0]) if side=="right" else None
    cells=np.argwhere(liq[:,:,2:ZF+6]); cells[:,0]+=X0; cells[:,2]+=2
    allc=cells
    cells=cells[ysel(cells[:,1])]
    s=cells[:,0]*n[0]+cells[:,1]*n[1]
    gro=cells[:,2]<ZF; s_open=np.sort(np.unique(np.round(s[gro])))
    # find first two groove bands in s
    bands=np.split(s_open,np.where(np.diff(s_open)>2)[0]+1)[:2]
    lo,hi=bands[0][0]-12,bands[1][-1]+12
    keep=(s>=lo)&(s<=hi)&(cells[:,2]<ZF); c=cells[keep]
    rng=np.random.default_rng(3); c=c[rng.choice(len(c),min(900,len(c)),replace=False)]
    st=g.streamlines_from_source(pv.PolyData(c.astype(float)+rng.uniform(-.3,.3,c.shape)),vectors="u",max_length=60,max_steps=20000,integration_direction="both")
    P=st.points; L=st.lines; sp=st["speed"]; IT=seed_time(st,DX*1000.0)   # cells/(mm/s)*mm/cell -> s -> ms, from the upstream end of each streamline (backward+forward joined)
    lines=[]; i=0
    while i<len(L):
        m=L[i]; idx=L[i+1:i+1+m]; i+=1+m
        q=P[idx]; ok=ysel(q[:,1])
        if ok.sum()>5:
            ti=IT[idx]; o=np.argsort(ti); q=q[o]; ok=ok[o]; ti=ti[o]
            lines.append((q[ok,0]*n[0]+q[ok,1]*n[1],q[ok,2],ti[ok]))
    # geometry: solid profile along s (take a line through the arm centre)
    yc=10.5 if side=="left" else 42.0
    ss_=np.arange(lo,hi,0.25); z=np.arange(0,30,0.25)
    # point on the arm at s: solve x*n0+yc*n1=s
    xs=(ss_-yc*n[1])/n[0]
    S=RGI((np.arange(736),np.arange(64),np.arange(64)),solid.astype(float),method="nearest",bounds_error=False,fill_value=1)
    geo=S(np.stack(np.broadcast_arrays(xs[None,:],np.full((1,1),yc),z[:,None]),-1))>0.5
    out[side]=dict(lines=lines,lo=lo,hi=hi,ss=ss_,z=z,geo=geo,bands=[(b[0],b[-1]) for b in bands])
    print(side,len(lines),"lines; groove bands s:",out[side]["bands"])
np.save("groove_proj.npy",out,allow_pickle=True)

# ===================== main3d.py =====================
import os,sys,json,numpy as np, pyvista as pv
from ittime import seed_time
from matplotlib.colors import LinearSegmentedColormap
CMT=LinearSegmentedColormap.from_list('s',[(0.0,'#25306F'),(0.16,'#245D9A'),(0.32,'#159CA8'),(0.48,'#28B96B'),(0.64,'#B6D52D'),(0.78,'#F0D52B'),(0.9,'#F28B24'),(1.0,'#C83B28')],N=256)
MARKS=os.environ.get("MARKS","ABC"); OUT=os.environ.get("OUT","main3d.png")
pv.OFF_SCREEN=True
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
XN,YN,ZN=736,64,64; DX=1.2/YN; ZF=15
liquid=(phi>=0.5)&~solid
g=pv.ImageData(dimensions=(XN,YN,ZN),spacing=(DX,)*3,origin=(0.5*DX,0.5*DX,(0.5-ZF)*DX))
fl=lambda a:a.ravel(order="F").astype(np.float32)
g["phi"]=fl(np.where(solid,1.0,phi)); g["solid"]=fl(solid)
g["u"]=np.stack([fl(np.where(liquid,u[k],0)) for k in range(3)],1); g["speed"]=np.linalg.norm(g["u"],axis=1)
j,k=np.meshgrid(np.arange(3,YN-2,7),np.arange(ZF-2,ZN,4),indexing="ij"); pts=[]
for xs in (48,290):
    ok=liquid[xs-1,j,k]; pts.append(np.column_stack([np.full(ok.sum(),(xs-0.5)*DX),(j[ok]+0.5)*DX,(k[ok]+0.5-ZF)*DX]))
gr=np.argwhere(liquid[:,:,:ZF-1]&((np.arange(XN)[:,None,None]>60)&(np.arange(XN)[:,None,None]<520)))
cell=gr[np.random.default_rng(0).choice(len(gr),150,replace=False)]; pts.append((cell+0.5)*DX-[0,0,ZF*DX])
st=g.streamlines_from_source(pv.PolyData(np.vstack(pts)),vectors="u",max_length=16,max_steps=40000,integration_direction="both")
st["t_ms"]=seed_time(st,1000.0); TM=500.0; json.dump(dict(tmax=TM),open("main3d_clim.json","w")); print("tmax ms",TM,"max",st["t_ms"].max())
# cut plane A-A
n=np.array([1,-1])/np.sqrt(2); P0=np.array([91.5,52.0]); s0,s1=-16,34
c=lambda s,z:[(P0[0]+s*n[0]+0.5)*DX,(P0[1]+s*n[1]+0.5)*DX,(z+0.5-ZF)*DX]
quad=pv.Quadrilateral([c(s0,0),c(s1,0),c(s1,30),c(s0,30)])
pl=pv.Plotter(off_screen=True,window_size=(2200,560))
pl.add_mesh(g.contour([0.5],scalars="solid"),color="#8c8c8c",smooth_shading=True)
pl.add_mesh(g.contour([0.5],scalars="phi"),color="#7fb2e5",opacity=0.22,smooth_shading=True)
pl.add_mesh(st.tube(radius=0.009),scalars="t_ms",cmap=CMT,clim=(0,TM),show_scalar_bar=False)
if "A" in MARKS: pl.add_mesh(quad,color="red",opacity=0.55); pl.add_mesh(quad.extract_feature_edges(boundary_edges=True),color="red",line_width=4)
if "B" in MARKS: xm=(105+0.5)*DX
if "B" in MARKS: quadB=pv.Quadrilateral([[xm,0,-0.27],[xm,1.2,-0.27],[xm,1.2,0.32],[xm,0,0.32]])
if "B" in MARKS: pl.add_mesh(quadB,color="magenta",opacity=0.45); pl.add_mesh(quadB.extract_feature_edges(boundary_edges=True),color="magenta",line_width=4)
if "B" in MARKS: pl.add_point_labels([[xm,1.25,0.36]],["B-B"],font_size=28,text_color="magenta",shape=None,show_points=False,always_visible=True)
if "C" in MARKS: bx=pv.Box(bounds=((40+0.5)*DX,(135+0.5)*DX,0,1.2,-0.21,0.33)).extract_feature_edges()
if "C" in MARKS: pl.add_mesh(bx,color="#000080",line_width=3)
if "C" in MARKS: pl.add_point_labels([[(135+0.5)*DX,1.25,0.40]],["C"],font_size=28,text_color="#000080",shape=None,show_points=False,always_visible=True)
if "D" in MARKS:
    import numpy as _np; _d=_np.load("sectionD.npz"); (x0,y0),(x1,y1)=_d["p0"],_d["p1"]
    P=lambda x,y,z:[(x+0.5)*DX,(y+0.5)*DX,(z+0.5-ZF)*DX]
    quadD=pv.Quadrilateral([P(x0,y0,0),P(x1,y1,0),P(x1,y1,30),P(x0,y0,30)])
    pl.add_mesh(quadD,color="#800080",opacity=0.6); pl.add_mesh(quadD.extract_feature_edges(boundary_edges=True),color="#800080",line_width=4)
    pl.add_point_labels([P(x1,y1,34)],["D-D"],font_size=28,text_color="#800080",shape=None,show_points=False,always_visible=True)
if "A" in MARKS: pl.add_point_labels([c(s1,32)],["A-A"],font_size=28,text_color="red",shape=None,show_points=False,always_visible=True)
pl.camera_position=[(6.9,-20.0,22.0),(6.9,0.6,0.05),(0,0,1)]; pl.camera.parallel_projection=True; pl.camera.parallel_scale=1.9
pl.background_color="white"; pl.screenshot(OUT); print("ok")

# ===================== zoom3d_big.py =====================
import json,numpy as np, pyvista as pv
from ittime import seed_time
from matplotlib.colors import LinearSegmentedColormap
CMT=LinearSegmentedColormap.from_list('s',[(0.0,'#25306F'),(0.16,'#245D9A'),(0.32,'#159CA8'),(0.48,'#28B96B'),(0.64,'#B6D52D'),(0.78,'#F0D52B'),(0.9,'#F28B24'),(1.0,'#C83B28')],N=256)
pv.OFF_SCREEN=True
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
X0,X1=40,135; YN,ZN=64,44; DX=1.2/64; ZF=15
sl=slice(X0,X1); ph=phi[sl,:,:ZN]; so=solid[sl,:,:ZN]; uu=u[:,sl,:,:ZN]
liq=(ph>=0.5)&~so; NX=X1-X0
g=pv.ImageData(dimensions=(NX,YN,ZN),spacing=(DX,)*3,origin=((X0+0.5)*DX,0.5*DX,(0.5-ZF)*DX))
fl=lambda a:a.ravel(order="F").astype(np.float32)
g["phi"]=fl(np.where(so,1.0,ph)); g["solid"]=fl(so)
g["u"]=np.stack([fl(np.where(liq,uu[k],0)) for k in range(3)],1); g["speed"]=np.linalg.norm(g["u"],axis=1)
rng=np.random.default_rng(1)
# seeds: plane upstream of groove 1 + cells inside the grooves
j,k=np.meshgrid(np.arange(2,YN-1,3),np.arange(ZF,ZN,2),indexing="ij"); ok=liq[5,j,k]
p1=np.column_stack([np.full(ok.sum(),(X0+5.5)*DX),(j[ok]+0.5)*DX,(k[ok]+0.5-ZF)*DX])
gc=np.argwhere(liq[:,:,:ZF-1]); gc=gc[rng.choice(len(gc),500,replace=False)]
p2=(gc+[X0,0,0]+0.5)*DX-[0,0,ZF*DX]
st=g.streamlines_from_source(pv.PolyData(np.vstack([p1,p2])),vectors="u",max_length=6,max_steps=40000,integration_direction="both")
st["t_ms"]=seed_time(st,1000.0); TM=500.0; json.dump(dict(tmax=TM),open("zoom3d_clim.json","w")); print("tmax ms",TM,"max",st["t_ms"].max())
pl=pv.Plotter(off_screen=True,window_size=(3200,2200))
pl.add_mesh(g.contour([0.5],scalars="solid"),color="#8c8c8c",smooth_shading=True)
pl.add_mesh(g.contour([0.5],scalars="phi"),color="#7fb2e5",opacity=0.15,smooth_shading=True)
pl.add_mesh(st.tube(radius=0.0035),scalars="t_ms",cmap=CMT,clim=(0,TM),show_scalar_bar=False)
pl.camera_position=[(0.6,-1.5,1.6),(1.7,0.6,-0.08),(0,0,1)]
pl.background_color="white"; pl.screenshot("zoom3d_big.png"); print("ok",st.n_points)

# ===================== compose_plot1.py =====================
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from PIL import Image
from scipy.interpolate import RegularGridInterpolator as RGI
from matplotlib.patches import FancyArrowPatch
ALLT=[]
plt.rcParams.update({"font.size":7}); T=7.5; DX=1.2/64; ZF=15
N1=None
from matplotlib.colors import LinearSegmentedColormap, Normalize
SALIBA_STOPS=[(0.0,"#25306F"),(0.16,"#245D9A"),(0.32,"#159CA8"),(0.48,"#28B96B"),(0.64,"#B6D52D"),(0.78,"#F0D52B"),(0.9,"#F28B24"),(1.0,"#C83B28")]
CMT=LinearSegmentedColormap.from_list("saliba_fig4",SALIBA_STOPS,N=256)
import sys; N1=Normalize(0,float(sys.argv[1]) if len(sys.argv)>1 else 500.0)
Wc,Hc=16.0,17.4
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
def frame(a,col):
    for s in a.spines.values(): s.set_edgecolor(col); s.set_linewidth(1.5)
def stream(a,x,z,U,W,ph,so,dens):
    a.pcolormesh(x,z,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
    sp=a.streamplot(x,z,np.nan_to_num(U),np.nan_to_num(W),density=dens,color="k",linewidth=0.4,arrowsize=0.4,broken_streamlines=False)
    # colour by integration time along each in-plane streamline (ds/|u|, counted from its upstream end), as Saliba et al.
    lines=[np.asarray(l) for l in sp.lines.get_segments()]; sp.lines.remove()
    spd=RGI((z,x),np.nan_to_num(np.hypot(U,W),nan=0.0),bounds_error=False,fill_value=0.0)
    S=[];T_=[]
    for l in lines:
        if len(l)<2: continue
        sg=np.stack([l[:-1],l[1:]],1); m=sg.mean(1); dt=np.linalg.norm(sg[:,1]-sg[:,0],axis=1)/np.maximum(spd(m[:,::-1]),1e-3)*1000.0
        S.append(sg); T_.append(np.cumsum(dt)-0.5*dt)
    segs=np.concatenate(S); t=np.concatenate(T_); mid=segs.mean(1)
    a.add_collection(LineCollection(segs,array=t,cmap=CMT,norm=N1,linewidths=0.4))
    from scipy.spatial import cKDTree; tr=cKDTree(mid)
    for p in a.patches:
        if isinstance(p,FancyArrowPatch):
            v=p.get_path().vertices.mean(0); c=CMT(N1(t[tr.query(v)[1]])); p.set_color(c)
    ALLT.append(t)
    phm=np.where(so,np.nan,ph); a.contour(x,z,phm,[0.5],colors="k",linewidths=0.8); a.set_aspect("equal")
    # where gas sits directly on the solid floor, the interface runs along the floor
    gx=[];gz=[]
    for i in range(len(x)):
        col=so[:,i]
        if not col.any() or col.all(): continue
        k=np.where(col)[0].max()
        if k+1<len(z) and ph[k+1,i]<0.5: gx.append(i); gz.append(0.5*(z[k]+z[k+1]))
    if gx:
        dx=0.5*(x[1]-x[0]); runs=np.split(np.arange(len(gx)),np.where(np.diff(gx)>1)[0]+1)
        for r in runs: a.plot([x[gx[r[0]]]-dx,x[gx[r[-1]]]+dx],[gz[r[0]],gz[r[-1]]],"k",lw=0.8)
# row 1 overview
im=np.array(Image.open("main3d_AD.png").convert("RGB")); top=im[150:375,60:2130]; bar=im[440:540,640:1480]
th=16*top.shape[0]/top.shape[1]
a0=fig.add_axes(R(0,Hc-th-0.05,16,th)); a0.imshow(top); a0.axis("off")
ab=fig.add_axes(R(4.0,Hc-th-0.55,8.0,0.2))
from matplotlib.colors import LinearSegmentedColormap as _L, Normalize as _N
_C=_L.from_list("s",[(0.0,"#25306F"),(0.16,"#245D9A"),(0.32,"#159CA8"),(0.48,"#28B96B"),(0.64,"#B6D52D"),(0.78,"#F0D52B"),(0.9,"#F28B24"),(1.0,"#C83B28")],N=256)
_cb=fig.colorbar(ScalarMappable(_N(0,500),_C),cax=ab,orientation="horizontal",extend="max"); _cb.set_label("integration time along the streamline (ms)",fontsize=6.5); _cb.ax.tick_params(labelsize=6)
# row 2 left: A-A
d=np.load("section.npz"); s,z,U,W,ph,so=(d[k] for k in ("s","z","U","W","ph","so")); k=s<=0.62
a=fig.add_axes(R(1.2,9.0,6.4,4.0)); stream(a,s[k],z,U[:,k],W[:,k],ph[:,k],so[:,k],(3.5,2.2)); a.set_xlim(s[k][0],s[k][-1])
a.set_xlabel("horiz. distance along plane A-A (mm)"); a.set_ylabel("z above channel floor (mm)")
a.set_title("Plane A-A normal to groove longitudinal\ndirection: first 2 grooves of sequence 1",fontsize=T)
for t,px in (("groove 1",0.0),("groove 2",0.40)): a.text(px,-0.25,t,ha="center",fontsize=6.5)
frame(a,"red")
# row 2 right: D-D along left-arm groove 1
d=np.load("sectionD.npz"); x,z,U,W,ph,so=(d[k] for k in ("d","z","U","W","ph","so"))
b=fig.add_axes(R(9.0,9.0,6.4,4.0)); stream(b,x,z,U,W,ph,so,(2.8,2.8)); b.set_xlim(x[0],x[-1])
b.set_xlabel("horiz. distance along groove 1, from apex to side wall (mm)")
b.set_title("Plane D-D along the longitudinal axis of groove 1,\nleft-hand arm (looking downstream)",fontsize=T)
b.text(0.65,-0.25,"groove 1 floor",ha="center",fontsize=6.5); b.text(0.07,-0.1,"gas\npocket",ha="center",va="center",fontsize=6.5)
frame(b,"#800080")
c1=fig.add_axes(R(3.0,7.25,10.0,0.22)); cb=fig.colorbar(ScalarMappable(N1,CMT),cax=c1,orientation="horizontal",extend="max"); cb.set_label("integration time along the in-plane streamline on plane A-A / D-D (ms)",fontsize=7)
# row 3: views along the grooves, left and right arm
G=np.load("groove_proj.npy",allow_pickle=True).item()
N2=Normalize(0,500.0)
for j,side in enumerate(("right","left")):   # data "right" = y > apex = left-hand side looking downstream
    g=G[side]; s0=g["bands"][0][0]
    e=fig.add_axes(R(1.2+j*7.8,2.6,6.6,2.6))
    e.pcolormesh((g["ss"]-s0)*DX,(g["z"]+0.5-ZF)*DX,np.where(g["geo"],1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
    segs=[];cols=[]
    for ss,zz,sp in g["lines"]:
        p=np.column_stack([(ss-s0)*DX,(zz+0.5-ZF)*DX]); segs+=list(np.stack([p[:-1],p[1:]],1)); cols+=list(0.5*(sp[:-1]+sp[1:]))
    o=np.argsort(cols); e.add_collection(LineCollection(np.array(segs)[o],array=np.array(cols)[o],cmap=CMT,norm=N2,linewidths=0.3,alpha=0.8))
    e.set_xlim(-0.2,0.8); e.set_ylim(-0.27,0.12); e.set_aspect("equal")
    e.set_xlabel("horiz. distance normal to the grooves (mm)")
    if j==0: e.set_ylabel("z above channel floor (mm)")
    e.set_title(("left-hand" if side=="right" else "right-hand")+" arm (looking downstream):\nview along the groove longitudinal axis, outward direction",fontsize=T)
    for t,px in (("groove 1",0.1),("groove 2",0.5)): e.text(px,-0.255,t,ha="center",va="bottom",fontsize=6.5)
c2=fig.add_axes(R(3.0,1.05,10.0,0.22)); cb=fig.colorbar(ScalarMappable(N2,CMT),cax=c2,orientation="horizontal",extend="max"); cb.set_label("integration time along the streamline (ms)",fontsize=7)
fig.canvas.draw()
ra=np.ptp(a.get_xlim())/np.ptp(a.get_ylim()); rb=np.ptp(b.get_xlim())/np.ptp(b.get_ylim())
h=min(6.0/ra,7.3/rb); y0=9.0+(4.0-h)/2
a.set_position(R(1.2,y0,h*ra,h)); b.set_position(R(15.9-h*rb,y0,h*rb,h))
fig.savefig("plot1.png",dpi=300); T_=np.concatenate(ALLT); print("ok, in-plane t pct",np.percentile(T_,[50,75,90,95,99]).round(0))

# ===================== compose_plot2.py =====================
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
plt.rcParams.update({"font.size":7.5})
im=np.array(Image.open("main3d_C.png").convert("RGB")); top=im[150:375,60:2130]; bar=im[440:540,640:1480]
z=np.array(Image.open("zoom3d_big.png").convert("RGB"))
m=(z<250).any(2); r=np.where(m.any(1))[0]; c=np.where(m.any(0))[0]; z=z[max(r[0]-20,0):r[-1]+20,max(c[0]-20,0):c[-1]+20]
Wc=16.0; th=16*top.shape[0]/top.shape[1]
Hc=13.02; ih=Hc-th-1.45-0.75-0.15; iw=ih*z.shape[1]/z.shape[0]   # page size in Word: 16 x 13.02 cm
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
a0=fig.add_axes(R(0,Hc-th-0.05,16,th)); a0.imshow(top); a0.axis("off")
ab=fig.add_axes(R(4.0,Hc-th-0.55,8.0,0.2))
from matplotlib.colors import LinearSegmentedColormap as _L, Normalize as _N
_C=_L.from_list("s",[(0.0,"#25306F"),(0.16,"#245D9A"),(0.32,"#159CA8"),(0.48,"#28B96B"),(0.64,"#B6D52D"),(0.78,"#F0D52B"),(0.9,"#F28B24"),(1.0,"#C83B28")],N=256)
_cb=fig.colorbar(ScalarMappable(_N(0,500),_C),cax=ab,orientation="horizontal",extend="max"); _cb.set_label("integration time along the streamline (ms)",fontsize=6.5); _cb.ax.tick_params(labelsize=6)
a=fig.add_axes(R((Wc-iw)/2,0.15,iw,ih)); a.imshow(z); a.set_xticks([]); a.set_yticks([])
for s in a.spines.values(): s.set_edgecolor("#000080"); s.set_linewidth(1.5)
a.set_title("Detail C: 3D streamlines over grooves 1 and 2 of groove sequence 1 (x = 0.8 to 2.5 mm)",fontsize=8)
fig.savefig("plot2.png",dpi=300); print("ok",round(Hc,1))

# run order: probe.py; section.py; sectionD.py; groove_proj.py; MARKS=AD OUT=main3d_AD.png main3d.py; MARKS=C OUT=main3d_C.png main3d.py; zoom3d_big.py; compose_plot1.py 7000; compose_plot2.py
