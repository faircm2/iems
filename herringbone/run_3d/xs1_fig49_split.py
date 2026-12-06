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
import numpy as np
f=np.load("field.npz"); u=f["u"].astype(float); phi=f["phi"].astype(float); solid=f["solid"]
DX=1.2/64; ZF=15; X0,X1=53,260
liq=(phi>=0.5)&~solid; sl=slice(X0,X1+1)
with np.errstate(all="ignore"):
    V=np.nanmean(np.where(liq[sl],u[1,sl],np.nan),0).T; W=np.nanmean(np.where(liq[sl],u[2,sl],np.nan),0).T
ph=phi[sl].mean(0).T; so=solid[sl].all(0).T          # solid only where solid along the whole sequence
y=(np.arange(64)+0.5)*DX; z=(np.arange(64)+0.5-ZF)*DX
np.savez("sectionB.npz",y=y,z=z,V=V,W=W,ph=ph,so=so,x0=(X0+0.5)*DX,x1=(X1+0.5)*DX)
print("x range mm",(X0+0.5)*DX,(X1+0.5)*DX)
import os,sys,numpy as np, pyvista as pv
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
st=g.streamlines_from_source(pv.PolyData(np.vstack(pts)),vectors="u",max_length=16,max_steps=40000,integration_direction="forward")
# cut plane A-A
n=np.array([1,-1])/np.sqrt(2); P0=np.array([91.5,52.0]); s0,s1=-16,34
c=lambda s,z:[(P0[0]+s*n[0]+0.5)*DX,(P0[1]+s*n[1]+0.5)*DX,(z+0.5-ZF)*DX]
quad=pv.Quadrilateral([c(s0,0),c(s1,0),c(s1,30),c(s0,30)])
pl=pv.Plotter(off_screen=True,window_size=(2200,560))
pl.add_mesh(g.contour([0.5],scalars="solid"),color="#8c8c8c",smooth_shading=True)
pl.add_mesh(g.contour([0.5],scalars="phi"),color="#7fb2e5",opacity=0.22,smooth_shading=True)
pl.add_mesh(st.tube(radius=0.009),scalars="speed",cmap="turbo",clim=(0,170),show_scalar_bar=True,
            scalar_bar_args=dict(title="speed |u| (mm/s)",vertical=False,position_x=0.35,position_y=0.02,width=0.3,height=0.06,color="k"))
if "A" in MARKS: pl.add_mesh(quad,color="red",opacity=0.55); pl.add_mesh(quad.extract_feature_edges(boundary_edges=True),color="red",line_width=4)
if "B" in MARKS: xm=(105+0.5)*DX
if "B" in MARKS: quadB=pv.Quadrilateral([[xm,0,-0.27],[xm,1.2,-0.27],[xm,1.2,0.32],[xm,0,0.32]])
if "B" in MARKS: pl.add_mesh(quadB,color="magenta",opacity=0.45); pl.add_mesh(quadB.extract_feature_edges(boundary_edges=True),color="magenta",line_width=4)
if "B" in MARKS: pl.add_point_labels([[xm,1.25,0.36]],["B-B"],font_size=28,text_color="magenta",shape=None,show_points=False,always_visible=True)
if "C" in MARKS: bx=pv.Box(bounds=((40+0.5)*DX,(135+0.5)*DX,0,1.2,-0.21,0.33)).extract_feature_edges()
if "C" in MARKS: pl.add_mesh(bx,color="#000080",line_width=3)
if "C" in MARKS: pl.add_point_labels([[(135+0.5)*DX,1.25,0.40]],["C"],font_size=28,text_color="#000080",shape=None,show_points=False,always_visible=True)
if "A" in MARKS: pl.add_point_labels([c(s1,32)],["A-A"],font_size=28,text_color="red",shape=None,show_points=False,always_visible=True)
pl.camera_position=[(6.9,-20.0,22.0),(6.9,0.6,0.05),(0,0,1)]; pl.camera.parallel_projection=True; pl.camera.parallel_scale=1.9
pl.background_color="white"; pl.screenshot(OUT); print("ok")
import numpy as np, pyvista as pv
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
pl=pv.Plotter(off_screen=True,window_size=(1600,1100))
pl.add_mesh(g.contour([0.5],scalars="solid"),color="#8c8c8c",smooth_shading=True)
pl.add_mesh(g.contour([0.5],scalars="phi"),color="#7fb2e5",opacity=0.15,smooth_shading=True)
pl.add_mesh(st.tube(radius=0.004),scalars="speed",cmap="turbo",clim=(0,170),show_scalar_bar=False)
pl.camera_position=[(0.6,-1.5,1.6),(1.7,0.6,-0.08),(0,0,1)]
pl.background_color="white"; pl.screenshot("zoom3d.png"); print("ok",st.n_points)
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from PIL import Image
plt.rcParams.update({"font.size":7})
NORM=LogNorm(0.3,60); CM="turbo"; T=7.5; Wc,Hc=16.0,10.4
f=np.load("field.npz"); uu=f["u"].astype(float); pp=f["phi"].astype(float); ss=f["solid"]; DX=1.2/64; ZF=15; zm=34
def frame(a,col):
    for s in a.spines.values(): s.set_edgecolor(col); s.set_linewidth(1.5)
def sl(a,x,y,U,W,ph,so,dens):
    a.pcolormesh(x,y,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
    a.streamplot(x,y,np.nan_to_num(U),np.nan_to_num(W),density=dens,color=np.nan_to_num(np.hypot(U,W),nan=1e-3)+1e-3,cmap=CM,norm=NORM,linewidth=0.4,arrowsize=0.4,broken_streamlines=False)
    a.contour(x,y,ph,[0.5],colors="k",linewidths=0.8); a.set_aspect("equal")
def base(overview,label):
    im=np.array(Image.open(overview).convert("RGB")); top=im[150:375,60:2130]; bar=im[440:540,640:1480]
    fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
    th=16*top.shape[0]/top.shape[1]
    a0=fig.add_axes(R(0,Hc-th-0.05,16,th)); a0.imshow(top); a0.axis("off")
    bw=6.0; bh=bw*bar.shape[0]/bar.shape[1]; ab=fig.add_axes(R(5.0,Hc-th-0.25-bh,bw,bh)); ab.imshow(bar); ab.axis("off")
    cax=fig.add_axes(R(3.0,1.15,10.0,0.3)); cb=fig.colorbar(ScalarMappable(NORM,CM),cax=cax,orientation="horizontal")
    cb.set_label(label,fontsize=7)
    return fig,R
YA,HA=2.75,4.6
# ---------- plot 1: A-A + Detail C
fig,R=base("main3d_AC.png",r"$\mathbf{u}$ on plane A-A (mm/s)")
d=np.load("section.npz"); s,z,U,W,ph,so=(d[k] for k in ("s","z","U","W","ph","so")); k=s<=0.62
a=fig.add_axes(R(1.2,YA,6.3,HA)); sl(a,s[k],z,U[:,k],W[:,k],ph[:,k],so[:,k],(3.5,2.2)); a.set_xlim(s[k][0],s[k][-1])
a.set_xlabel("horiz. distance along plane A-A (mm)"); a.set_ylabel("z above channel floor (mm)")
a.set_title("Plane A-A normal to groove longitudinal\ndirection: first 2 grooves of sequence 1",fontsize=T)
for t,(px,py) in (("groove 1",(0.0,-0.25)),("groove 2",(0.40,-0.25))): a.text(px,py,t,ha="center",fontsize=6.5)
frame(a,"red")
zim=np.array(Image.open("zoom3d.png").convert("RGB"))[30:1060,0:1600]
c=fig.add_axes(R(8.4,YA,7.4,HA)); c.imshow(zim); c.set_xticks([]); c.set_yticks([])
c.set_title("Detail C: 3D streamlines over grooves 1 and 2\n(x = 0.8 to 2.5 mm)",fontsize=T); frame(c,"#000080")
fig.canvas.draw(); pa=a.get_position(); hc=pa.height*Hc; wc=hc*zim.shape[1]/zim.shape[0]; c.set_position(R(15.8-wc,pa.y0*Hc,wc,hc))
fig.savefig("figure49a.png",dpi=300)
# ---------- plot 2: B-B slice + averaged
fig,R=base("main3d_B.png",r"$\mathbf{u}$ on plane B-B (mm/s)")
X=105; y=(np.arange(64)+0.5)*DX; zz=(np.arange(zm)+0.5-ZF)*DX
so=ss[X].T[:zm]; ph=pp[X].T[:zm]; lq=(ph>=0.5)&~so
b=fig.add_axes(R(1.2,YA,6.3,HA)); sl(b,y,zz,np.where(lq,uu[1,X].T[:zm],np.nan),np.where(lq,uu[2,X].T[:zm],np.nan),ph,so,(3,2))
b.set_xlim(0,1.2); b.set_ylim(zz[0],zz[-1]); b.set_xlabel("y across the channel (mm)"); b.set_ylabel("z above channel floor (mm)")
b.set_title("Plane B-B normal to channel axis at\nx = %.2f mm: streamlines in plane"%((X+0.5)*DX),fontsize=T); frame(b,"magenta")
d=np.load("sectionB.npz"); V,Wb,ph2,so2=d["V"][:zm],d["W"][:zm],d["ph"][:zm],d["so"][:zm]
V=np.where(ph2>=0.5,V,np.nan); Wb=np.where(ph2>=0.5,Wb,np.nan)
e=fig.add_axes(R(9.2,YA,6.3,HA)); sl(e,y,zz,V,Wb,ph2,so2,(3,2))
e.axhline(0,color="0.3",ls="--",lw=0.7); e.text(0.6,-0.12,"groove layer",ha="center",fontsize=6.5,bbox=dict(fc="white",ec="none",alpha=0.7,pad=1))
e.set_xlim(0,1.2); e.set_ylim(zz[0],zz[-1]); e.set_xlabel("y across the channel (mm)")
e.set_title("Plane B-B, streamlines of the in-plane velocity\naveraged over x = %.1f to %.1f mm: mixing vortices"%(float(d["x0"]),float(d["x1"])),fontsize=T); frame(e,"magenta")
fig.savefig("figure49b.png",dpi=300); print("ok")
