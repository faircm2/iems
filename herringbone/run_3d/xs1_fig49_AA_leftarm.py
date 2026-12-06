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
    P=st.points; L=st.lines; sp=st["speed"]
    lines=[]; i=0
    while i<len(L):
        m=L[i]; idx=L[i+1:i+1+m]; i+=1+m
        q=P[idx]; ok=ysel(q[:,1])
        if ok.sum()>5: lines.append((q[ok,0]*n[0]+q[ok,1]*n[1],q[ok,2],sp[idx][ok]))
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
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from PIL import Image
plt.rcParams.update({"font.size":7}); T=7.5; DX=1.2/64; ZF=15
Wc,Hc=16.0,11.0
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
def frame(a,col):
    for s in a.spines.values(): s.set_edgecolor(col); s.set_linewidth(1.5)
im=np.array(Image.open("main3d_A.png").convert("RGB")); top=im[150:375,60:2130]; bar=im[440:540,640:1480]
th=16*top.shape[0]/top.shape[1]
a0=fig.add_axes(R(0,Hc-th-0.05,16,th)); a0.imshow(top); a0.axis("off")
bw=6.0; bh=bw*bar.shape[0]/bar.shape[1]; ab=fig.add_axes(R(5.0,Hc-th-0.25-bh,bw,bh)); ab.imshow(bar); ab.axis("off")
# ---- left: plane A-A
N1=LogNorm(0.3,60)
d=np.load("section.npz"); s,z,U,W,ph,so=(d[k] for k in ("s","z","U","W","ph","so")); k=s<=0.62; s=s[k]; U,W,ph,so=U[:,k],W[:,k],ph[:,k],so[:,k]
a=fig.add_axes(R(1.2,3.0,6.4,4.0))
a.pcolormesh(s,z,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
a.streamplot(s,z,np.nan_to_num(U),np.nan_to_num(W),density=(3.5,2.2),color=np.nan_to_num(np.hypot(U,W),nan=1e-3)+1e-3,cmap="turbo",norm=N1,linewidth=0.4,arrowsize=0.4,broken_streamlines=False)
a.contour(s,z,ph,[0.5],colors="k",linewidths=0.8); a.set_aspect("equal"); a.set_xlim(s[0],s[-1])
a.set_xlabel("horiz. distance along plane A-A (mm)"); a.set_ylabel("z above channel floor (mm)")
a.set_title("Plane A-A normal to groove longitudinal\ndirection: first 2 grooves of sequence 1",fontsize=T)
for t,px in (("groove 1",0.0),("groove 2",0.40)): a.text(px,-0.25,t,ha="center",fontsize=6.5)
frame(a,"red")
c1=fig.add_axes(R(1.6,1.3,5.6,0.22)); cb=fig.colorbar(ScalarMappable(N1,"turbo"),cax=c1,orientation="horizontal"); cb.set_label(r"$\mathbf{u}$ on plane A-A (mm/s)",fontsize=7)
# ---- right: integral along the left-arm grooves
N2=LogNorm(1,170)
D=np.load("groove_proj.npy",allow_pickle=True).item()["left"]; s0=D["bands"][0][0]
b=fig.add_axes(R(8.9,3.0,6.9,4.0))
b.pcolormesh((D["ss"]-s0)*DX,(D["z"]+0.5-ZF)*DX,np.where(D["geo"],1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
segs=[];cols=[]
for ss,zz,sp in D["lines"]:
    p=np.column_stack([(ss-s0)*DX,(zz+0.5-ZF)*DX]); segs+=list(np.stack([p[:-1],p[1:]],1)); cols+=list(0.5*(sp[:-1]+sp[1:]))
b.add_collection(LineCollection(segs,array=np.array(cols),cmap="turbo",norm=N2,linewidths=0.3,alpha=0.7))
b.set_xlim(-0.2,0.8); b.set_ylim(-0.27,0.12); b.set_aspect("equal")
b.set_xlabel("horiz. distance normal to the grooves (mm)")
b.set_title("Left arm of the herringbone: 3D streamlines\nin grooves 1 and 2, viewed along the grooves",fontsize=T)
for t,px in (("groove 1",0.1),("groove 2",0.5)): b.text(px,-0.255,t,ha="center",va="bottom",fontsize=6.5)
c2=fig.add_axes(R(9.5,1.3,5.6,0.22)); cb=fig.colorbar(ScalarMappable(N2,"turbo"),cax=c2,orientation="horizontal"); cb.set_label(r"speed $|\mathbf{u}|$ along the 3D streamline (mm/s)",fontsize=7)
fig.canvas.draw()
pa=a.get_position(); pb=b.get_position()
b.set_position([pb.x0,pa.y0+(pa.height-pb.height)/2,pb.width,pb.height])
fig.savefig("figure49_final.png",dpi=300); print("ok")
