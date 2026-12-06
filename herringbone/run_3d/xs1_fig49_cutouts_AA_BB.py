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
import os,sys,numpy as np, pyvista as pv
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
pl.add_mesh(quad,color="red",opacity=0.55); pl.add_mesh(quad.extract_feature_edges(boundary_edges=True),color="red",line_width=4)
xm=(156+0.5)*DX
quadB=pv.Quadrilateral([[xm,0,-0.27],[xm,1.2,-0.27],[xm,1.2,0.32],[xm,0,0.32]])
pl.add_mesh(quadB,color="magenta",opacity=0.45); pl.add_mesh(quadB.extract_feature_edges(boundary_edges=True),color="magenta",line_width=4)
pl.add_point_labels([[xm,1.25,0.36]],["B-B"],font_size=28,text_color="magenta",shape=None,show_points=False,always_visible=True)
pl.add_point_labels([c(s1,32)],["A-A"],font_size=28,text_color="red",shape=None,show_points=False,always_visible=True)
pl.camera_position=[(6.9,-20.0,22.0),(6.9,0.6,0.05),(0,0,1)]; pl.camera.parallel_projection=True; pl.camera.parallel_scale=1.9
pl.background_color="white"; pl.screenshot("main3d.png"); print("ok")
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
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
plt.rcParams.update({"font.size":8})
NORM=LogNorm(0.3,60); CM="turbo"
im=np.array(Image.open("main3d.png").convert("RGB")); top=im[150:375,60:2130]; bar=im[440:540,640:1480]
Wc,Hc=16.0,20.4
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
th=16*top.shape[0]/top.shape[1]
a0=fig.add_axes(R(0,Hc-th-0.05,16,th)); a0.imshow(top); a0.axis("off")
bw=6.0; bh=bw*bar.shape[0]/bar.shape[1]
ab=fig.add_axes(R(5.0,Hc-th-0.25-bh,bw,bh)); ab.imshow(bar); ab.axis("off")
def frame(a,col):
    for s in a.spines.values(): s.set_edgecolor(col); s.set_linewidth(1.5)
# ---- A-A
d=np.load("section.npz"); s,z,U,W,ph,so=(d[k] for k in ("s","z","U","W","ph","so"))
k=s<=0.62; s=s[k]; U,W,ph,so=U[:,k],W[:,k],ph[:,k],so[:,k]
a=fig.add_axes(R(1.5,10.2,11.6,5.9))
a.pcolormesh(s,z,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
sp=a.streamplot(s,z,np.nan_to_num(U),np.nan_to_num(W),density=(4.5,2.5),color=np.nan_to_num(np.hypot(U,W),nan=1e-3)+1e-3,cmap=CM,norm=NORM,linewidth=0.55,arrowsize=0.5,broken_streamlines=False)
a.contour(s,z,ph,[0.5],colors="k",linewidths=1); a.set_xlim(s[0],s[-1]); a.set_aspect("equal")
a.set_xlabel("horiz. distance along plane A-A (mm)"); a.set_ylabel("z above channel floor (mm)")
a.set_title("Plane A-A normal to groove longitudinal direction: start of groove sequence 1;\nfirst 2 grooves with streamlines in plane",fontsize=8.5)
a.annotate("plateau before\nthe train",(-0.2,-0.05),fontsize=7,ha="center")
a.annotate("groove 1",(0.0,-0.24),fontsize=7,ha="center"); a.annotate("groove 2",(0.40,-0.24),fontsize=7,ha="center"); frame(a,"red")
# ---- B-B
d=np.load("sectionB.npz"); y,z,V,Wb,ph,so=(d[k] for k in ("y","z","V","W","ph","so")); x0,x1=float(d["x0"]),float(d["x1"])
zm=34; z=z[:zm]; V,Wb,ph,so=V[:zm],Wb[:zm],ph[:zm],so[:zm]
V=np.where(ph>=0.5,V,np.nan); Wb=np.where(ph>=0.5,Wb,np.nan)
b=fig.add_axes(R(1.5,1.35,11.6,5.7))
b.pcolormesh(y,z,np.where(so,1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
b.streamplot(y,z,np.nan_to_num(V),np.nan_to_num(Wb),density=(4,2.2),color=np.nan_to_num(np.hypot(V,Wb),nan=1e-3)+1e-3,cmap=CM,norm=NORM,linewidth=0.5,arrowsize=0.5,broken_streamlines=False)
b.contour(y,z,ph,[0.5],colors="k",linewidths=1)
b.axhline(0,color="0.3",ls="--",lw=0.8); b.text(0.6,-0.11,"groove layer",ha="center",fontsize=7,color="0.2",
    bbox=dict(fc="white",ec="none",alpha=0.7,pad=1))
b.set_xlim(0,1.2); b.set_ylim(z[0],z[-1]); b.set_aspect("equal")
b.set_xlabel("y across the channel (mm)"); b.set_ylabel("z above channel floor (mm)")
b.set_title("Plane B-B normal to channel axis: in-plane streamlines, averaged along\ngroove sequence 1 (x = %.1f to %.1f mm)"%(x0,x1),fontsize=8.5); frame(b,"magenta")
cax=fig.add_axes(R(13.6,3.4,0.3,11.0)); cb=fig.colorbar(sp.lines,cax=cax); cb.set_label(r"$\mathbf{u}$ in plane A-A / B-B (mm/s)",fontsize=7.5)
fig.savefig("figure49_with_cutouts.png",dpi=300); print("ok")
