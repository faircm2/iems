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
pl=pv.Plotter(off_screen=True,window_size=(3200,2200))
pl.add_mesh(g.contour([0.5],scalars="solid"),color="#8c8c8c",smooth_shading=True)
pl.add_mesh(g.contour([0.5],scalars="phi"),color="#7fb2e5",opacity=0.15,smooth_shading=True)
pl.add_mesh(st.tube(radius=0.0035),scalars="speed",cmap="turbo",clim=(0,170),show_scalar_bar=False)
pl.camera_position=[(0.6,-1.5,1.6),(1.7,0.6,-0.08),(0,0,1)]
pl.background_color="white"; pl.screenshot("zoom3d_big.png"); print("ok",st.n_points)
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
plt.rcParams.update({"font.size":8})
im=np.array(Image.open("zoom3d_big.png").convert("RGB"))
m=(im<250).any(2); r=np.where(m.any(1))[0]; c=np.where(m.any(0))[0]
im=im[max(r[0]-20,0):r[-1]+20,max(c[0]-20,0):c[-1]+20]
Wc=16.0; iw=15.0; ih=iw*im.shape[0]/im.shape[1]; Hc=ih+2.8
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
a=fig.add_axes(R(0.5,2.1,iw,ih)); a.imshow(im); a.set_xticks([]); a.set_yticks([])
for s in a.spines.values(): s.set_edgecolor("#000080"); s.set_linewidth(1.5)
a.set_title("Detail C: 3D streamlines over grooves 1 and 2 of groove sequence 1 (x = 0.8 to 2.5 mm)",fontsize=8.5)
cax=fig.add_axes(R(4.0,1.25,8.0,0.25)); cb=fig.colorbar(ScalarMappable(Normalize(0,170),"turbo"),cax=cax,orientation="horizontal")
cb.set_label(r"speed $|\mathbf{u}|$ (mm/s)",fontsize=8)
fig.savefig("detailC_large.png",dpi=300); print("ok",round(Hc,1))
