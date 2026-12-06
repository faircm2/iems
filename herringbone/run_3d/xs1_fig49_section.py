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
