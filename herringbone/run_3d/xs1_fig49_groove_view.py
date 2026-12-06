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
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
plt.rcParams.update({"font.size":7})
D=np.load("groove_proj.npy",allow_pickle=True).item(); DX=1.2/64; ZF=15
NORM=LogNorm(1,170); Wc,Hc=16.0,6.8
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
for k,side in enumerate(("left","right")):
    d=D[side]; s0=d["bands"][0][0]
    a=fig.add_axes(R(1.2+k*7.6,2.6,6.6,3.4))
    a.pcolormesh((d["ss"]-s0)*DX,(d["z"]+0.5-ZF)*DX,np.where(d["geo"],1,np.nan),cmap="Greys",vmin=0,vmax=2.2,shading="nearest")
    segs=[];cols=[]
    for s,z,sp in d["lines"]:
        p=np.column_stack([(s-s0)*DX,(z+0.5-ZF)*DX]); segs+=list(np.stack([p[:-1],p[1:]],1)); cols+=list(0.5*(sp[:-1]+sp[1:]))
    a.add_collection(LineCollection(segs,array=np.array(cols),cmap="turbo",norm=NORM,linewidths=0.3,alpha=0.7))
    a.set_xlim(-0.2,0.8); a.set_ylim(-0.27,0.12); a.set_aspect("equal")
    a.set_xlabel("horiz. distance normal to the grooves (mm)")
    if k==0: a.set_ylabel("z above channel floor (mm)")
    a.set_title(f"{side} arm of the herringbone: view along the grooves",fontsize=7.5)
    for t,px in (("groove 1",0.1),("groove 2",0.5)): a.text(px,-0.255,t,ha="center",va="bottom",fontsize=6.5)
cax=fig.add_axes(R(3.0,1.05,10.0,0.25)); cb=fig.colorbar(ScalarMappable(NORM,"turbo"),cax=cax,orientation="horizontal")
cb.set_label(r"speed $|\mathbf{u}|$ along the 3D streamline (mm/s)",fontsize=7)
fig.savefig("groove_proj.png",dpi=300); print("ok")
