import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, ConnectionPatch
from matplotlib.lines import Line2D
from PIL import Image
D="/mnt/user-data/uploads/herringbone/run_3d/"
plt.rcParams.update({"font.size":7.5})
full=np.array(Image.open(D+"xs1_gas_3d_iter010200_full.png").convert("RGB"))
zoom=np.array(Image.open(D+"xs1_gas_3d_iter010200_zoom.png").convert("RGB"))
r0,r1,c0,c1=118,340,6,2194; F=full[r0:r1,c0:c1]
Z=zoom[95:1000,:]
# black box in the full view (zoom region), located from its dark pixels
blk=(full.max(2)<40); blk[:, :250]=False; blk[:, 600:]=False
ys,xs=np.where(blk[100:320])
ys=ys+100
bx0,bx1,by0,by1=xs.min(),xs.max(),ys.min(),ys.max()
print("box",bx0,bx1,by0,by1)
Wc=16.0; fh=Wc*F.shape[0]/F.shape[1]; Hc=8.0; zh=Hc-0.55-fh-0.5-0.1; zw=zh*Z.shape[1]/Z.shape[0]   # same size as the old collage: 16 x 8 cm
fig=plt.figure(figsize=(Wc/2.54,Hc/2.54)); R=lambda x,y,w,h:[x/Wc,y/Hc,w/Wc,h/Hc]
a=fig.add_axes(R(0,Hc-0.55-fh,Wc,fh)); a.imshow(F); a.axis("off")
a.set_title("W = 4, σ = 0.1 (run 8815366), iteration 10200: gas pockets in the grooves (full channel)",fontsize=8)
z=fig.add_axes(R(Wc-zw-0.1,0.1,zw,zh)); z.imshow(Z); z.set_xticks([]); z.set_yticks([])
for s in z.spines.values(): s.set_linewidth(1.2)
# connector lines from the box in the full view to the zoom panel
for (px,py),(qx,qy) in (((bx0,by1),(0,0)),((bx1,by1),(Z.shape[1]-1,0))):
    fig.add_artist(ConnectionPatch(xyA=(px-c0,py-r0),coordsA=a.transData,xyB=(qx,qy),coordsB=z.transData,color="k",lw=0.6,ls="--"))
h=[Patch(fc="#8c8c8c",ec="k",label="floor"),Patch(fc="#7fb2e5",ec="k",label="free surface (φ = 0.5)"),
   Patch(fc="#f7fbff",ec="k",label="enclosed gas"),Line2D([],[],marker="o",color="k",ls="",markersize=5,label="failing cell x132 y28 z15"),
   Line2D([],[],color="#1f3fbf",lw=2.5,label="flow direction"),
   Patch(fc="none",ec="k",label="zoom region (black box)")]
fig.legend(handles=h,loc="center left",bbox_to_anchor=(0.15/Wc,(0.1+zh/2)/Hc),fontsize=7.5,frameon=True)
fig.savefig("fig51.png",dpi=300); print("ok",round(Hc,2))
