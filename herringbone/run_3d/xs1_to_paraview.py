"""Write the 3-D fields of one snapshot (fields3d_iter_NNNNNN.npz: phi[736,64,64], u[3,736,64,64] in lattice units) as a ParaView file (.vti, uniform grid in mm).
Arrays on the grid points (the cell centres of the lattice): phi, solid, u (vector, mm/s, zero outside the liquid), u_lattice (raw lattice velocity, zero outside the liquid), speed, speed_yz.
Axes: x along the channel (flow and gravity), y across (0..1.2 mm), z = height above the floor line (the grooves are at z < 0).
Usage (PC, herringbone\\run_3d):  python xs1_to_paraview.py fields3d_W14long/fields3d_iter_520000.npz   ->  paraview/xs1_W14_iter520000_volume.vti   (or any other npz)
"""
import os
import sys

import numpy as np
import pyvista as pv

os.environ["TP"] = "4.9"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from herringbone_idealised import Herringbone, herringbone_mask

path = sys.argv[1]
ITER = int(path[-10:-4])
d = np.load(path)
phi, u = d["phi"].astype(np.float64), d["u"].astype(np.float64)
XN, YN, ZN = phi.shape
DX = 1.2 / YN                                                               # cell size (mm)
TAU_F, NU = 0.6, 1.0e-6
Z_FLOOR = 15
TO_MM_S = (DX * 1e-3) / ((1 / 3) * (TAU_F - 0.5) * (DX * 1e-3) ** 2 / NU) * 1000    # lattice velocity -> mm/s
solid = herringbone_mask(XN, YN, ZN, Herringbone())[1:XN + 1, 1:YN + 1, 1:ZN + 1]
liquid = (phi >= 0.5) & ~solid
grid = pv.ImageData(dimensions=(XN, YN, ZN), spacing=(DX,) * 3, origin=(0.5 * DX, 0.5 * DX, (0.5 - Z_FLOOR) * DX))
f32 = lambda a: a.ravel(order="F").astype(np.float32)
grid["phi"] = f32(np.where(solid, 1.0, phi))
grid["solid"] = f32(solid)
grid["u_lattice"] = np.stack([f32(np.where(liquid, u[k], 0.0)) for k in range(3)], axis=1)
grid["u"] = grid["u_lattice"] * np.float32(TO_MM_S)
grid["speed"] = np.linalg.norm(grid["u"], axis=1)
grid["speed_yz"] = np.hypot(grid["u"][:, 1], grid["u"][:, 2])
os.makedirs(os.path.join(HERE, "paraview"), exist_ok=True)
out = os.path.join(HERE, "paraview", f"xs1_W14_iter{ITER:06d}_volume.vti")
grid.save(out)
print(f"wrote {out}  ({os.path.getsize(out) / 1e6:.0f} MB); lattice -> mm/s factor {TO_MM_S:.1f}; grid {XN} x {YN} x {ZN}, x 0..{XN * DX:.1f} mm, y 0..1.2 mm, z {(0.5 - Z_FLOOR) * DX:.2f}..{(ZN - Z_FLOOR) * DX:.2f} mm")
