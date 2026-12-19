"""Coriolis coupling of plate bending modes: is a bending-only plate a gyroscope?

For Mindlin kinematics u = (-z theta_y, z theta_x, w), the Coriolis matrix
G = int rho u_i . (Omega x u_j) dV loses every term linear in z on
integration through the thickness.  What survives is the rotary-inertia term

    G_ij = Omega_z rho h^3/12 int (theta_y,i theta_x,j - theta_x,i theta_y,j) dA

so a rate about the plate normal couples two bending modes only through
rotary inertia, and in-plane rates not at all.  With M-normalised modes,
G_ij / Omega_z is the angular gain (Bryan factor) of the pair; ring and disk
gyroscopes built on in-plane wine-glass modes have gains near 0.4-0.8.  This
script prints the gain for the degenerate pairs of a free square plate.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import DofSet, FreeEdges  # noqa: E402
from chladni_topopt.config import MeshConfig  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402

import scipy.sparse.linalg as sla  # noqa: E402

for h in (0.2, 0.05):
    mesh = MeshConfig(lx=2.0, ly=2.0, nx=50, ny=50, thickness=h).build()
    asm = Assembler(mesh, MindlinQ4(thickness=h), DofSet.from_mesh(mesh, FreeEdges()))
    ones = np.ones(mesh.n_elem)
    E, rho = 169e9, 2330.0
    K, M = asm.stiffness(E * ones), asm.mass(rho * ones)
    vals, vecs = sla.eigsh(K, 30, M, sigma=-1e4, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    f = np.sqrt(np.maximum(vals, 0)) / 2 / np.pi
    # Nodal areas for the integral of theta products.
    area = np.full((mesh.nx + 1, mesh.ny + 1), mesh.dx * mesh.dy)
    area[[0, -1], :] *= 0.5
    area[:, [0, -1]] *= 0.5
    area = area.ravel()
    tx, ty = vecs[1::3], vecs[2::3]
    G = rho * h**3 / 12 * ((ty * area[:, None]).T @ tx - (tx * area[:, None]).T @ ty)
    print(f"h/L = {h/2:.3f}")
    for i in range(3, 29):
        if abs(f[i + 1] - f[i]) / f[i] < 1e-3:
            print(f"  pair {i+1},{i+2}: f = {f[i]:.1f} Hz, angular gain |G_ij| = {abs(G[i, i+1]):.2e}")
    print(f"  largest gain over all pairs: {np.abs(G[3:, 3:]).max():.2e}")
