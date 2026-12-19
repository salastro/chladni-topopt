"""Absolute harvester coupling of saved designs against a solid, unperforated panel.

The optimiser reports ``c / c0`` against its perforated starting plate.  This
script puts every design on one scale: ``c = Q^2 / lambda`` for the
mass-normalised fundamental mode, with the same centre patch, for

* the solid clamped panel (no holes),
* the perforated starting plate and the optimised design of each run.

It also reports how much of each mode's kinetic energy sits in holes (ersatz
material), to catch motion that hides in a void, the inverse participation
ratio over the plate, and the effective modal mass for base excitation,
``(phi^T M r)^2`` with ``r`` a unit transverse motion of the frame, as a
fraction of the solid panel's mass: holes remove mass, and a lighter mode is
driven less hard by the frame's vibration.

It also cuts each design crisp at its zero contour (``xbar >= 0.5``, the
level set's own boundary) and recomputes everything.  A design whose crisp
values differ much from its smooth ones relies on intermediate density, a
soft grey hinge the cut plate does not have.

    python tools/field6/harvester_baseline.py results/field6_harvester_r1.0_quick ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import ClampedEdges, DofSet  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402
from chladni_topopt.field6 import HarvesterFormulation, SolidMeasures  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.mesh import StructuredQuadMesh  # noqa: E402
from chladni_topopt.usm import PatchGroup  # noqa: E402

E, RHO, NU = 70e9, 2700.0, 0.33
PATCH = (1.2 - 0.3, 1.0 - 0.25, 1.2 + 0.3, 1.0 + 0.25)


def analyse(mesh, xbar, n_modes=6):
    dofs = DofSet.from_mesh(mesh, ClampedEdges())
    asm = Assembler(mesh, MindlinQ4(thickness=0.2, poisson=NU), dofs)
    mat = SolidVoidErsatz(e=E, rho=RHO)
    K, M = asm.stiffness(mat.youngs(xbar)), asm.mass(mat.density(xbar))
    vals, vecs = sla.eigsh(K, n_modes, M, sigma=0.0, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    full = np.zeros((mesh.n_dof, n_modes))
    full[dofs.free] = vecs
    f = HarvesterFormulation(mesh=mesh, patch=PatchGroup("H", (PATCH,), (1.0,)))
    solid = SolidMeasures(mesh)
    rows = []
    # Kinetic energy share in holes: element-wise phi^T m_e phi weighted by density.
    hole = xbar < 0.5
    r = np.zeros(mesh.n_dof)
    r[0::3] = 1.0
    Mr = M @ r[dofs.free]
    solid_mass = RHO * 0.2 * mesh.lx * mesh.ly
    for q in range(n_modes):
        phi = full[:, q]
        Q, _, u, _ = f.charge(phi)
        ke = asm.element_quadratic(phi, phi, "m") * mat.density(xbar)
        rows.append(dict(
            freq_hz=float(np.sqrt(vals[q]) / 2 / np.pi),
            coupling=float(Q * Q / vals[q]),
            patch_u=float(u),
            ke_in_holes=float(ke[hole].sum() / ke.sum()),
            ipr=float(solid.ipr(phi, xbar)[0]),
            eff_mass=float((vecs[:, q] @ Mr) ** 2 / solid_mass),
        ))
    return rows


def main():
    runs = [Path(p) for p in sys.argv[1:]]
    out = {}
    for nx, ny, tag in ((60, 50, "quick"), (120, 100, "full")):
        mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=nx, ny=ny)
        r = analyse(mesh, np.ones(mesh.n_elem))[0]
        out[f"solid_{tag}"] = r
        print(f"solid panel {nx}x{ny}: f {r['freq_hz']:.1f} Hz  c {r['coupling']:.4e}  u {r['patch_u']:.3f}"
              f"  eff. mass {r['eff_mass']:.3f}")
    for run in runs:
        data = np.load(run / "design.npz")
        n = len(data["xbar"])
        nx, ny = (60, 50) if n == 3000 else (120, 100)
        mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=nx, ny=ny)
        band = float(((data["xbar"] > 0.05) & (data["xbar"] < 0.95)).mean())
        print(f"{run.name}: grey band (0.05 < xbar < 0.95) covers {100 * band:.1f}% of the plate")
        solid_c = out[f"solid_{'quick' if nx == 60 else 'full'}"]["coupling"]
        for label, key, crisp in (("initial", "xbar0", False), ("final", "xbar", False),
                                  ("crisp", "xbar", True)):
            x = data[key]
            if crisp:
                x = (x >= 0.5).astype(float)
            rows = analyse(mesh, x)
            r = rows[0]
            out[f"{run.name}:{label}"] = rows
            print(f"{run.name:34s} {label:7s} f1 {r['freq_hz']:7.1f} Hz  c {r['coupling']:.4e}"
                  f"  c/c_solid {r['coupling'] / solid_c:.3f}  u {r['patch_u']:.3f}"
                  f"  KE in holes {100 * r['ke_in_holes']:.3f}%  ipr {r['ipr']:.3f}"
                  f"  eff. mass {r['eff_mass']:.3f}  f2 {rows[1]['freq_hz']:.1f} Hz")
    Path("results/field6_harvester_baseline.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
