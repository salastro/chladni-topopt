"""Crisp check of stator designs: cut the plate at xbar >= 0.5 and re-solve.

The level-set design is smooth across a two-element Heaviside band, and the
grey band is a soft material the cut plate does not have.  For each saved
run this re-solves the free bronze plate three times, from ``xbar0`` (the
start), ``xbar`` (as optimised) and ``xbar >= 0.5`` (as cut), picks the push
and drag modes by their MAC with the saved modes, and reports

* the frequency split (f_B - f_A) / mean f,
* traced share and mean gap of each target (nodal_line_fit, holes ignored),
* support amplitude: largest |w| at a support over the RMS |w| of the plate's
  solid nodes (the model's diagnostic divides by the RMS over all nodes;
  both are printed),
* patch strain-sign uniformity u and charge^2/lambda of each mode,
* the share of each mode's kinetic energy in holes.

    python tools/field6/usm_crisp.py results/usm_full results/usm_support_quick ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import DofSet, FreeEdges  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402
from chladni_topopt.levelset import LevelSetConfig  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.mesh import StructuredQuadMesh  # noqa: E402
from chladni_topopt.metrics import nodal_line_fit  # noqa: E402
from chladni_topopt.usm import StatorFormulation, StatorGeometry  # noqa: E402

E, RHO, NU = 110e9, 8800.0, 0.3
N_MODES = 14




def mac(a, b):
    return float((a @ b) ** 2 / ((a @ a) * (b @ b)))


def analyse(mesh, xbar, refs, power=1.0):
    geom = StatorGeometry()
    dofs = DofSet.from_mesh(mesh, FreeEdges())
    asm = Assembler(mesh, MindlinQ4(thickness=0.2, poisson=NU), dofs)
    ls = LevelSetConfig()
    mat = SolidVoidErsatz(e=E, rho=RHO, e_void=ls.e_void, rho_void=ls.rho_void)
    # A stiffness penalty E ~ xbar^p (mass linear) for runs made with one.
    x_e = xbar**power if power != 1.0 else xbar
    K, M = asm.stiffness(mat.youngs(x_e)), asm.mass(mat.density(xbar))
    vals, vecs = sla.eigsh(K, N_MODES, M, sigma=-1.0e4, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    full = np.zeros((mesh.n_dof, N_MODES))
    full[dofs.free] = vecs
    form = StatorFormulation(mesh=mesh, geometry=geom)
    patch_w = [g.weights(mesh) for g in geom.patch_groups()]
    # Nodal solidity: mean xbar of a node's elements.
    conn = mesh.connectivity()
    s = np.zeros(mesh.n_node)
    cnt = np.zeros(mesh.n_node)
    np.add.at(s, conn.ravel(), np.repeat(xbar, 4))
    np.add.at(cnt, conn.ravel(), 1.0)
    s /= cnt
    solid_nodes = s >= 0.5
    out = {}
    for tag, ref, curves, pw in zip("AB", refs, (geom.push_curves(), geom.drag_curves()), patch_w):
        q = max(range(3, N_MODES), key=lambda k: mac(full[0::3, k], ref[0::3]))
        phi = full[:, q]
        w = phi[0::3]
        fit = nodal_line_fit(mesh, phi, open_curves=curves, dofs=dofs, solid=xbar)
        u, Q, _ = form._patch(pw, phi)
        ke = asm.element_quadratic(phi, phi, "m") * mat.density(xbar)
        sup = np.abs(phi[form._support_w]).max()
        out[tag] = dict(
            position=q + 1, mac=mac(w, ref[0::3]),
            freq_hz=float(np.sqrt(vals[q]) / 2 / np.pi),
            traced=float(fit.traced), gap_mm=1e3 * float(fit.mean_gap),
            support_all=float(sup / np.sqrt(np.mean(w * w))),
            support_solid=float(sup / np.sqrt(np.mean(w[solid_nodes] ** 2))),
            patch_u=float(u), coupling=float(Q * Q / vals[q]),
            ke_in_holes=float(ke[xbar < 0.5].sum() / ke.sum()),
        )
    fa, fb = out["A"]["freq_hz"], out["B"]["freq_hz"]
    out["split_percent"] = 100.0 * (fb - fa) / (0.5 * (fa + fb))
    return out


def main():
    args = sys.argv[1:]
    power = 1.0
    if args and args[0].startswith("--power="):
        power = float(args.pop(0).split("=")[1])
    result = {}
    for run in map(Path, args):
        data = np.load(run / "design.npz")
        n = len(data["xbar"])
        nx, ny = (60, 50) if n == 3000 else (120, 100)
        mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=nx, ny=ny)
        refs = (data["phi_a"], data["phi_b"])
        xb = data["xbar"]
        grey = float(((xb > 0.05) & (xb < 0.95)).mean())
        print(f"{run.name} ({nx}x{ny}): grey band covers {100 * grey:.1f}% of the plate")
        result[run.name] = {"grey": grey}
        for label, x in (("smooth", xb), ("crisp", (xb >= 0.5).astype(float))):
            r = analyse(mesh, x, refs, power)
            result[run.name][label] = r
            a, b = r["A"], r["B"]
            print(f"  {label:6s} split {r['split_percent']:+6.2f}%  "
                  f"A {a['freq_hz']:6.1f} Hz tr {100 * a['traced']:5.1f}% gap {a['gap_mm']:5.1f} "
                  f"sup {a['support_all']:.3f}/{a['support_solid']:.3f} u {a['patch_u']:.3f} "
                  f"KEh {100 * a['ke_in_holes']:.2f}% mac {a['mac']:.2f} | "
                  f"B {b['freq_hz']:6.1f} Hz tr {100 * b['traced']:5.1f}% gap {b['gap_mm']:5.1f} "
                  f"sup {b['support_all']:.3f}/{b['support_solid']:.3f} u {b['patch_u']:.3f} "
                  f"KEh {100 * b['ke_in_holes']:.2f}% mac {b['mac']:.2f}")
        coupling_ratio = [result[run.name]["crisp"][t]["coupling"] / result[run.name]["smooth"][t]["coupling"]
                          for t in "AB"]
        print(f"  crisp/smooth coupling A {coupling_ratio[0]:.3f}  B {coupling_ratio[1]:.3f}")
    out = Path("results/usm_crisp.json")
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update({k: dict(v, power=power) for k, v in result.items()})
    out.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
