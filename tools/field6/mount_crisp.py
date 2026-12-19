"""Crisp check of mount and MEMS designs: cut at xbar >= 0.5, re-solve, re-measure.

The level-set design carries a grey band of intermediate density along its
boundary.  A design can lean on it (a soft hinge that a cut plate does not
have).  This script thresholds the saved density at the zero contour, solves
the cut plate, picks the mode that best matches the optimised one (mass-
weighted MAC), and recomputes:

* foot / anchor motion ``a`` (w^2 + l^2 |theta|^2 at the pads over the mean
  w^2), with the RMS over all nodes and over the plate only;
* the worst foot ``max |w| / plate RMS``;
* the frequency;
* the participation ratio over the plate.

The same is done for the initial perforated design, so ratios compare like
with like.

    python tools/field6/mount_crisp.py mount results/field6_mount_m6w [--lever 0]
    python tools/field6/mount_crisp.py mems results/mems_anchor_midsides_full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import ClampedEdges, DofSet, FreeEdges  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402
from chladni_topopt.field6 import SolidMeasures  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.mesh import StructuredQuadMesh  # noqa: E402

SETUPS = {
    # lx, ly, E, rho, nu, bc, shift, pad points, pad radius, mode guess
    "mount": dict(lx=2.4, ly=2.0, E=70e9, rho=2700.0, nu=0.33, bc=ClampedEdges(), shift=0.0,
                  points=np.array([[0.75, 0.65], [1.65, 0.65], [0.75, 1.35], [1.65, 1.35]]),
                  pad=0.06, electrode=None),
    "mems": dict(lx=2.0, ly=2.0, E=169e9, rho=2330.0, nu=0.28, bc=FreeEdges(), shift=-1.0e4,
                 points=np.array([[1.0, 0.0], [2.0, 1.0], [1.0, 2.0], [0.0, 1.0]]),
                 pad=0.06, electrode=(0.7, 0.7, 1.3, 1.3)),
}


def solve(mesh, s, xbar, n_modes=24, power=1.0):
    """Modes of ``xbar``; stiffness ``E (e_void + (1 - e_void) xbar^power)``, mass linear."""
    dofs = DofSet.from_mesh(mesh, s["bc"])
    asm = Assembler(mesh, MindlinQ4(thickness=0.2, poisson=s["nu"]), dofs)
    mat = SolidVoidErsatz(e=s["E"], rho=s["rho"], e_void=1e-3, rho_void=1e-5)
    youngs = s["E"] * (1e-3 + (1.0 - 1e-3) * np.asarray(xbar) ** power)
    K, M = asm.stiffness(youngs), asm.mass(mat.density(xbar))
    vals, vecs = sla.eigsh(K, n_modes, M, sigma=s["shift"], which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    full = np.zeros((mesh.n_dof, n_modes))
    full[dofs.free] = vecs
    return vals, full, M, dofs


def measures(mesh, s, phi, xbar, lever):
    sm = SolidMeasures(mesh)
    xy = mesh.node_coords()
    groups = [np.flatnonzero(np.linalg.norm(xy - p, axis=1) <= s["pad"]) for p in s["points"]]
    n = np.unique(np.concatenate(groups))
    w = phi[0::3]
    num = (float(phi[n * 3] @ phi[n * 3]) + lever**2 * float(
        phi[n * 3 + 1] @ phi[n * 3 + 1] + phi[n * 3 + 2] @ phi[n * 3 + 2])) / len(n)
    all_msq = float(w @ w) / len(w)
    plate_msq = sm.msq(phi, xbar)[0]
    out = dict(a_all=num / all_msq, a_plate=num / plate_msq,
               worst=float(max(np.abs(w[g]).max() for g in groups) / np.sqrt(plate_msq)),
               ipr=float(sm.ipr(phi, xbar)[0]))
    if s["electrode"] is not None:
        x0, y0, x1, y1 = s["electrode"]
        e = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        out["electrode"] = float(np.mean(w[e] ** 2) / all_msq)
    return out


def pick(vals, full, M, dofs, ref):
    """Mode of the re-solved plate that best matches ``ref`` (mass-weighted MAC)."""
    r = ref[dofs.free]
    Mr = M @ r
    best, mac = 0, -1.0
    for q in range(full.shape[1]):
        v = full[dofs.free, q]
        m = (v @ Mr) ** 2 / ((v @ (M @ v)) * (r @ Mr))
        if m > mac and vals[q] > 1.0:
            best, mac = q, float(m)
    return best, mac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(SETUPS))
    ap.add_argument("run", type=Path)
    ap.add_argument("--lever", type=float, default=None,
                    help="rotation weight at the pads (default: 0 for mount, 0.2 for mems)")
    ap.add_argument("--power", type=float, default=1.0,
                    help="stiffness exponent the run optimised with (smooth rows only)")
    a = ap.parse_args()
    s = SETUPS[a.kind]
    lever = a.lever if a.lever is not None else (0.0 if a.kind == "mount" else 0.2)
    d = np.load(a.run / "design.npz")
    n = len(d["xbar"])
    nx = int(round(np.sqrt(n * s["lx"] / s["ly"])))
    mesh = StructuredQuadMesh(lx=s["lx"], ly=s["ly"], nx=nx, ny=n // nx)

    if "xbar0" in d:
        xbar0, mode0 = d["xbar0"], d["mode0"]
    else:  # MEMS runs did not save the initial design: rebuild it (density only).
        from types import SimpleNamespace

        from chladni_topopt.levelset import build_levelset_problem
        from examples.mems_anchor import build
        args = SimpleNamespace(anchors="midsides", quick=nx == 50, iterations=1, tol=1e-4, mode=6,
                               holes=(5, 5), lever=0.2, electrode_min=0.5, freq_tol=0.02,
                               perimeter_weight=0.2, live_edge=False, solver="auto")
        _, config, levelset = build(args)
        pr = build_levelset_problem(config, levelset, verbose=False)
        st = pr.analysis.solve(pr.x0)
        xbar0, mode0 = st.design.xbar, st.modes[0].phi_full

    grey = float(((d["xbar"] > 0.05) & (d["xbar"] < 0.95)).mean())
    print(f"{a.run}: grey band (0.05 < xbar < 0.95) {100 * grey:.1f}% of elements; lever {lever};"
          f" smooth rows with stiffness ~ xbar^{a.power:g}")
    rows = {}
    for label, xb, ref in (("initial smooth", xbar0, mode0), ("initial crisp", xbar0, mode0),
                           ("final smooth", d["xbar"], d["mode"]), ("final crisp", d["xbar"], d["mode"])):
        x = (xb >= 0.5).astype(float) if "crisp" in label else xb
        vals, full, M, dofs = solve(mesh, s, x, power=1.0 if "crisp" in label else a.power)
        q, mac = pick(vals, full, M, dofs, ref)
        m = measures(mesh, s, full[:, q], x, lever)
        m.update(freq_hz=float(np.sqrt(vals[q]) / 2 / np.pi), position=q + 1, mac=mac)
        rows[label] = m
        if "crisp" in label:
            # Neighbours: every other mode within 25% of the target, and its feet motion.
            near = []
            for k in range(full.shape[1]):
                fk = float(np.sqrt(max(vals[k], 0.0)) / 2 / np.pi)
                if k != q and abs(fk / m["freq_hz"] - 1.0) < 0.25 and vals[k] > 1.0:
                    mk = measures(mesh, s, full[:, k], x, lever)
                    near.append(dict(position=k + 1, freq_hz=fk, a_plate=mk["a_plate"], worst=mk["worst"]))
            m["neighbours"] = near
        extra = f"  electrode {m['electrode']:.3f}" if "electrode" in m else ""
        print(f"  {label:15s} mode {q + 1:2d} (MAC {mac:.3f})  f {m['freq_hz']:7.1f} Hz"
              f"  a/all {m['a_all']:.4g}  a/plate {m['a_plate']:.4g}  worst {m['worst']:.3f}"
              f"  ipr {m['ipr']:.3f}{extra}")
        for nb in m.get("neighbours", []):
            print(f"      neighbour mode {nb['position']:2d}  f {nb['freq_hz']:7.1f} Hz"
                  f" ({100 * (nb['freq_hz'] / m['freq_hz'] - 1):+.1f}%)  a/plate {nb['a_plate']:.3f}"
                  f"  worst {nb['worst']:.3f}")
    for kind in ("smooth", "crisp"):
        i, f = rows[f"initial {kind}"], rows[f"final {kind}"]
        print(f"  {kind:6s} final/initial: a/plate {f['a_plate'] / i['a_plate']:.4f}  a/all "
              f"{f['a_all'] / i['a_all']:.4f}  freq {100 * (f['freq_hz'] / i['freq_hz'] - 1):+.2f}%"
              + (f"  electrode {f['electrode'] / i['electrode']:.3f}" if "electrode" in f else ""))
    (a.run / "crisp_check.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
