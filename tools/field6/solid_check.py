"""Does a design hide its motion in the holes?  Plate-only measures of a saved mode.

    python tools/field6/solid_check.py mems results/mems_anchor_midsides_full [--quick]

Builds the MEMS problem at the run's resolution, solves the initial design
for the initial mode, loads the final mode and density from ``design.npz``,
and prints for both: the anchor motion with the RMS over all nodes (what the
MEMS loss uses) and over the plate only (SolidMeasures), the share of the
mode's mean square ``w`` that sits in holes, and the participation ratio.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.field6 import SolidMeasures  # noqa: E402
from chladni_topopt.levelset import build_levelset_problem  # noqa: E402


def mems_problem(quick):
    from examples.mems_anchor import build
    a = argparse.Namespace(anchors="midsides", quick=quick, iterations=1, tol=1e-4, mode=6,
                           holes=(5, 5), lever=0.2, electrode_min=0.5, freq_tol=0.02,
                           perimeter_weight=0.2, live_edge=False, solver="auto")
    _, config, levelset = build(a)
    return build_levelset_problem(config, levelset, verbose=False)


def report(label, problem, phi, xbar):
    f = problem.analysis.formulation
    f = getattr(f, "inner", f)
    sm = SolidMeasures(problem.mesh)
    nd = problem.mesh.ndof_per_node
    w = phi[0::nd]
    all_msq = float(w @ w) / len(w)
    plate_msq = sm.msq(phi, xbar)[0]
    s = sm.B @ xbar
    hole_share = float(((1 - s) * w * w).sum() / (w * w).sum())
    n = f._anchor_nodes
    num = (float(phi[n * nd] @ phi[n * nd]) + f.lever**2 * float(
        phi[n * nd + 1] @ phi[n * nd + 1] + phi[n * nd + 2] @ phi[n * nd + 2])) / len(n)
    print(f"{label:8s} anchor/all-RMS {num / all_msq:.4f}  anchor/plate-RMS {num / plate_msq:.4f}"
          f"  hole share of w^2 {hole_share:.3f}  participation {sm.ipr(phi, xbar)[0]:.3f}")
    return num / all_msq, num / plate_msq


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["mems"])
    ap.add_argument("run", type=Path)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    problem = mems_problem(a.quick)
    st = problem.analysis.solve(problem.x0)
    i0 = report("initial", problem, st.modes[0].phi_full, st.design.xbar)
    d = np.load(a.run / "design.npz")
    i1 = report("final", problem, d["mode"], d["xbar"])
    print(f"ratio final/initial: all-RMS {i1[0] / i0[0]:.4f}  plate-RMS {i1[1] / i0[1]:.4f}")
