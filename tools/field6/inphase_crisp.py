"""Crisp check of in-phase designs (projector, haptics): cut at xbar >= 0.5 and re-solve.

The optimiser sees a smooth density with a grey band at every boundary.  A
design can lean on that band, a soft hinge the cut plate does not have.
This script takes a saved run, cuts the final design at the level set's zero
contour (``xbar >= 0.5``), solves the cut plate, picks the mode that matches
the optimised one (MAC on ``w``), and recomputes the run's measures: in-phase
``u``, frequency, and the driver (projector) or touch-area share (haptics)
ratio, all against the initial design.  The smooth re-solve is printed too,
as a check that the script reproduces the optimiser.

The initial design is cut the same way, so "crisp" compares a cut final
plate with a cut initial plate.  ``--power p`` re-solves the smooth designs
with the stiffness penalty the run used (``tools/field6/harvester_run.py``);
cut designs are all 0 or 1 and do not depend on it.

    [FIELD6_TOUCH=hx,hy] python tools/field6/inphase_crisp.py [--power 3] results/<run> ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.field6 import point_ratio  # noqa: E402
from chladni_topopt.levelset import build_levelset_problem  # noqa: E402
from examples import field6_apps  # noqa: E402
from tools.field6.harvester_run import penalised  # noqa: E402


def problem_for(run: Path):
    summ = json.loads((run / "summary.json").read_text())
    a = dict(summ["args"])
    n = len(np.load(run / "design.npz")["xbar"])
    lx, ly = (2.0, 2.0) if a["app"] == "projector" else (2.4, 2.0)
    full = round(lx / 0.02) * round(ly / 0.02)
    a.update(quick=False, coarsen=round(np.sqrt(full / n)), iterations=1, outdir=None)
    a.setdefault("ipr_min", 0.0)
    s, config, levelset = field6_apps.build(argparse.Namespace(**a))
    return summ, s, build_levelset_problem(config, levelset, verbose=False)


def solve(problem, s, xbar, k=24, power=1.0):
    an = problem.analysis
    mat = an.material
    if power != 1.0:
        mat = penalised(power)(e=mat.e, rho=mat.rho, e_void=mat.e_void, rho_void=mat.rho_void)
    K = an.assembler.stiffness(mat.youngs(xbar))
    M = an.assembler.mass(an.material.density(xbar))
    vals, vecs = sla.eigsh(K, k, M, sigma=s["shift"], which="LM")
    order = np.argsort(vals)
    full = np.zeros((problem.mesh.n_dof, k))
    full[problem.dofs.free] = vecs[:, order]
    return np.sqrt(np.maximum(vals[order], 0)) / 2 / np.pi, full


def match(full, ref):
    w, r = full[0::3], ref[0::3]
    mac = (r @ w) ** 2 / ((r @ r) * np.einsum("ij,ij->j", w, w))
    q = int(np.argmax(mac))
    return q, float(mac[q])


def measures(f, phi, xbar):
    u = f.in_phase(phi, xbar)[0]
    if f._drive_nodes is not None:
        ratio = point_ratio(f.mesh, phi, f._drive_nodes)[0]
    else:
        ratio = point_ratio(f.mesh, phi, f._region_nodes)[0]
    return u, ratio


def main():
    argv = sys.argv[1:]
    power = 1.0
    if argv and argv[0] == "--power":
        power, argv = float(argv[1]), argv[2:]
    for run in map(Path, argv):
        summ, s, problem = problem_for(run)
        f = getattr(problem.analysis.formulation, "inner", problem.analysis.formulation)
        d = np.load(run / "design.npz")
        name = "drive" if f._drive_nodes is not None else "share"
        grey = float(((d["xbar"] > 0.05) & (d["xbar"] < 0.95)).mean())
        print(f"{run.name}: grey band covers {100 * grey:.1f}% of the plate")
        out = {}
        for tag, x0, p in (("smooth", d["xbar0"], power), ("crisp", (d["xbar0"] >= 0.5).astype(float), 1.0)):
            fr0, full0 = solve(problem, s, x0, power=p)
            q0, mac0 = match(full0, d["mode0"])
            u0, r0 = measures(f, full0[:, q0], x0)
            out[f"initial_{tag}"] = {"mode": q0 + 1, "mac": mac0, "freq_hz": fr0[q0], "u": u0, "ratio": r0}
            print(f"  initial {tag:6s} mode {q0 + 1:2d} (MAC {mac0:.2f})  f {fr0[q0]:7.1f} Hz  u {u0:.3f}")
        for label, x, p in (("smooth", d["xbar"], power), ("crisp", (d["xbar"] >= 0.5).astype(float), 1.0)):
            ref = out[f"initial_{label}"]
            fr0, u0, r0 = ref["freq_hz"], ref["u"], ref["ratio"]
            q0 = 0
            fr0 = np.array([fr0])
            fr, full = solve(problem, s, x, power=p)
            q, mac = match(full, d["mode"])
            u, r = measures(f, full[:, q], x)
            out[label] = {"mode": q + 1, "mac": mac, "freq_hz": fr[q], "u": u,
                          f"{name}_ratio": r / r0, "gain_db": 10 * np.log10(u / u0)}
            print(f"  {label:6s} mode {q + 1:2d} (MAC {mac:.2f})  f {fr[q]:7.1f} Hz "
                  f"({100 * (fr[q] / fr0[q0] - 1):+.1f}%)  u {u:.3f}  ({10 * np.log10(u / u0):+.1f} dB)"
                  f"  {name} ratio {r / r0:.2f}")
        (run / "crisp.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
