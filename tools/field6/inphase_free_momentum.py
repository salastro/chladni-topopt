"""Why a free plate cannot be a projector: every elastic mode has zero momentum.

For a free plate the rigid translation r (w = 1, rotations 0) is an
eigenvector at lambda = 0, so any elastic mode phi is M-orthogonal to it:
r^T M phi = 0, i.e. the mass-weighted integral of w vanishes.  With one
material, holes being near-massless filler, the area integral of w over the
solid plate vanishes too, so the on-axis gain u of InPhaseFormulation is ~0
for every elastic mode, whatever the holes.  This script checks it on the
initial perforated plate and on a random perforation, for the free projector
plate, and contrasts the rim-clamped one.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.bc import ClampedEdges, FreeEdges  # noqa: E402
from chladni_topopt.levelset import build_levelset_problem  # noqa: E402
from examples import field6_apps  # noqa: E402


def args():
    return argparse.Namespace(app="projector", quick=True, iterations=1, tol=1e-4, mode=None, holes=None,
                              freq_tol=0.02, freq_hz=None, retune=None, guard_min=0.5, lever=0.2,
                              ipr_min=0.0, perimeter_weight=0.2, live_edge=False, solver="auto",
                              coarsen=2)


for name, bc, shift in (("free", FreeEdges(), -1.0e4), ("rim-clamped", ClampedEdges(), 0.0)):
    s, config, levelset = field6_apps.build(args())
    config = replace(config, boundary=bc)
    levelset = replace(levelset, eigen_shift=shift)
    problem = build_levelset_problem(config, levelset, verbose=False)
    an = problem.analysis
    f = getattr(an.formulation, "inner", an.formulation)
    rng = np.random.default_rng(1)
    for label, x in (("initial perforation", problem.x0),
                     ("random perforation", problem.x0 + 0.15 * rng.standard_normal(problem.x0.size))):
        st = an.solve(x)
        xbar = st.design.xbar
        M = an.assembler.mass(an.material.density(xbar))
        r = np.zeros(problem.mesh.n_dof)
        r[0::3] = 1.0
        rr = r[problem.dofs.free]
        sol = st.solution
        mom, us = [], []
        for q in range(sol.full.shape[1]):
            if sol.frequencies[q] < 1.0:
                continue
            red = sol.full[problem.dofs.free, q]
            mom.append(abs(rr @ (M @ red)) / np.sqrt((red @ (M @ red)) * (rr @ (M @ rr))))
            us.append(f.in_phase(sol.full[:, q], xbar)[0])
        print(f"{name:12s} {label:20s} elastic modes {len(mom):2d}  "
              f"max |r^T M phi|/norms = {max(mom):.1e}   max on-axis u = {max(us):.3f}")
