"""On-axis gain u of the unperforated plate's modes: the fair baseline.

Prints u for every mode of the solid plate (projector: rim-clamped Al;
haptics: free glass, touch measure) so optimised designs can be compared
with the plate a designer would start from, not only with the arbitrary
perforated initial design.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chladni_topopt.levelset import build_levelset_problem  # noqa: E402
from examples import field6_apps  # noqa: E402

app = sys.argv[1] if len(sys.argv) > 1 else "projector"
coarsen = int(sys.argv[2]) if len(sys.argv) > 2 else 2
a = argparse.Namespace(app=app, quick=False, iterations=1, tol=1e-4, mode=None, holes=None,
                       freq_tol=0.02, freq_hz=None, retune=None, guard_min=0.5, lever=0.2, ipr_min=0.0,
                       perimeter_weight=0.2, live_edge=False, solver="auto", coarsen=coarsen)
s, config, levelset = field6_apps.build(a)
problem = build_levelset_problem(config, levelset, verbose=False)
an = problem.analysis
f = getattr(an.formulation, "inner", an.formulation)
st = an.solve(np.abs(problem.x0) + 0.5)  # Phi > 0 everywhere: no holes
sol, xbar = st.solution, st.design.xbar
print(f"{app}: solid plate, solid fraction {st.design.volume_fraction:.3f}, mesh {problem.mesh.nx}x{problem.mesh.ny}")
for q in range(sol.full.shape[1]):
    if sol.frequencies[q] < 1.0:
        continue
    print(f"  mode {q + 1:2d}  {sol.frequencies[q]:8.1f} Hz  ({sol.frequencies[q] * s['scale'] / 1e3:6.2f} kHz)"
          f"  u = {f.in_phase(sol.full[:, q], xbar)[0]:.3f}")
