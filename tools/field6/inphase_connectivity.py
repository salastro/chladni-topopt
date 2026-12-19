"""Is every piece of a design attached to the support?

Labels the solid elements (xbar > 0.5, 4-connected) of a saved design and
reports each component's share of the solid and whether it touches the
plate edge.  On a clamped plate every piece must reach the rim; on a free
plate there must be one piece.  A piece floating in a hole is held only by
the ersatz filler and does not exist in metal.

    python tools/field6/inphase_connectivity.py results/<run>/design.npz [free]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

path = Path(sys.argv[1])
free = len(sys.argv) > 2 and sys.argv[2] == "free"
xbar = np.load(path)["xbar"]
app = json.loads((path.parent / "summary.json").read_text())["app"]
lx, ly = (2.0, 2.0) if app == "projector" else (2.4, 2.0)
nx = int(round(np.sqrt(xbar.size * lx / ly)))
img = xbar.reshape(nx, xbar.size // nx) > 0.5
lab, k = ndimage.label(img)
edge = np.zeros_like(img)
edge[[0, -1], :] = True
edge[:, [0, -1]] = True
ok = (k == 1) if free else True
for c in range(1, k + 1):
    comp = lab == c
    touches = bool((comp & edge).any())
    print(f"  component {c}: {100 * comp.sum() / img.sum():5.1f}% of solid, touches edge: {touches}")
    if not free and not touches:
        ok = False
print(f"{path.parent.name}: {k} solid component(s) -> {'CONNECTED' if ok else 'FLOATING PIECES'}")
