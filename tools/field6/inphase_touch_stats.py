"""Touch-area statistics of a saved haptics design.

For the initial and final mode: in-phase u, the share of touch-area nodes
with the majority sign, min |w| / max |w| over the touch area (the weakest
friction modulation relative to the strongest), and the touch area's RMS w
over the plate's (solid-weighted) RMS w.

    FIELD6_TOUCH=hx,hy python tools/field6/inphase_touch_stats.py results/<run>/design.npz
"""
import os
import sys
from pathlib import Path

import numpy as np

lx, ly = 2.4, 2.0
hx, hy = (float(v) for v in os.environ.get("FIELD6_TOUCH", "0.55,0.45").split(","))
d = np.load(Path(sys.argv[1]))
for label, mode, xbar in (("initial", d["mode0"], d["xbar0"]), ("final", d["mode"], d["xbar"])):
    nx = int(round(np.sqrt(xbar.size * lx / ly)))
    ny = xbar.size // nx
    xs, ys = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1), indexing="ij")
    w = mode[0::3].reshape(nx + 1, ny + 1)
    inside = (np.abs(xs - 1.2) <= hx) & (np.abs(ys - 1.0) <= hy)
    wt = w[inside]
    sgn = np.sign(wt.sum())
    # Plate RMS over solid nodes (node solid if any adjacent element is solid).
    xb = xbar.reshape(nx, ny)
    s = np.zeros((nx + 1, ny + 1))
    for di in (0, 1):
        for dj in (0, 1):
            s[di:di + nx, dj:dj + ny] += xb / 4
    rms_plate = np.sqrt((s * w * w).sum() / s.sum())
    u = wt.mean() ** 2 / (wt * wt).mean()
    print(f"{label:7s} nodal u {u:.3f}  same-sign {100 * np.mean(np.sign(wt) == sgn):5.1f}%  "
          f"min|w|/max|w| {np.abs(wt).min() / np.abs(wt).max():.3f}  "
          f"touch RMS / plate RMS {np.sqrt((wt * wt).mean()) / rms_plate:.3f}")
