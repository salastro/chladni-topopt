"""How much of the plate's strain do the patches take up? Fit and check against 3D.

The laminate (``PatchLaminate``) with the layer straining with the plate
everywhere moves the plain plate's push frequency 3x as far as the 3D solid
with patches does, and it misses how the patches see the optimised designs'
strain.  The patches are one to three plate thicknesses across; a layer that
narrow takes up the plate's strain only away from its free edges.  The
shear-lag model (``PatchLaminate(shear_lag=l)``) scales the layer's stiffness
and its charge element by element.  For each model on a grid this solves
every design already solved in 3D with patches
(``usm_patch_validate.geometries``) and reports split, frequency, P_A, P_B and
their product against 3D.  Six worker processes, two BLAS threads each.

    tools/field6/run_full.sh usm_patch_calibrate tools/field6/usm_patch_calibrate.py

Writes ``results/usm_patch_calibration.json``.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_patch_common as pc  # noqa: E402
import usm_patch_validate as v  # noqa: E402

import numpy as np  # noqa: E402

base = pc.base
ROOT = HERE.parents[1]
LAGS = (0.04, 0.05, 0.06, 0.07, 0.08)
MODELS = ([("bare", dict(reference="off")),
           ("laminate", dict(reference="neutral"))]
          + [(f"shear lag {lag:.2f}", dict(reference="neutral", shear_lag=lag)) for lag in LAGS])


def _job(task):
    name, kw, label, x = task
    if not base._ctx:
        base._init()
    pc.use_laminate(**kw)
    r = base.evaluate(x)
    return name, label, r


def main():
    geos, plain3 = v.geometries()
    bare3 = json.loads((ROOT / "results/usm_3d_nz2_all.json").read_text())["plain"]
    shift3 = [plain3[c]["freq_hz"] / bare3[c]["freq_hz"] - 1.0 for c in "AB"]
    print(f"3D shift of the plain plate, bare -> patched: A {100 * shift3[0]:+.3f}%  B {100 * shift3[1]:+.3f}%",
          flush=True)
    tasks = [(name, kw, label, x) for name, kw in MODELS for label, _, x, _ in geos]
    with Pool(6) as pool:
        res = pool.map(_job, tasks)
    got = {(n, l): r for n, l, r in res}
    out = {"shift3d": shift3, "models": {}}
    for name, kw in MODELS:
        plain2 = got[(name, "plain")]
        shift2 = [plain2[c]["freq_hz"] / got[("bare", "plain")][c]["freq_hz"] - 1.0 for c in "AB"]
        rows = []
        for label, group, x, r3 in geos:
            if label == "plain":
                continue
            m = v.summary(got[(name, label)], plain2)
            t3 = v.summary(r3, plain3)
            rows.append(dict(design=label, group=group, split=m["split"], split3d=t3["split"],
                             area=m["area"], area3d=t3["area"], PA=m["PA"], PA3d=t3["PA"],
                             PB=m["PB"], PB3d=t3["PB"],
                             f=0.5 * (m["fA"] + m["fB"]), f3d=0.5 * (t3["fA"] + t3["fB"])))
        sel = [r for r in rows if r["group"] != "other"]
        ds = np.array([r["split"] - r["split3d"] for r in sel])
        la = np.array([np.log(r["area"] / r["area3d"]) for r in sel])
        lpa = np.array([np.log(r["PA"] / r["PA3d"]) for r in sel])
        lpb = np.array([np.log(r["PB"] / r["PB3d"]) for r in sel])
        fr = np.array([r["f3d"] / r["f"] for r in sel])
        stats = dict(shift2d=shift2, n=len(sel),
                     split_bias_pp=float(ds.mean()), split_rms_pp=float(np.sqrt(np.mean(ds**2))),
                     split_maxabs_pp=float(np.abs(ds).max()),
                     area_ratio_geomean=float(np.exp(la.mean())), area_ratio_max=float(np.exp(np.abs(la).max())),
                     area_rms_log=float(np.sqrt(np.mean(la**2))),
                     PA_ratio_geomean=float(np.exp(lpa.mean())), PA_rms_log=float(np.sqrt(np.mean(lpa**2))),
                     PB_ratio_geomean=float(np.exp(lpb.mean())), PB_rms_log=float(np.sqrt(np.mean(lpb**2))),
                     freq_ratio_mean=float(fr.mean()), freq_ratio_spread=float(fr.max() - fr.min()))
        out["models"][name] = {"kw": kw, "stats": stats, "rows": rows}
        print(f"{name:14s}: plain shift A {100 * shift2[0]:+.3f}% B {100 * shift2[1]:+.3f}% | "
              f"split bias {stats['split_bias_pp']:+.2f} rms {stats['split_rms_pp']:.2f} "
              f"max {stats['split_maxabs_pp']:.2f} pp | area x{stats['area_ratio_geomean']:.3f} "
              f"(worst x{stats['area_ratio_max']:.3f}, rms log {stats['area_rms_log']:.3f}) "
              f"P_A x{stats['PA_ratio_geomean']:.3f} P_B x{stats['PB_ratio_geomean']:.3f} | "
              f"f3D/f {stats['freq_ratio_mean']:.4f}", flush=True)
    (ROOT / "results/usm_patch_calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
