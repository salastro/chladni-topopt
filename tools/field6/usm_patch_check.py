"""Check a stator designed with laminated patches as built: cut, trim, 3D.

    tools/field6/run_full.sh <log> tools/field6/usm_patch_check.py <run_dir> \
        [--laminate plate] [--shear-lag 0.05] [--efficiency 1.0]

``<run_dir>/design.npz`` holds ``xbar`` (and the run's own ``phi_a``,
``phi_b``, used to pick the push and drag modes by MAC).  Steps:

1. cut at xbar >= 0.5 and solve it in the plate model with the same patch
   laminate as the run: split, P_A, P_B and their product relative to the
   plain plate in the same model;
2. sweep the 120 notch-pair trims of ``usm_perf_trim.py`` in that model and
   choose as ``usm_check_design.py`` does: the untrimmed cut if it is
   feasible and at least as good, else the best feasible trim, else the trim
   with the smallest split;
3. solve as 3D solids with PZT patches (``usm_3d.py``, two elements through
   the plate): the cut design as is and the chosen trim; if neither has
   |split| <= 0.5 %, the six 3D trims of ``usm_check_design.py`` too.  The
   final design is the matched one with the most output, else the one with
   the smallest split, marked as not matched.

Writes ``<run_dir>/check_patch.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_3d as t  # noqa: E402  (first: numpy keeps run_full.sh's threads; trim workers get 2)
import usm_patch_common as pc  # noqa: E402
import usm_check_design as chk  # noqa: E402
import usm_perf_trim as tp  # noqa: E402

import numpy as np  # noqa: E402

base = pc.base
ROOT = HERE.parents[1]
SPLIT_OK = 0.5
_w: dict = {}


def _setup(design: Path, laminate: str, efficiency: float, shear_lag: float | None):
    base._init()
    pc.use_laminate(laminate, efficiency=efficiency, shear_lag=shear_lag)
    d = np.load(design)
    if "phi_a" in d and "phi_b" in d:
        base._ctx["refs"] = (d["phi_a"], d["phi_b"])
    _w["x"] = (d["xbar"] >= 0.5).astype(float)


def _job(params):
    x = _w["x"] * base.design_params(params) if params else _w["x"]
    try:
        return dict(params=params, **base.perf_eval(x))
    except Exception as exc:  # noqa: BLE001
        return dict(params=params, error=str(exc))


def summary2d(r, plain):
    return {"split": r["split_percent"], "fA": r["A"]["freq_hz"], "fB": r["B"]["freq_hz"],
            "PA_rel": r["A"]["P"] / plain["A"]["P"], "PB_rel": r["B"]["P"] / plain["B"]["P"],
            "area_rel": r["score"] / plain["score"], "free_support": r["free_support"],
            "patch_u": [r["A"]["patch_u"], r["B"]["patch_u"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--laminate", default="neutral", choices=["off", "neutral", "plate"])
    ap.add_argument("--efficiency", type=float, default=1.0)
    ap.add_argument("--shear-lag", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    design = a.run_dir / "design.npz"
    _setup(design, a.laminate, a.efficiency, a.shear_lag)
    x_cut = _w["x"]
    d = np.load(design)

    # 1. as cut, plate model with the run's laminate
    plain2 = base.perf_eval(base.design("plain", 0, 0))
    cut2 = base.perf_eval(x_cut)
    link = tp.narrowest_link(x_cut)

    # 2. trim sweep, same model
    jobs = [dict(xc=float(xc), hw=float(hw), b=float(dep))
            for xc in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1)
            for hw in (0.04, 0.08)
            for dep in np.round(np.arange(0.02, 0.2001, 0.02), 2)]
    with Pool(a.workers, initializer=_setup, initargs=(design, a.laminate, a.efficiency, a.shear_lag)) as pool:
        rows = pool.map(_job, jobs)
    ok = [r for r in rows if "error" not in r and base.perf_feasible(r)]
    tr = {"plain": plain2, "untrimmed": cut2, "rows": rows,
          "best": max(ok, key=lambda r: r["score"]) if ok else None}
    trim, r2, _ = chk.choose_2d(tr)

    # 3. 3D with PZT patches
    plain3 = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())["plain"]
    own = [ph[0::3].reshape(2 * t.QX + 1, 2 * t.QY + 1)[:t.QX + 1, :t.QY + 1]
           for ph in (d["phi_a"], d["phi_b"])]

    def run3d(params):
        x = x_cut * base.design_params(params) if params else x_cut
        o = t.evaluate(str(params), x, 2, True, 0.05, own)
        return {"trim": params, "split": o["split_percent"],
                "fA": o["A"]["freq_hz"], "fB": o["B"]["freq_hz"],
                "PA_rel": o["A"]["P"] / plain3["A"]["P"], "PB_rel": o["B"]["P"] / plain3["B"]["P"],
                "area_rel": o["score"] / plain3["score"],
                "stress_rel": o["stress_score"] / plain3["stress_score"],
                "mac": [o["A"]["mac"], o["B"]["mac"]]}

    tried = [run3d({})]
    if trim:
        tried.append(run3d(trim))
    if all(abs(r["split"]) > SPLIT_OK for r in tried):
        for c in [dict(xc=xc, hw=0.08, b=b) for xc in (0.3, 0.7, 0.9) for b in (0.02, 0.04)]:
            if c != trim:
                tried.append(run3d(c))
    matched = [r for r in tried if abs(r["split"]) <= SPLIT_OK]
    final = (max(matched, key=lambda r: r["area_rel"]) if matched
             else min(tried, key=lambda r: abs(r["split"])))

    res = {
        "run": str(a.run_dir), "laminate": a.laminate, "efficiency": a.efficiency,
        "shear_lag": a.shear_lag,
        "plate_model": {"cut": summary2d(cut2, plain2), "trim": trim,
                        "trimmed": summary2d(r2, plain2) if trim else None,
                        "n_trims_feasible": len(ok)},
        "link": link, "solid_fraction": float(x_cut.mean()),
        "as_cut_3d": tried[0],
        "final_3d": dict(final, matched=bool(matched)),
        "tried_3d": tried,
        "seconds": time.time() - t0,
    }
    (a.run_dir / "check_patch.json").write_text(json.dumps(res, indent=1, default=float))
    c, f = res["plate_model"]["cut"], res["final_3d"]
    print(f"{a.run_dir.name}: plate model as cut split {c['split']:+.2f}% x{c['area_rel']:.2f} | "
          f"3D as cut {tried[0]['split']:+.2f}% x{tried[0]['area_rel']:.2f} | "
          f"3D final {f['trim']} {f['split']:+.2f}% ({'matched' if f['matched'] else 'NOT matched'}) "
          f"x{f['area_rel']:.2f} P_A {f['PA_rel']:.2f} P_B {f['PB_rel']:.2f} "
          f"f {f['fA']:.1f}/{f['fB']:.1f}  link {link.get('narrowest_link_elements')}  "
          f"({res['seconds'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
