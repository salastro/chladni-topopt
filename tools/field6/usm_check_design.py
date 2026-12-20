"""Check one stator design as built, exactly as in the paper, for any method.

    tools/field6/run_full.sh check_<name> tools/field6/usm_check_design.py \
        <design.npz> --name <name> --method {levelset,density} [--config cfg.json]

``design.npz`` must hold ``xbar`` on the 120 x 100 full-plate mesh.  Steps:

1. cut at xbar >= 0.5 and run the 2D trim sweep (tools/field6/usm_perf_trim.py,
   120 trims of a notch pair); keep the untrimmed design if it is feasible
   and at least as good, else the best feasible trim, else the trim with the
   smallest split;
2. solve that design as a 3D solid with PZT patches (tools/field6/usm_3d.py,
   two elements through the thickness); if its split exceeds 0.5 %, try the
   untrimmed cut design and six notch trims on it (x_c 0.3/0.7/0.9 m, depth
   0.02/0.04 m) in 3D and keep the matched one with the most output, else the
   one with the smallest split, marked as not matched;
3. report output per volt and per unit stress relative to the plain plate
   solved the same way (results/usm_3d_nz2_pzt_all.json), the split, whether
   the match holds, and the narrowest solid link.

Writes results/hpo/<name>/check.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import usm_3d as t  # noqa: E402
import usm_perf_trim as tp  # noqa: E402

import numpy as np  # noqa: E402

PY = "/home/salastro/Documents/Research/eigenmodes/code/.venv-nix/bin/python"
SPLIT_OK = 0.5


def trim_2d(path: Path) -> dict:
    subprocess.run([PY, str(HERE / "usm_perf_trim.py"), str(path), "--workers", "6"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads((path.parent / "trim.json").read_text())


def choose_2d(tr: dict):
    un = tr["untrimmed"]
    plain = tr["plain"]["score"]
    best = tr["best"]
    un_ok = ("error" not in un and abs(un["split_percent"]) <= SPLIT_OK
             and un["free_support"] <= 0.05 and all(un[s]["patch_u"] >= 0.95 for s in "AB"))
    if un_ok and (best is None or un["score"] >= best["score"]):
        return {}, un, plain
    if best is not None:
        return best["params"], best, plain
    rows = [r for r in tr["rows"] if "error" not in r]
    r = min(rows, key=lambda r: abs(r["split_percent"]))
    return r["params"], r, plain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=["levelset", "density"], required=True)
    ap.add_argument("--config", type=Path, default=None, help="JSON of the run's settings, stored with the result")
    a = ap.parse_args()
    t0 = time.time()
    out_dir = ROOT / "results" / "hpo" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Work on a copy so the trim sweep writes next to the check, not the run.
    d = np.load(a.design)
    x_cut = (d["xbar"] >= 0.5).astype(float)
    np.savez_compressed(out_dir / "cut.npz", xbar=x_cut)
    t.base._init()

    tr = trim_2d(out_dir / "cut.npz")
    trim, r2, plain2 = choose_2d(tr)
    link = tp.narrowest_link(x_cut)

    plain3 = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())["plain"]

    # Modes A and B are identified by MAC against the design's OWN plate-model
    # modes when the run saved them (phi_a, phi_b); matching against another
    # design's modes picks the wrong modes for designs far from it.
    if "phi_a" in d and "phi_b" in d:
        own = [ph[0::3].reshape(2 * t.QX + 1, 2 * t.QY + 1)[:t.QX + 1, :t.QY + 1]
               for ph in (d["phi_a"], d["phi_b"])]
    else:
        own = None

    def run3d(x, label):
        o = t.evaluate(label, x, 2, True, 0.05, own if own is not None else t.refs_2d(x)[0])
        o["area_rel"] = o["score"] / plain3["score"]
        o["stress_rel"] = o["stress_score"] / plain3["stress_score"]
        return o

    tried = []
    x2 = x_cut * t.base.design_params(trim) if trim else x_cut
    tried.append(dict(trim=trim, **run3d(x2, "2d-trim")))
    if abs(tried[-1]["split_percent"]) > SPLIT_OK:
        cands = [{}] + [dict(xc=xc, hw=0.08, b=b) for xc in (0.3, 0.7, 0.9) for b in (0.02, 0.04)]
        for c in cands:
            if c == trim:
                continue
            x = x_cut * t.base.design_params(c) if c else x_cut
            tried.append(dict(trim=c, **run3d(x, str(c))))
    ok = [r for r in tried if abs(r["split_percent"]) <= SPLIT_OK]
    final = max(ok, key=lambda r: r["area_rel"]) if ok else min(tried, key=lambda r: abs(r["split_percent"]))

    res = {
        "name": a.name, "method": a.method,
        "config": json.loads(a.config.read_text()) if a.config else None,
        "plate_model": {"untrimmed_split": tr["untrimmed"]["split_percent"],
                        "untrimmed_area_rel": tr["untrimmed"]["score"] / plain2,
                        "trim": trim, "split": r2["split_percent"], "area_rel": r2["score"] / plain2},
        "link": link,
        "solid_fraction": float(x_cut.mean()),
        "final": {"trim": final["trim"], "split": final["split_percent"], "matched": bool(ok),
                  "area_rel": final["area_rel"], "stress_rel": final["stress_rel"],
                  "fA": final["A"]["freq_hz"], "fB": final["B"]["freq_hz"]},
        "tried_3d": [{"trim": r["trim"], "split": r["split_percent"], "area_rel": r["area_rel"],
                      "stress_rel": r["stress_rel"]} for r in tried],
        "seconds": time.time() - t0,
    }
    (out_dir / "check.json").write_text(json.dumps(res, indent=1, default=float))
    f = res["final"]
    print(f"{a.name}: 3D split {f['split']:+.2f}% ({'matched' if f['matched'] else 'NOT matched'})  "
          f"per volt x{f['area_rel']:.2f}  per stress x{f['stress_rel']:.2f}  "
          f"link {link.get('narrowest_link_elements')}  ({res['seconds'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
