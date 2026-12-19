"""Trim an optimised stator, as cut, to equal frequencies with one notch pair.

The level-set design is optimised on a smooth plate; cut at xbar = 0.5 its
split moves (``usm_crisp.py``).  A stator maker closes the last split by
trimming.  This applies the hand-tuned baseline's own trim, side notches on
both long edges at x = 1.2 +- xc, half-width hw, depth b
(``usm_slot_baseline.design_params``), to the *cut* design, sweeps them, and
scores every trimmed design with the baseline's performance metric.  It also
reports the narrowest solid link of the cut design by erosion.

    python tools/field6/usm_perf_trim.py results/usm_perf2_full/design.npz [--workers 6]

Writes ``<run>/trim.json`` and prints the best feasible trimmed design.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402  (sets 2 BLAS threads per worker)

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

_base: dict = {}


def _init(path):
    b._init()
    d = np.load(path)
    _base["x"] = (d["xbar"] >= 0.5).astype(float)


def _job(params):
    x = _base["x"] * b.design_params(params)
    try:
        r = b.perf_eval(x)
    except Exception as exc:  # noqa: BLE001
        return dict(params=params, error=str(exc))
    return dict(params=params, **r)


def narrowest_link(x: np.ndarray) -> dict:
    """Erode the cut plate by k elements; the k at which it first splits."""
    solid = x.reshape(b.NX, b.NY).astype(bool)
    n0 = ndimage.label(solid, structure=np.ones((3, 3)))[1]
    for k in range(1, 8):
        er = ndimage.binary_erosion(solid, iterations=k, border_value=1)
        n = ndimage.label(er, structure=np.ones((3, 3)))[1]
        if n > n0:
            return {"pieces": int(n0), "splits_at_erosion": k,
                    "narrowest_link_elements": 2 * k - 1, "element_m": b.LX / b.NX}
    return {"pieces": int(n0), "splits_at_erosion": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    path = Path(a.design)
    _init(path)
    plain = b.perf_eval(b.design("plain", 0, 0))
    untrimmed = b.perf_eval(_base["x"])
    link = narrowest_link(_base["x"])
    jobs = [dict(xc=float(xc), hw=float(hw), b=float(dep))
            for xc in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1)
            for hw in (0.04, 0.08)
            for dep in np.round(np.arange(0.02, 0.2001, 0.02), 2)]
    with Pool(a.workers, initializer=_init, initargs=(path,)) as pool:
        rows = pool.map(_job, jobs)
    ok = [r for r in rows if "error" not in r and b.perf_feasible(r)]
    rel = lambda r: r["score"] / plain["score"]  # noqa: E731
    best = max(ok, key=rel) if ok else None
    out = {"plain": plain, "untrimmed": untrimmed, "link": link,
           "n": len(rows), "n_feasible": len(ok), "best": best, "rows": rows}
    (path.parent / "trim.json").write_text(json.dumps(out, indent=1, default=float))

    def line(tag, r):
        return (f"{tag}: split {r['split_percent']:+.2f}%  free support {r['free_support']:.3f}  "
                f"u {r['A']['patch_u']:.3f}/{r['B']['patch_u']:.3f}  "
                f"f {r['A']['freq_hz']:.1f}/{r['B']['freq_hz']:.1f} Hz  "
                f"P_A x{r['A']['P'] / plain['A']['P']:.3f}  P_B x{r['B']['P'] / plain['B']['P']:.3f}  "
                f"score x{rel(r):.3f}  solid {r['solid_fraction']:.3f}")

    print(f"cut design: {link}")
    print(line("untrimmed", untrimmed))
    print(f"{len(ok)}/{len(rows)} trimmed designs feasible")
    if best:
        print(line(f"best trim {best['params']}", best))
        for r in sorted(ok, key=rel, reverse=True)[1:4]:
            print(line(f"  next {r['params']}", r))


if __name__ == "__main__":
    main()
