"""Reviewer metrics for cut stator designs: 3D solid with piezo patches.

Each design is solved as in ``usm_3d.py --nz 2 --patches``: 27-node
hexahedra, two layers through the 0.2 m plate, a 0.05 m PZT-5A layer bonded
under the patch footprints, a quarter model with mirror conditions for the
push (A) and drag (B) classes.  The A and B modes are those with the largest
MAC against the design's own plate-model modes.  Everything is relative to
the plain plate solved the same way.  Per design:

a. f_A, f_B, split and mean frequency; P_s = |Q_s m_s| / lambda_s for the
   mass-normalised mode and the area P_A P_B, also rescaled to a common
   frequency f_ref (the notch baseline's mean frequency) with
   P_s ~ f_s^-2, i.e. P_A P_B ~ f^-4 (thickness scaling);
b. coupling c_s = Q_s^2 / lambda_s (~ k_s^2) and gear ratio g_s = |m_s / Q_s|,
   so P_s = c_s g_s: a gain in c is transduction, a gain in g is leverage.
   The blocked tip force per volt is ~ Q_s / m_s = 1 / g_s;
c. the PZT share of the modal strain energy, s_s = U_pzt / U, from element
   energies 0.5 u_e^T k_e u_e per block, and the advantage of one design
   over another when the modal damping is zeta_s = eta_m / 2 (1 + (r - 1) s_s)
   with r = eta_pzt / eta_m: the resonant output goes as P_s / zeta_s;
d. both modes driven at one frequency f: each keeps the fraction
   zeta / sqrt(zeta^2 + (f / f_s - 1)^2) of its resonant amplitude, f chosen
   to maximise the product, for modal Q = 1 / (2 zeta) of 100, 300 and 1000;
e. the nearest other mode of the same symmetry class (the class the same
   patch group excites), as a gap in percent above and below;
f. the minimum solid feature width: twice the distance transform on the
   medial axis of the solid, where the axis is a neck between opposite
   boundaries (the directions to the nearest boundary around it open by at
   least 125 degrees; the bisector of a right-angle corner opens by 90 and
   is left out), at a quarter-element resolution; also the solid run across
   the drag line y = 1 between holes.

Commands; 3D and full-resolution runs only through tools/field6/run_full.sh:

    python tools/field6/usm_metrics.py base          # plain, ours, notch, slits
    python tools/field6/usm_metrics.py slit-records  # re-run the slit search, keep every record (2D)
    python tools/field6/usm_metrics.py top5          # top-5 notch and slit designs, as cut, in 3D
    python tools/field6/usm_metrics.py slit-retune   # re-tune the eight slit lengths in 3D (costly)
    python tools/field6/usm_metrics.py slit-trim     # re-tune the slits by slit 1 alone, in 3D
    python tools/field6/usm_metrics.py cleanup PATH  # minimum-feature cleanup, 2D trim, 3D metrics
    python tools/field6/usm_metrics.py design PATH --name NAME
    python tools/field6/usm_metrics.py report        # tables from the saved results, no solves

The cleanup removes solid features narrower than three elements by a
morphological opening with a 3 x 3 square (``open``), or thickens them
until the opening keeps them (``thicken``); the tip and support pads and the
patches stay solid, detached pieces are dropped, and both keep the mirror
symmetry.  Each cleaned design is trimmed by usm_perf_trim.py's notch-pair
grid in the plate model and solved in 3D untrimmed and trimmed.

Writes results/metrics/*.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__" and sys.argv[1:2] == ["slit-records"]:
    import usm_param_baseline  # noqa: F401,E402  (2 BLAS threads per worker, before numpy loads)
import usm_3d as t  # noqa: E402

import numpy as np  # noqa: E402

ROOT = t.ROOT
OUT = ROOT / "results" / "metrics"
NZ, PATCH_T, N_MODES = 2, 0.05, 12
QS = (100, 300, 1000)               # modal quality factors for (d)
RS = (1, 3, 10, 30, 100)            # eta_pzt / eta_metal for (c)
TRIM_OURS = {"xc": 0.3, "hw": 0.08, "b": 0.02}   # the paper design's 3D trim
NOTCH_B = 0.36                      # the best notch design's depth, re-tuned in 3D
SLIT_MAX = np.array([22] * 5 + [27] * 3)          # slit length bounds, elements
SPLIT_OK = 0.5


# -- designs -------------------------------------------------------------------


def load_designs() -> dict:
    """plain, ours (paper design with its 3D trim), notch (depth re-tuned in 3D), slits."""
    b = t.base
    b._init()
    d = np.load(ROOT / "results/usm_perf2_full/design.npz")
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]["params"]
    return {
        "plain": b.design("plain", 0, 0),
        "ours": (d["xbar"] >= 0.5).astype(float) * b.design_params(TRIM_OURS),
        "notch": b.design_params(dict(perf, b=NOTCH_B)),
        "slits": (np.load(ROOT / "results/usm_param_baseline/best.npz")["xbar"] >= 0.5).astype(float),
    }


def slit_counts(p) -> np.ndarray:
    """Slit lengths (m) -> elements cut: element centres 0.01 + 0.02 k below the length."""
    return np.clip(np.ceil((np.asarray(p, float) - 0.01) / 0.02 - 1e-9), 0, None).astype(int)


def slit_design(n) -> np.ndarray:
    import usm_param_baseline as pb
    return pb.design(0.02 * np.asarray(n, float))


# -- 3D solve and per-mode quantities -------------------------------------------


def block_energies(solid, phi) -> list[float]:
    """Strain energy 0.5 u^T k u of each element block (layer) of the solid."""
    out, start = [], 0
    for (k0, _), mat, ne in solid.blocks:
        c = solid.node_map[solid.conn[start:start + ne]]
        dof = (3 * c[:, :, None] + np.arange(3)[None, None]).reshape(ne, 81)
        u = phi[dof]
        out.append(0.5 * mat["E"] * float(np.sum((u @ k0) * u)))
        start += ne
    return out


def plate_model(x):
    """The design's own plate-model modes (MAC references) and its plate-model numbers."""
    refs, r2 = t.refs_2d(x)
    pm = {"split_percent": r2["split_percent"], "fA": r2["A"]["freq_hz"], "fB": r2["B"]["freq_hz"],
          "P_A": r2["A"]["P"], "P_B": r2["B"]["P"], "score": r2["A"]["P"] * r2["B"]["P"]}
    return refs, pm


def solve3d(x, refs) -> dict:
    """Solve one cut design in 3D with patches; per-mode quantities for (a)-(e)."""
    t0 = time.time()
    solid = t.build(t.quarter(x), NZ, True, PATCH_T)
    K, M = solid.assemble()
    pa, pb = t.patch_masks()
    out = {"dofs": solid.n}
    for cls, ref in zip("AB", refs):
        vals, modes = t.solve(solid, K, M, cls, n_modes=N_MODES)
        macs = []
        for q in range(modes.shape[1]):
            w, ok = t.midplane_w(solid, modes[:, q])
            r = ref[ok]
            macs.append(float((w[ok] @ r) ** 2 / ((w[ok] @ w[ok]) * (r @ r) + 1e-300))
                        if vals[q] > 1.0 else 0.0)
        q = int(np.argmax(macs))
        phi = modes[:, q] / np.sqrt(modes[:, q] @ (M @ modes[:, q]))
        lam = float(vals[q])
        # patch charge: eps_xx + eps_yy at the patch layer's mid-plane, with polarity
        eps, conn = t.element_fields(solid, phi, 0, (0.0, 0.0, 0.0))
        ex = np.min(conn % solid.nxn, axis=1) // 2
        ey = np.min((conn // solid.nxn) % solid.nyn, axis=1) // 2
        pol = pa[ex, ey] * 1.0 if cls == "A" else pb[ex, ey]
        Q = float(pol @ (eps[:, 0] + eps[:, 1])) * t.DX * t.DX
        it, jt = 2 * t.QX, 2 * t.QY
        if cls == "A":
            m = float(t.node_uz(solid, phi, it, jt, t.H / 2))
        else:
            d = t.DX / 2
            f1 = t.node_uz(solid, phi, it, jt - 1, t.H / 2)
            f2 = t.node_uz(solid, phi, it, jt - 2, t.H / 2)
            m = float(-(8 * f1 - f2) / (6 * d))
        U = block_energies(solid, phi)
        f = np.sqrt(np.maximum(vals, 0.0)) / (2 * np.pi)
        others = np.array([f[k] for k in range(len(f)) if k != q and f[k] > 1.0])
        up, dn = others[others > f[q]], others[others < f[q]]
        out[cls] = dict(
            freq_hz=float(f[q]), lam=lam, mac=macs[q], position=q, Q=Q, tip=m,
            P=abs(Q * m) / lam, coupling=Q * Q / lam, gear=abs(m / Q),
            pzt_share=U[0] / sum(U), energy_check=sum(U) / (0.5 * lam),
            gap_up_percent=float(100 * (up.min() / f[q] - 1)) if len(up) else None,
            gap_down_percent=float(100 * (1 - dn.max() / f[q])) if len(dn) else None,
            class_freqs_hz=[float(v) for v in f])
    fa, fb = out["A"]["freq_hz"], out["B"]["freq_hz"]
    out["split_percent"] = 100 * (fb - fa) / (0.5 * (fa + fb))
    out["mean_freq_hz"] = 0.5 * (fa + fb)
    out["score"] = out["A"]["P"] * out["B"]["P"]
    out["seconds"] = time.time() - t0
    return out


# -- derived metrics -------------------------------------------------------------


def one_frequency(fa: float, fb: float, qm: float, n: int = 4001) -> dict:
    """(d): both modes driven at one frequency; the drive maximising the product."""
    zeta = 0.5 / qm
    f = np.linspace(min(fa, fb), max(fa, fb), n)
    FA = zeta / np.sqrt(zeta ** 2 + (f / fa - 1) ** 2)
    FB = zeta / np.sqrt(zeta ** 2 + (f / fb - 1) ** 2)
    k = int(np.argmax(FA * FB))
    return {"f_drive_hz": float(f[k]), "F_A": float(FA[k]), "F_B": float(FB[k]),
            "product": float(FA[k] * FB[k])}


def damping_factor(res: dict, r: float) -> float:
    """(c): zeta_A zeta_B / (eta_m / 2)^2 with zeta_s = eta_m / 2 (1 + (r - 1) s_s)."""
    return float(np.prod([1 + (r - 1) * res[s]["pzt_share"] for s in "AB"]))


def at_fref(res: dict, fref: float) -> float:
    """P_A P_B rescaled to frequency fref, P_s ~ f_s^-2."""
    return float(np.prod([res[s]["P"] * (res[s]["freq_hz"] / fref) ** 2 for s in "AB"]))


def nearest_gap(r: dict):
    g = [v for v in (r["gap_up_percent"], r["gap_down_percent"]) if v is not None]
    return min(g) if g else None


def relative(res: dict, plain: dict, fref: float) -> dict:
    """(a)-(e) of one design relative to the plain plate."""
    o = {"f_A": res["A"]["freq_hz"], "f_B": res["B"]["freq_hz"],
         "split_percent": res["split_percent"], "mean_freq_hz": res["mean_freq_hz"],
         "area_rel": res["score"] / plain["score"],
         "area_rel_at_fref": at_fref(res, fref) / at_fref(plain, fref)}
    for s in "AB":
        r, p = res[s], plain[s]
        o[s] = {"P_rel": r["P"] / p["P"],
                "P_rel_at_fref": r["P"] * r["freq_hz"] ** 2 / (p["P"] * p["freq_hz"] ** 2),
                "coupling_rel": r["coupling"] / p["coupling"],
                "gear_rel": r["gear"] / p["gear"],
                "blocked_force_rel": p["gear"] / r["gear"],
                "pzt_share": r["pzt_share"],
                "gap_up_percent": r["gap_up_percent"], "gap_down_percent": r["gap_down_percent"],
                "nearest_gap_percent": nearest_gap(r), "mac": r["mac"]}
    o["one_frequency"] = {str(qm): one_frequency(o["f_A"], o["f_B"], qm) for qm in QS}
    return o


def advantage(a: dict, b: dict, fref: float) -> dict:
    """Output-per-volt advantage of design a over design b under (a), (c) and (d)."""
    out = {"area": a["score"] / b["score"], "area_at_fref": at_fref(a, fref) / at_fref(b, fref)}
    out["damping"] = {str(r): out["area"] * damping_factor(b, r) / damping_factor(a, r) for r in RS}
    oa = {qm: one_frequency(a["A"]["freq_hz"], a["B"]["freq_hz"], qm)["product"] for qm in QS}
    ob = {qm: one_frequency(b["A"]["freq_hz"], b["B"]["freq_hz"], qm)["product"] for qm in QS}
    out["one_frequency"] = {str(qm): out["area"] * oa[qm] / ob[qm] for qm in QS}
    return out


# -- (f) feature width -----------------------------------------------------------


def feature_width(x, s: int = 4, angle: float = 125.0, report_below: float = 4.0) -> dict:
    """Minimum solid feature width, in elements, and where (see module notes, f).

    The design is upsampled s x s per element and padded with void (the plate's
    outside); d is the distance from each solid sub-pixel to the nearest void
    sub-pixel centre, so a bar n elements wide has 2 d / s = n on its axis.
    """
    from scipy import ndimage
    from skimage.morphology import medial_axis

    nx, ny = t.base.NX, t.base.NY
    m = np.asarray(x).reshape(nx, ny) >= 0.5
    up = np.pad(np.kron(m, np.ones((s, s), bool)), 1)
    d, (fi, fj) = ndimage.distance_transform_edt(up, return_indices=True)
    skel = medial_axis(up)
    I, J = np.nonzero(skel)
    # feature vectors (nearest void point - pixel) of the solid 3x3 neighbourhood
    V = np.full((len(I), 9, 2), np.nan)
    k = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = I + di, J + dj
            ok = up[ii, jj]
            V[ok, k, 0] = fi[ii[ok], jj[ok]] - ii[ok]
            V[ok, k, 1] = fj[ii[ok], jj[ok]] - jj[ok]
            k += 1
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    cos = np.einsum("nkc,nlc->nkl", V, V)
    widest = np.nanmin(np.where(np.isnan(cos), 1.0, cos).reshape(len(I), -1), axis=1)
    dd = d[I, J]
    neck = (widest <= np.cos(np.radians(angle))) & (dd >= 1.0)
    I, J, w = I[neck], J[neck], 2 * dd[neck] / s

    def xy(i, j):
        return [round(float(((i - 1) // s + 0.5) * 0.02), 3), round(float(((j - 1) // s + 0.5) * 0.02), 3)]

    k = int(np.argmin(w))
    out = {"min_width_elements": float(w[k]), "at_xy_m": xy(I[k], J[k]), "upsample": s}
    # every thin neck: connected runs of axis pixels thinner than report_below
    img = np.zeros(up.shape, bool)
    thin = w <= report_below
    img[I[thin], J[thin]] = True
    lab, n = ndimage.label(img, structure=np.ones((3, 3)))
    wmap = np.full(up.shape, np.inf)
    wmap[I, J] = w
    necks = []
    for c in range(1, n + 1):
        ii, jj = np.nonzero(lab == c)
        kk = int(np.argmin(wmap[ii, jj]))
        necks.append({"width_elements": float(wmap[ii[kk], jj[kk]]), "at_xy_m": xy(ii[kk], jj[kk]),
                      "axis_length_elements": round(len(ii) / s, 2)})
    out["necks_below"] = report_below
    out["necks"] = sorted(necks, key=lambda r: r["width_elements"])
    return out


def drag_line_run(x) -> dict:
    """Solid run across y = 1 (rows 49-50) in each column, where holes bound it on both sides."""
    nx, ny = t.base.NX, t.base.NY
    m = np.asarray(x).reshape(nx, ny) >= 0.5
    j0, j1 = ny // 2 - 1, ny // 2
    runs = []
    for i in range(nx):
        col = m[i]
        if not (col[j0] and col[j1]):
            continue
        lo, hi = j0, j1
        while lo > 0 and col[lo - 1]:
            lo -= 1
        while hi < ny - 1 and col[hi + 1]:
            hi += 1
        if lo > 0 and hi < ny - 1:
            runs.append((i, hi - lo + 1))
    if not runs:
        return {"bounded_columns": 0}
    wmin = min(w for _, w in runs)
    cols = [i for i, w in runs if w == wmin]
    spans, start = [], cols[0]
    for a, b in zip(cols, cols[1:] + [None]):
        if b != a + 1:   # contiguous columns at the minimum run -> one x range
            spans.append([round(start * 0.02, 2), round((a + 1) * 0.02, 2)])
            start = b
    return {"bounded_columns": len(runs), "min_run_elements": int(wmin),
            "min_run_x_ranges_m": spans, "n_columns_at_min": len(cols),
            "runs": {f"{(i + 0.5) * 0.02:.2f}": int(w) for i, w in runs}}


# -- commands --------------------------------------------------------------------


def _write(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def _base() -> dict:
    return json.loads((OUT / "base.json").read_text())


def _line(name: str, o: dict, plain: dict) -> str:
    return (f"{name:14s} f {o['A']['freq_hz']:6.1f}/{o['B']['freq_hz']:6.1f} split {o['split_percent']:+6.2f}%  "
            f"P_A x{o['A']['P'] / plain['A']['P']:.2f} P_B x{o['B']['P'] / plain['B']['P']:.2f} "
            f"area x{o['score'] / plain['score']:.2f}  MAC {o['A']['mac']:.3f}/{o['B']['mac']:.3f}  "
            f"{o['seconds']:.0f}s")


def full_record(x, refs=None) -> dict:
    """3D solve, plate-model numbers and feature widths of one design."""
    if refs is None:
        refs, pm = plate_model(x)
    else:
        pm = None
    r = solve3d(x, refs)
    if pm is not None:
        r["plate_model"] = pm
    r["feature"] = feature_width(x)
    r["drag_line_run"] = drag_line_run(x)
    return r


def cmd_base(a) -> None:
    ds = load_designs()
    raw = {}
    for name in ("plain", "notch", "ours", "slits"):
        raw[name] = full_record(ds[name])
        print(_line(name, raw[name], raw["plain"]), flush=True)
        _write("base_partial.json", raw)
    old = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())
    for s in "AB":   # same solve as usm_3d.py: P must agree
        print(f"check P_{s} plain: {raw['plain'][s]['P'] / old['plain'][s]['P']:.6f} of usm_3d.py's", flush=True)
    fref = raw["notch"]["mean_freq_hz"]
    res = {"f_ref_hz": fref, "raw": raw,
           "rel": {n: relative(raw[n], raw["plain"], fref) for n in raw},
           "ours_vs": {b: advantage(raw["ours"], raw[b], fref) for b in ("plain", "notch", "slits")}}
    _write("base.json", res)
    (OUT / "base_partial.json").unlink(missing_ok=True)
    report_base(res)


def slit_records_main(workers: int) -> None:
    """Re-run the Li-style slit search (seed 0, as usm_param_baseline.py) keeping every record."""
    from multiprocessing import Pool

    import usm_param_baseline as pb
    t0 = time.time()
    pb._init()
    rng = np.random.default_rng(0)
    starts = [np.arcsin(2 * rng.uniform(size=pb.N_PAR) - 1) for _ in range(pb.N_MC)]
    with Pool(workers, initializer=pb._init) as pool:
        mc = pool.map(pb._mc_job, starts)
        mc.sort(key=lambda m: m["J"])
        nm = pool.map(pb._nm_job, [m["z"] for m in mc[:pb.N_NM]])
    records = [(m["J"], m["z"], m["r"]) for m in mc]
    for run in nm:
        records += run["records"]
    feas = [rec for rec in records if "error" not in rec[2] and pb.b.perf_feasible(rec[2])
            and pb.violation(rec[2]) == 0.0]
    seen, rows = set(), []
    for J, z, r in sorted(feas, key=lambda rec: -rec[2]["score"]):
        p = pb.params_of(z)
        key = np.packbits(pb.design(p) >= 0.5).tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows.append({"params": [float(v) for v in p], "counts": slit_counts(p).tolist(),
                     "area_rel": r["score"] / pb._plain["score"], "split_percent": r["split_percent"],
                     "mean_freq_hz": 0.5 * (r["A"]["freq_hz"] + r["B"]["freq_hz"]),
                     "P_A_rel": r["A"]["P"] / pb._plain["A"]["P"], "P_B_rel": r["B"]["P"] / pb._plain["B"]["P"]})
    best = np.load(ROOT / "results/usm_param_baseline/best.npz")["params"]
    out = {"evaluations": len(mc) + sum(run["new_evals"] for run in nm), "n_feasible": len(feas),
           "n_distinct_feasible": len(rows), "reproduces_best": bool(np.allclose(rows[0]["params"], best)),
           "seconds": time.time() - t0, "top": rows[:20]}
    _write("slit_records.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "top"}, indent=1))
    for r in rows[:8]:
        print(f"area x{r['area_rel']:.3f} split {r['split_percent']:+.2f}% f {r['mean_freq_hz']:.1f} {r['counts']}")


def tune_depth(pr: dict, refs, plain: dict, step: float = 0.02, max_evals: int = 7) -> dict:
    """Re-tune a notch design's depth b in 3D to the smallest |split| (deeper notch: lower split)."""
    rows = {}

    def ev(b):
        b = round(b, 2)
        if b not in rows:
            o = solve3d(t.base.design_params(dict(pr, b=b)), refs)
            o["area_rel"] = o["score"] / plain["score"]
            rows[b] = o
            print(f"  b {b:.2f}: split {o['split_percent']:+.2f}%  area x{o['area_rel']:.2f}  "
                  f"f {o['mean_freq_hz']:.1f}", flush=True)
        return rows[b]

    b = round(pr["b"], 2)
    s0 = ev(b)["split_percent"]
    d = step if s0 > 0 else -step
    while len(rows) < max_evals and 0.0 < b + d <= 0.5:
        s_prev = rows[b]["split_percent"]
        b = round(b + d, 2)
        s = ev(b)["split_percent"]
        if np.sign(s) != np.sign(s_prev) or abs(s) >= abs(s_prev):
            break
    best = min(rows, key=lambda k: abs(rows[k]["split_percent"]))
    return {"as_cut_b": round(pr["b"], 2), "best_b": best,
            "sweep": {f"{k:.2f}": {"split_percent": v["split_percent"], "area_rel": v["area_rel"],
                                   "mean_freq_hz": v["mean_freq_hz"]} for k, v in sorted(rows.items())},
            "as_cut": rows[round(pr["b"], 2)], "tuned": rows[best]}


def cmd_top5(a) -> None:
    B = _base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    t.base._init()
    out = {"f_ref_hz": fref, "notch": [], "slits": []}
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())
    feas = sorted((r for r in perf["rows"] if t.base.perf_feasible(r)), key=lambda r: -r["score"])
    for rank, r in enumerate(feas[:5], 1):
        pr = r["params"]
        print(f"notch #{rank} {pr}: plate-model area x{r['score'] / perf['plain']['score']:.3f}", flush=True)
        if pr == perf["best"]["params"]:
            # the base notch design: its depth was swept in 3D (usm_3d.py --trim notch) and the
            # re-tuned depth is in base.json
            old = json.loads((ROOT / "results/usm_3d_trim_notch_nz2_pzt.json").read_text())["rows"]
            sweep = {f"{o['params']['b']:.2f}": {"split_percent": o["split_percent"], "area_rel": o["area_rel"],
                                                "mean_freq_hz": 0.5 * (o["A"]["freq_hz"] + o["B"]["freq_hz"])}
                     for o in old}
            best_b, tuned = NOTCH_B, dict(B["raw"]["notch"])
        else:
            refs, _ = plate_model(t.base.design_params(pr))
            tune = tune_depth(pr, refs, plain)
            sweep, best_b, tuned = tune["sweep"], tune["best_b"], tune["tuned"]
            tuned["feature"] = feature_width(t.base.design_params(dict(pr, b=best_b)))
        out["notch"].append({"rank": rank, "params": pr,
                             "plate_model_area_rel": r["score"] / perf["plain"]["score"],
                             "plate_model_split_percent": r["split_percent"],
                             "sweep": sweep, "best_b": best_b, "as_cut": sweep[f"{round(pr['b'], 2):.2f}"],
                             "tuned": relative(tuned, plain, fref), "tuned_raw": tuned,
                             "ours_vs_tuned": advantage(B["raw"]["ours"], tuned, fref)})
        _write("top5.json", out)
    path = OUT / "slit_records.json"
    if path.exists():
        recs = json.loads(path.read_text())["top"]
        n_best = slit_counts(np.load(ROOT / "results/usm_param_baseline/best.npz")["params"]).tolist()
        for rank, r in enumerate(recs[:5], 1):
            print(f"slits #{rank} {r['counts']}: plate-model area x{r['area_rel']:.3f}", flush=True)
            if r["counts"] == n_best:   # the base slit design, solved in base.json
                o = dict(B["raw"]["slits"])
            else:
                x = slit_design(r["counts"])
                refs, _ = plate_model(x)
                o = solve3d(x, refs)
                o["feature"] = feature_width(x)
            print(_line(f"slits #{rank}", o, plain), flush=True)
            out["slits"].append({"rank": rank, "counts": r["counts"],
                                 "plate_model_area_rel": r["area_rel"],
                                 "plate_model_split_percent": r["split_percent"],
                                 "as_cut": relative(o, plain, fref), "raw": o,
                                 "ours_vs": advantage(B["raw"]["ours"], o, fref)})
            _write("top5.json", out)
    else:
        print("no slit_records.json: run slit-records first; slit designs skipped", flush=True)
    report_top5(out)


def cmd_slit_retune(a) -> None:
    """(g): +-1, +-2 elements per slit, then combine the best moves, until |split| <= 0.5 %."""
    B = _base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    t.base._init()
    best = np.load(ROOT / "results/usm_param_baseline/best.npz")
    n0 = slit_counts(best["params"])
    x0 = slit_design(n0)
    assert np.array_equal(x0 >= 0.5, best["xbar"] >= 0.5), "slit counts do not reproduce best.npz"
    refs, pm = plate_model(x0)
    cache, log = {}, []

    def ev(n, tag):
        n = tuple(int(v) for v in n)
        x = slit_design(n)
        key = np.packbits(x >= 0.5).tobytes()
        if key not in cache:
            o = solve3d(x, refs)
            o["area_rel"] = o["score"] / plain["score"]
            cache[key] = (n, o)
            log.append({"counts": list(n), "tag": tag, "split_percent": o["split_percent"],
                        "area_rel": o["area_rel"], "mean_freq_hz": o["mean_freq_hz"]})
            print(f"{len(log):3d} {tag:18s} {list(n)}: split {o['split_percent']:+.2f}%  "
                  f"area x{o['area_rel']:.3f}  f {o['mean_freq_hz']:.1f}", flush=True)
        return cache[key]

    def rank(o):   # |split| down to the target, then the area
        return (max(abs(o["split_percent"]) - SPLIT_OK, 0.0), -o["score"])

    cur, o = ev(n0, "start")
    budget, rounds = a.budget, []
    for rnd in range(3):
        if abs(o["split_percent"]) <= SPLIT_OK or len(log) >= budget:
            break
        steps = (-2, -1, 1, 2) if rnd == 0 else (-1, 1)
        singles = {}
        for i in range(8):
            for dl in steps:
                n = np.array(cur)
                n[i] += dl
                if 0 <= n[i] <= SLIT_MAX[i] and len(log) < budget:
                    singles[(i, dl)] = ev(n, f"r{rnd} slit{i}{dl:+d}")[1]
        # combine: linear model of the split and log area in the single moves
        ds = {k: v["split_percent"] - o["split_percent"] for k, v in singles.items()}
        da = {k: np.log(v["score"] / o["score"]) for k, v in singles.items()}
        cands = []
        for size in (2, 3):
            for slits in itertools.combinations(range(8), size):
                for dls in itertools.product(steps, repeat=size):
                    ks = list(zip(slits, dls))
                    if all(k in ds for k in ks):
                        s = o["split_percent"] + sum(ds[k] for k in ks)
                        cands.append((abs(s), -sum(da[k] for k in ks), ks, s))
        ok = sorted([c for c in cands if c[0] <= 0.3], key=lambda c: c[1])[:3]
        closest = sorted(cands)[:1]
        tried = []
        for c in ok + closest:
            n = np.array(cur)
            for i, dl in c[2]:
                n[i] += dl
            if len(log) < budget:
                tried.append((c, ev(n, f"r{rnd} combo")))
        pool = [v for v in cache.values()]
        nb, ob = min(pool, key=lambda v: rank(v[1]))
        rounds.append({"round": rnd, "from": list(cur), "split_from": o["split_percent"],
                       "single_effects": {f"slit{i}{dl:+d}": ds[(i, dl)] for i, dl in ds},
                       "combos_predicted": [{"moves": [[int(i), int(dl)] for i, dl in c[2]],
                                             "predicted_split": c[3],
                                             "split_percent": r[1]["split_percent"]} for c, r in tried],
                       "best": list(nb), "best_split": ob["split_percent"]})
        if rank(ob) >= rank(o):
            break
        cur, o = nb, ob
    x = slit_design(cur)
    o = dict(o)
    o["feature"] = feature_width(x)
    o["plate_model"] = plate_model(x)[1]
    res = {"start": list(map(int, n0)), "start_split_percent": log[0]["split_percent"],
           "start_area_rel": log[0]["area_rel"], "final": list(cur), "final_params_m": (0.02 * np.array(cur)).tolist(),
           "evaluations": len(log), "reached_target": abs(o["split_percent"]) <= SPLIT_OK,
           "final_rel": relative(o, plain, fref), "final_raw": o,
           "ours_vs_final": advantage(B["raw"]["ours"], o, fref), "rounds": rounds, "log": log}
    np.savez_compressed(OUT / "slits_retuned.npz", xbar=x, counts=np.array(cur))
    _write("slit_retune.json", res)
    print(f"slits re-tuned in {len(log)} 3D evaluations: {list(n0)} -> {list(cur)}  split "
          f"{log[0]['split_percent']:+.2f}% -> {o['split_percent']:+.2f}%  area x{log[0]['area_rel']:.3f} -> "
          f"x{o['area_rel']:.3f}; ours vs re-tuned slits x{res['ours_vs_final']['area']:.2f}")


def cmd_slit_trim(a) -> None:
    """(g) as a one-parameter trim, as the notches are trimmed by depth: slit 1 (x = 0.45 m).

    Round 0 of ``slit-retune`` (results/metrics/slit_retune_round0.json) found
    slit 1 the strongest handle on the split; shorten it by 3 and 4 elements,
    and by 5 if the split has not changed sign, and keep the smallest |split|.
    """
    B = _base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    t.base._init()
    best = np.load(ROOT / "results/usm_param_baseline/best.npz")
    n0 = slit_counts(best["params"])
    x0 = slit_design(n0)
    assert np.array_equal(x0 >= 0.5, best["xbar"] >= 0.5), "slit counts do not reproduce best.npz"
    refs, _ = plate_model(x0)
    r0_path = OUT / "slit_retune_round0.json"
    r0 = json.loads(r0_path.read_text()) if r0_path.exists() else None
    rows, full = {0: {"split_percent": B["raw"]["slits"]["split_percent"],
                      "area_rel": B["raw"]["slits"]["score"] / plain["score"],
                      "mean_freq_hz": B["raw"]["slits"]["mean_freq_hz"], "from": "base"}}, {}
    for r in (r0 or {}).get("singles", []):
        if r["tag"].startswith("r0 slit1"):
            rows[r["counts"][1] - int(n0[1])] = {k: r[k] for k in ("split_percent", "area_rel", "mean_freq_hz")}
            rows[r["counts"][1] - int(n0[1])]["from"] = "round 0"

    def ev(k):
        n = n0.copy()
        n[1] += k
        x = slit_design(n)
        o = solve3d(x, refs)
        o["area_rel"] = o["score"] / plain["score"]
        full[k] = (n, x, o)
        rows[k] = {"split_percent": o["split_percent"], "area_rel": o["area_rel"],
                   "mean_freq_hz": o["mean_freq_hz"], "from": "trim"}
        print(f"slit 1 {k:+d} ({n[1]} elements, {0.02 * n[1]:.2f} m): split {o['split_percent']:+.2f}%  "
              f"area x{o['area_rel']:.3f}  f {o['mean_freq_hz']:.1f}", flush=True)
        return o["split_percent"]

    s3, s4 = ev(-3), ev(-4)
    if s3 < 0 and s4 < 0:
        ev(-5)
    kbest = min(rows, key=lambda k: abs(rows[k]["split_percent"]))
    if kbest not in full:
        ev(kbest)
    n, x, o = full[kbest]
    o = dict(o)
    o["feature"] = feature_width(x)
    o["drag_line_run"] = drag_line_run(x)
    o["plate_model"] = plate_model(x)[1]
    n_r0 = len(r0["singles"]) + 1 if r0 else 0
    res = {"handle": "slit 1, from the long edge at x = 0.45 m (strongest in round 0)",
           "start_counts": n0.tolist(), "final_counts": n.tolist(), "final_params_m": (0.02 * n).tolist(),
           "slit1_change_elements": int(kbest),
           "sweep_slit1": {f"{k:+d}": v for k, v in sorted(rows.items())},
           "evaluations_3d": {"round0": n_r0, "trim": len(full), "total": n_r0 + len(full)},
           "round0_split_change_percent": r0["split_change_percent"] if r0 else None,
           "final_rel": relative(o, plain, fref), "final_raw": o,
           "ours_vs_final": advantage(B["raw"]["ours"], o, fref)}
    np.savez_compressed(OUT / "slits_retuned.npz", xbar=x, counts=n)
    _write("slit_retune.json", res)
    print(f"slits re-tuned: slit 1 {kbest:+d} elements, {n0.tolist()} -> {n.tolist()}; split "
          f"{rows[0]['split_percent']:+.2f}% -> {o['split_percent']:+.2f}%, area x{rows[0]['area_rel']:.3f} -> "
          f"x{o['area_rel']:.3f}; 3D evaluations {res['evaluations_3d']}; "
          f"ours vs re-tuned slits x{res['ours_vs_final']['area']:.2f}", flush=True)
    report_one("slits-rt", res["final_rel"], o)


def cmd_design(a) -> None:
    B = _base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    t.base._init()
    x = (np.load(a.path)["xbar"] >= 0.5).astype(float)
    r = full_record(x)
    print(_line(a.name, r, plain), flush=True)
    res = {"path": str(a.path), "f_ref_hz": fref, "raw": r, "rel": relative(r, plain, fref),
           "vs": {b: advantage(r, B["raw"][b], fref) for b in ("plain", "ours", "notch", "slits")}}
    _write(f"{a.name}.json", res)
    report_one(a.name, res["rel"], r)


# -- minimum-feature cleanup -------------------------------------------------------

SE3 = np.ones((3, 3), bool)
TRIM_GRID = [dict(xc=float(xc), hw=float(hw), b=float(dep))        # usm_perf_trim.py's grid
             for xc in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1) for hw in (0.04, 0.08)
             for dep in np.round(np.arange(0.02, 0.2001, 0.02), 2)]
_LIMITS: list = []


def _finish(m):
    """Frozen regions (tip and support pads, patches) solid; drop detached pieces."""
    from scipy import ndimage
    keep = t.base._ctx["keep"].reshape(t.base.NX, t.base.NY)
    m = m | keep
    lab, n = ndimage.label(m, structure=SE3)
    if n > 1:
        m = (lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))) | keep
    return m, int(n)


def clean_open(x):
    """Remove solid features narrower than 3 elements: opening by a 3 x 3 square, the
    plate's outside counted as void (a symmetric operation: mirror symmetry is kept)."""
    from scipy import ndimage
    return _finish(ndimage.binary_opening(np.asarray(x).reshape(t.base.NX, t.base.NY) >= 0.5,
                                          structure=SE3, border_value=0))


def clean_thicken(x, max_iter=4):
    """Thicken instead: grow what a 3 x 3 opening would remove by one element, until it removes nothing."""
    from scipy import ndimage
    m = np.asarray(x).reshape(t.base.NX, t.base.NY) >= 0.5
    for _ in range(max_iter):
        thin = m & ~ndimage.binary_opening(m, structure=SE3, border_value=0)
        if not thin.any():
            break
        m = m | ndimage.binary_dilation(thin, structure=SE3)
    return _finish(m)


def _trim_init(path):
    from threadpoolctl import threadpool_limits
    _LIMITS.append(threadpool_limits(2))
    import usm_perf_trim as pt
    pt._init(path)


def _trim_job(params):
    import usm_perf_trim as pt
    return pt._job(params)


def _summary2d(r, plain2):
    if "error" in r:
        return {"error": r["error"]}
    return {"split_percent": r["split_percent"], "area_rel": r["score"] / plain2["score"],
            "f_A": r["A"]["freq_hz"], "f_B": r["B"]["freq_hz"],
            "P_A_rel": r["A"]["P"] / plain2["A"]["P"], "P_B_rel": r["B"]["P"] / plain2["B"]["P"],
            "free_support": r["free_support"], "patch_u": [r["A"]["patch_u"], r["B"]["patch_u"]],
            "feasible": bool(t.base.perf_feasible(r))}


def cmd_cleanup(a) -> None:
    """Minimum-feature cleanup of a cut design: open (remove) or thicken the sub-3-element
    features, re-run the 2D notch-pair trim (usm_perf_trim.py's grid and choice), then
    solve the cleaned designs in 3D with patches."""
    from multiprocessing import Pool
    B = _base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    b = t.base
    b._init()
    name = a.name or a.path.parent.name
    m0 = np.load(a.path)["xbar"].reshape(b.NX, b.NY) >= 0.5
    x0 = m0.ravel().astype(float)
    plain2 = b.perf_eval(b.design("plain", 0, 0))
    res = {"design": str(a.path), "f_ref_hz": fref, "structuring_element": "3 x 3 elements",
           "trim_grid": "xc 0.1-1.1 step 0.2, hw 0.04/0.08, b 0.02-0.20 step 0.02 (usm_perf_trim.py)",
           "original": {"feature": feature_width(x0), "drag_line_run": drag_line_run(x0),
                        "plate_model_untrimmed": _summary2d(b.perf_eval(x0), plain2),
                        "solid_fraction": float(x0.mean())},
           "variants": {}}
    staged = {}
    for var, fn in (("open", clean_open), ("thicken", clean_thicken)):
        m, pieces = fn(x0)
        xc = m.ravel().astype(float)
        path = OUT / f"cleanup_{name}_{var}.npz"
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, xbar=xc)
        un = b.perf_eval(xc)
        with Pool(a.workers, initializer=_trim_init, initargs=(str(path),)) as pool:
            rows = pool.map(_trim_job, TRIM_GRID)
        good = [r for r in rows if "error" not in r]
        ok = [r for r in good if b.perf_feasible(r)]
        best = max(ok, key=lambda r: r["score"]) if ok else min(good, key=lambda r: abs(r["split_percent"]))
        xt = xc * b.design_params(best["params"])
        np.savez_compressed(path, xbar=xc, xbar_trimmed=xt, trim=json.dumps(best["params"]))
        print(f"{var}: removed {int((m0 & ~m).sum())} added {int((m & ~m0).sum())} elements, pieces before "
              f"dropping detached ones {pieces}; 2D untrimmed split {un['split_percent']:+.2f}% area "
              f"x{un['score'] / plain2['score']:.2f}; {len(ok)}/{len(rows)} trims feasible, best "
              f"{best['params']} split {best['split_percent']:+.2f}% area x{best['score'] / plain2['score']:.2f}",
              flush=True)
        staged[var] = (m, xc, xt, best)
        res["variants"][var] = {
            "npz": str(path.relative_to(ROOT)), "elements_removed": int((m0 & ~m).sum()),
            "elements_added": int((m & ~m0).sum()), "solid_fraction": float(xc.mean()),
            "pieces_before_dropping_detached": pieces,
            "mirror_symmetric": bool(np.array_equal(m, m[::-1]) and np.array_equal(m, m[:, ::-1])),
            "plate_model_untrimmed": _summary2d(un, plain2),
            "trim_feasible": bool(ok), "n_trims_feasible": len(ok), "trim": best["params"],
            "plate_model_trimmed": _summary2d(best, plain2),
            "trim_rows": [dict(params=r["params"], **{k: v for k, v in _summary2d(r, plain2).items()
                                                      if k in ("split_percent", "area_rel", "feasible", "error")})
                          for r in rows]}
    for var, (m, xc, xt, best) in staged.items():   # 3D after the 2D pools
        v = res["variants"][var]
        for tag, x in (("untrimmed", xc), ("trimmed", xt)):
            r = full_record(x)
            print(_line(f"{var} {tag}", r, plain), flush=True)
            v[f"3d_{tag}"] = relative(r, plain, fref)
            v[f"3d_{tag}_raw"] = r
        v["vs_3d_trimmed"] = {k: advantage(v["3d_trimmed_raw"], B["raw"][k], fref)
                              for k in ("ours", "notch", "slits")}
        _write(f"cleanup_{name}.json", res)
    report_cleanup(res)


# -- reports ---------------------------------------------------------------------


def report_cleanup(res: dict) -> None:
    o = res["original"]
    print(f"cleanup of {res['design']}: original min width {o['feature']['min_width_elements']:.2f} el; "
          f"2D untrimmed split {o['plate_model_untrimmed']['split_percent']:+.2f}%")
    for var, v in res["variants"].items():
        print(f"{var}: -{v['elements_removed']} +{v['elements_added']} elements, trim {v['trim']} "
              f"(2D split {v['plate_model_trimmed']['split_percent']:+.2f}%, feasible {v['trim_feasible']})")
        for tag in ("untrimmed", "trimmed"):
            if f"3d_{tag}" in v:
                report_one(f"{var[:4]}-{tag[:4]}", v[f"3d_{tag}"], v[f"3d_{tag}_raw"])
        if "vs_3d_trimmed" in v:
            print("   vs " + "  ".join(f"{k}: area x{adv['area']:.2f} @fref x{adv['area_at_fref']:.2f}"
                                       for k, adv in v["vs_3d_trimmed"].items()))


def report_one(name: str, o: dict, raw: dict) -> None:
    fw = raw["feature"]
    print(f"{name:10s} f {o['f_A']:6.1f}/{o['f_B']:6.1f} split {o['split_percent']:+6.2f}% fbar {o['mean_freq_hz']:6.1f} | "
          f"P x{o['A']['P_rel']:.2f}/{o['B']['P_rel']:.2f} area x{o['area_rel']:.2f} (@fref x{o['area_rel_at_fref']:.2f}) | "
          f"c x{o['A']['coupling_rel']:.2f}/{o['B']['coupling_rel']:.2f} gear x{o['A']['gear_rel']:.2f}/{o['B']['gear_rel']:.2f} "
          f"Fblk x{o['A']['blocked_force_rel']:.2f}/{o['B']['blocked_force_rel']:.2f} | "
          f"PZT share {o['A']['pzt_share']:.3f}/{o['B']['pzt_share']:.3f} | "
          f"gap {o['A']['nearest_gap_percent']:.1f}/{o['B']['nearest_gap_percent']:.1f}% | "
          f"1-freq Q100/300/1000 " + "/".join(f"{o['one_frequency'][str(q)]['product']:.2f}" for q in QS)
          + f" | width {fw['min_width_elements']:.2f} el at {fw['at_xy_m']}")


def report_base(res: dict) -> None:
    print(f"\nf_ref = {res['f_ref_hz']:.2f} Hz (notch mean frequency)")
    for n, o in res["rel"].items():
        report_one(n, o, res["raw"][n])
    for b, adv in res["ours_vs"].items():
        print(f"ours vs {b:6s} area x{adv['area']:.2f} @fref x{adv['area_at_fref']:.2f} | damping r="
              + " ".join(f"{r}:x{adv['damping'][str(r)]:.2f}" for r in RS) + " | one frequency Q="
              + " ".join(f"{q}:x{adv['one_frequency'][str(q)]:.2f}" for q in QS))
    run = res["raw"]["ours"]["drag_line_run"]
    print(f"ours: solid run across y = 1 between holes: min {run.get('min_run_elements')} elements at x "
          f"{run.get('min_run_x_ranges_m')}; necks <= 4 el: {res['raw']['ours']['feature']['necks'][:6]}")


def report_top5(out: dict) -> None:
    for fam in ("notch", "slits"):
        for r in out[fam]:
            o = r["tuned"] if fam == "notch" else r["as_cut"]
            extra = (f" b {r['params']['b']:.2f}->{r['best_b']:.2f} (as cut: split "
                     f"{r['as_cut']['split_percent']:+.2f}%, area x{r['as_cut']['area_rel']:.2f})"
                     if fam == "notch" else "")
            print(f"{fam} #{r['rank']}: plate x{r['plate_model_area_rel']:.2f} -> 3D area x{o['area_rel']:.2f} "
                  f"(@fref x{o['area_rel_at_fref']:.2f}) split {o['split_percent']:+.2f}% fbar {o['mean_freq_hz']:.1f}"
                  + extra)


def cmd_report(a) -> None:
    if (OUT / "base.json").exists():
        report_base(_base())
    if (OUT / "top5.json").exists():
        report_top5(json.loads((OUT / "top5.json").read_text()))
    if (OUT / "slit_retune.json").exists():
        r = json.loads((OUT / "slit_retune.json").read_text())
        print(f"slit trim: {r['start_counts']} -> {r['final_counts']}, 3D evaluations {r['evaluations_3d']}; "
              f"slit 1 sweep {r['sweep_slit1']}")
        report_one("slits-rt", r["final_rel"], r["final_raw"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("base")
    p = sub.add_parser("slit-records")
    p.add_argument("--workers", type=int, default=6)
    sub.add_parser("top5")
    p = sub.add_parser("slit-retune")
    p.add_argument("--budget", type=int, default=70)
    sub.add_parser("slit-trim")
    p = sub.add_parser("cleanup")
    p.add_argument("path", type=Path)
    p.add_argument("--name", default=None, help="defaults to the design's run directory name")
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("design")
    p.add_argument("path", type=Path)
    p.add_argument("--name", required=True)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "slit-records":
        slit_records_main(a.workers)
    else:
        {"base": cmd_base, "top5": cmd_top5, "slit-retune": cmd_slit_retune, "slit-trim": cmd_slit_trim,
         "cleanup": cmd_cleanup, "design": cmd_design, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
