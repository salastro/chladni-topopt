"""Level set against SIMP on the stator, at a matched minimum feature size, as cut.

Every topology-optimised design (level set or density) goes through the same
steps:

1. cut at xbar >= 0.5; measure the narrowest solid feature
   (``usm_metrics.feature_width``) and the narrowest void slit
   (:func:`void_width`, the same medial-axis measure on the void, with the
   plate's outside counted as void);
2. minimum-feature cleanup, the same for every design: METRICS's
   ``clean_open`` (remove solid features narrower than 3 elements) or
   ``clean_thicken`` (thicken them to 3), then :func:`fill_thin_void`
   (close void slits one element wide, so slits are >= 2 elements, as the
   parametric-slit baseline's); the pads and patches stay solid, detached
   pieces are dropped, mirror symmetry is kept;
3. 2D trim: a notch pair into the outermost solid along each long side
   (:func:`trim_mask`; on a design with its outline intact this is exactly
   ``usm_slot_baseline.design_params``), over ``usm_perf_trim.py``'s grid,
   chosen as ``usm_check_design.py`` does (untrimmed if feasible and at
   least as good, else the best feasible trim, else the smallest split);
4. 3D solid with PZT patches (``usm_metrics.solve3d``: nz = 2, quarter model,
   modes picked by MAC against the design's OWN plate-model modes); if the
   3D split exceeds 0.5 %, re-trim by defect correction: predict each 2D
   trim's 3D split as its 2D split plus the last measured 3D - 2D bias, solve
   the best predicted trim in 3D, up to three rounds; keep the matched design
   with the most output, else the smallest split;
5. METRICS's metrics relative to the plain plate solved the same way
   (``results/metrics/base.json``): output per volt, P_A, P_B, area at the
   common frequency, coupling and gear, PZT share, one-frequency drive,
   nearest mode gap, and the advantage over the notch, slit and paper designs.

In the 2D steps the modes are identified by MAC against the design's own
saved modes (``phi_a``, ``phi_b``), not ``usm_slot_baseline``'s default
references, which belong to another design.

Commands (3D work only through tools/field6/run_full.sh):

    python tools/field6/usm_simp_eval.py design NAME PATH [--variants open thicken]
    python tools/field6/usm_simp_eval.py report     # table + figure from the saved results

Writes results/metrics/simp_<NAME>.json, results/metrics/simp_compare.json and
results/metrics/simp_compare.png.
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
import usm_metrics as um  # noqa: E402  (imports usm_3d, usm_slot_baseline)
import usm_patch_common as pc  # noqa: E402

import numpy as np  # noqa: E402

t = um.t
b = t.base
ROOT = t.ROOT
OUT = ROOT / "results" / "metrics"
SPLIT_OK = 0.5
# The 2D steps use the plate model the designs were optimised in.
LAMINATE = dict(reference="neutral", shear_lag=0.05)
BARE = dict(reference="off")  # --laminate off: the paper's bare-plate model
DESIGNS = {  # name -> (label, design.npz, method, outline)
    "ls_bare": ("level set (paper design)", "results/usm_perf2_full/design.npz", "level set", "fixed"),
    "simp_fixed_bare": ("SIMP, same plate model", "results/usm_simp_fixed_bare/design.npz", "SIMP", "fixed"),
    "ls_paper": ("level set, outline fixed", "results/usm_patch_full/design.npz", "level set", "fixed"),
    "ls_live": ("level set, outline free", "results/usm_ls_live_full/design.npz", "level set", "free"),
    "simp_fixed": ("SIMP, outline fixed", "results/usm_simp_fixed/design.npz", "SIMP", "fixed"),
    "simp_free": ("SIMP, outline free", "results/usm_simp_free/design.npz", "SIMP", "free"),
    "simp_free_x05": ("SIMP, outline free, start 0.5", "results/usm_simp_free_x05/design.npz", "SIMP", "free"),
}

# -- feature measures and cleanup ----------------------------------------------------


def void_width(x, s: int = 4, angle: float = 125.0, report_below: float = 3.0, margin: int = 6) -> dict:
    """Narrowest void slit, in elements: ``feature_width``'s medial-axis neck
    measure applied to the void, with ``margin`` elements of void outside the
    plate (so a notch open to the edge is measured across, not along)."""
    from scipy import ndimage
    from skimage.morphology import medial_axis

    nx, ny = b.NX, b.NY
    void = np.asarray(x).reshape(nx, ny) < 0.5
    M = margin * s
    up = np.pad(np.kron(void, np.ones((s, s), bool)), M, constant_values=True)
    up = np.pad(up, 1, constant_values=False)  # a solid frame far outside, for the transform
    d, (fi, fj) = ndimage.distance_transform_edt(up, return_indices=True)
    skel = medial_axis(up)
    inside = np.zeros_like(up)
    inside[1 + M:1 + M + nx * s, 1 + M:1 + M + ny * s] = True
    I, J = np.nonzero(skel & inside)
    if len(I) == 0:
        return {"min_width_elements": None, "necks": []}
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
    if len(w) == 0:
        return {"min_width_elements": None, "necks": []}

    def xy(i, j):
        return [round(float(((i - 1 - M) // s + 0.5) * 0.02), 3), round(float(((j - 1 - M) // s + 0.5) * 0.02), 3)]

    k = int(np.argmin(w))
    out = {"min_width_elements": float(w[k]), "at_xy_m": xy(I[k], J[k]), "upsample": s}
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


def fill_thin_void(m: np.ndarray, max_iter: int = 6) -> np.ndarray:
    """Close void slits one element wide: a void element with solid on both
    sides along x, or along y, becomes solid (the plate's outside counts as
    void).  Symmetric, so the mirror symmetry is kept."""
    m = m.copy()
    for _ in range(max_iter):
        p = np.pad(m, 1, constant_values=False)
        lr = p[:-2, 1:-1] & p[2:, 1:-1]
        ud = p[1:-1, :-2] & p[1:-1, 2:]
        add = ~m & (lr | ud)
        if not add.any():
            break
        m |= add
    return m


def cleanup(x, variant: str):
    """The same cleanup for every design: METRICS's solid cleanup, then close 1-element slits."""
    fn = {"open": um.clean_open, "thicken": um.clean_thicken}[variant]
    m, pieces = fn(x)
    m = fill_thin_void(m)
    m, pieces2 = um._finish(m)
    return m.ravel().astype(float), int(max(pieces, pieces2))


# -- trim into the outermost solid -------------------------------------------------


def trim_mask(x, params: dict) -> np.ndarray:
    """1 = keep, 0 = cut: a notch pair at x = 1.2 +- xc, half-width hw, cut b deep
    from the outermost solid element of each column along both long sides
    (``usm_slot_baseline.design_params``'s side notches when the outline is
    intact).  Pads and patches are never cut."""
    if not params or params.get("b", 0) <= 0:
        return np.ones(b.NX * b.NY)
    xc, hw, dep = params["xc"], params["hw"], params["b"]
    m = np.asarray(x).reshape(b.NX, b.NY) >= 0.5
    keep = b._ctx["keep"].reshape(b.NX, b.NY)
    cx = 0.01 + 0.02 * np.arange(b.NX)
    cols = ((cx > b.LX / 2 + xc - hw) & (cx < b.LX / 2 + xc + hw)) | \
           ((cx > b.LX / 2 - xc - hw) & (cx < b.LX / 2 - xc + hw))
    nb = int(round(dep / 0.02))
    cut = np.zeros_like(m)
    for i in np.nonzero(cols)[0]:
        js = np.nonzero(m[i])[0]
        if len(js) == 0:
            continue
        cut[i, js[0]:js[0] + nb] = True
        cut[i, max(js[-1] - nb + 1, 0):js[-1] + 1] = True
    cut &= ~keep
    out = np.ones((b.NX, b.NY))
    out[cut] = 0.0
    return out.ravel()


# -- workers: 2D evaluation with the design's own modes -----------------------------

_W: dict = {}


def _winit(refs_path, x_path, laminate):
    from threadpoolctl import threadpool_limits
    _W["lim"] = threadpool_limits(2)
    b._init()
    pc.use_laminate(**laminate)
    d = np.load(refs_path)
    b._ctx["refs"] = (d["phi_a"], d["phi_b"])
    _W["x"] = np.load(x_path)["x"]


def _wjob(params):
    x = _W["x"] * trim_mask(_W["x"], params)
    try:
        return dict(params=params, **b.perf_eval(x))
    except Exception as exc:  # noqa: BLE001
        return dict(params=params, error=str(exc))


def feasible2d(r) -> bool:
    return "error" not in r and b.perf_feasible(r)


def summ2d(r, plain2) -> dict:
    if "error" in r:
        return {"error": r["error"]}
    return {"split_percent": r["split_percent"], "area_rel": r["score"] / plain2["score"],
            "P_A_rel": r["A"]["P"] / plain2["A"]["P"], "P_B_rel": r["B"]["P"] / plain2["B"]["P"],
            "f_A": r["A"]["freq_hz"], "f_B": r["B"]["freq_hz"], "free_support": r["free_support"],
            "patch_u": [r["A"]["patch_u"], r["B"]["patch_u"]], "feasible": bool(feasible2d(r)),
            "mac": [r["A"]["mac"], r["B"]["mac"]]}


def own_quarter_refs(d):
    return [ph[0::3].reshape(2 * t.QX + 1, 2 * t.QY + 1)[:t.QX + 1, :t.QY + 1]
            for ph in (d["phi_a"], d["phi_b"])]


# -- one design ------------------------------------------------------------------------


def cmd_design(a) -> None:
    t0 = time.time()
    B = json.loads((OUT / "base.json").read_text())
    plain3, fref = B["raw"]["plain"], B["f_ref_hz"]
    b._init()
    laminate = BARE if a.laminate == "off" else LAMINATE
    pc.use_laminate(**laminate)
    plain2 = b.perf_eval(b.design("plain", 0, 0))   # default references: the paper's plain numbers
    path = ROOT / a.path
    d = np.load(path)
    b._ctx["refs"] = (d["phi_a"], d["phi_b"])
    refs3 = own_quarter_refs(d)
    x_cut = (d["xbar"] >= 0.5).astype(float)
    res = {"name": a.name, "path": a.path, "f_ref_hz": fref, "laminate": laminate,
           "raw": {"solid_fraction": float(x_cut.mean()),
                   "grey_fraction": float(((d["xbar"] > 0.05) & (d["xbar"] < 0.95)).mean()),
                   "solid_width": um.feature_width(x_cut), "void_width": void_width(x_cut),
                   "plate_model_cut": summ2d(b.perf_eval(x_cut), plain2)},
           "variants": {}}
    print(f"{a.name}: raw min solid {res['raw']['solid_width']['min_width_elements']:.2f} el, "
          f"void {res['raw']['void_width']['min_width_elements']}, cut 2D split "
          f"{res['raw']['plate_model_cut'].get('split_percent', float('nan')):+.2f}% area "
          f"x{res['raw']['plate_model_cut'].get('area_rel', float('nan')):.2f}", flush=True)
    for var in a.variants:
        xc, pieces = cleanup(x_cut, var)
        m0, m1 = x_cut >= 0.5, xc >= 0.5
        stage = OUT / f"simp_{a.name}_{var}_stage.npz"
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stage, x=xc)
        un = b.perf_eval(xc)
        with Pool(a.workers, initializer=_winit, initargs=(str(path), str(stage), laminate)) as pool:
            rows = pool.map(_wjob, um.TRIM_GRID)
        good = [r for r in rows if "error" not in r]
        ok = [r for r in good if feasible2d(r)]
        if feasible2d(un) and (not ok or un["score"] >= max(r["score"] for r in ok)):
            choice = dict(params={}, **un)
        elif ok:
            choice = max(ok, key=lambda r: r["score"])
        else:
            choice = min(good, key=lambda r: abs(r["split_percent"]))
        v = {"elements_removed": int((m0 & ~m1).sum()), "elements_added": int((m1 & ~m0).sum()),
             "pieces_before_dropping_detached": pieces, "solid_fraction": float(xc.mean()),
             "mirror_symmetric": bool(np.array_equal(m1.reshape(b.NX, b.NY), m1.reshape(b.NX, b.NY)[::-1])
                                      and np.array_equal(m1.reshape(b.NX, b.NY), m1.reshape(b.NX, b.NY)[:, ::-1])),
             "solid_width": um.feature_width(xc), "void_width": void_width(xc),
             "plate_model_untrimmed": summ2d(un, plain2),
             "n_trims_feasible": len(ok), "trim_2d": choice["params"],
             "plate_model_trimmed": summ2d(choice, plain2)}
        print(f"  {var}: -{v['elements_removed']} +{v['elements_added']} el, min solid "
              f"{v['solid_width']['min_width_elements']:.2f} void {v['void_width']['min_width_elements']}; "
              f"2D untrimmed split {un['split_percent']:+.2f}% area x{un['score'] / plain2['score']:.2f}; "
              f"{len(ok)}/{len(rows)} trims feasible; chosen {choice['params']} split "
              f"{choice['split_percent']:+.2f}% area x{choice['score'] / plain2['score']:.2f}", flush=True)
        # 3D, with defect-corrected re-trims
        tried, done = [], set()
        by_key = {json.dumps(r["params"], sort_keys=True): r for r in good}
        by_key[json.dumps({}, sort_keys=True)] = dict(params={}, **un)
        cand = choice
        for rnd in range(4):
            key = json.dumps(cand["params"], sort_keys=True)
            done.add(key)
            x3 = xc * trim_mask(xc, cand["params"])
            try:
                r3 = um.solve3d(x3, refs3)
            except ZeroDivisionError:  # a tracked mode at zero frequency: the plate has come apart
                print(f"    3D {cand['params']}: zero frequency, the design has come apart", flush=True)
                break
            r3["feature"] = um.feature_width(x3)
            tried.append({"trim": cand["params"], "split_2d": cand["split_percent"], "raw": r3})
            print(f"    3D {cand['params']}: split {r3['split_percent']:+.2f}% (2D {cand['split_percent']:+.2f}%) "
                  f"area x{r3['score'] / plain3['score']:.2f} MAC {r3['A']['mac']:.3f}/{r3['B']['mac']:.3f}",
                  flush=True)
            if abs(r3["split_percent"]) <= SPLIT_OK:
                break
            bias = r3["split_percent"] - cand["split_percent"]
            pool_rows = [r for k, r in by_key.items() if k not in done and "error" not in r
                         and r["free_support"] <= b.SUPPORT_OK and all(r[s]["patch_u"] >= b.U_OK for s in "AB")]
            if not pool_rows:
                break
            near = [r for r in pool_rows if abs(r["split_percent"] + bias) <= 0.3]
            cand = max(near, key=lambda r: r["score"]) if near else \
                min(pool_rows, key=lambda r: abs(r["split_percent"] + bias))
        if not tried:
            v["3d_failed"] = "tracked mode at zero frequency"
            stage.unlink(missing_ok=True)
            res["variants"][var] = v
            print(f"  {var} final: no working design (NOT matched)", flush=True)
            continue
        matched = [r for r in tried if abs(r["raw"]["split_percent"]) <= SPLIT_OK]
        fin = max(matched, key=lambda r: r["raw"]["score"]) if matched else \
            min(tried, key=lambda r: abs(r["raw"]["split_percent"]))
        r3 = fin["raw"]
        v["3d"] = {"trim": fin["trim"], "matched": bool(matched), "raw": r3,
                   "rel": um.relative(r3, plain3, fref),
                   "vs": {k: um.advantage(r3, B["raw"][k], fref) for k in ("notch", "slits", "ours")},
                   "tried": [{"trim": r["trim"], "split_2d": r["split_2d"], "split_3d": r["raw"]["split_percent"],
                              "area_rel": r["raw"]["score"] / plain3["score"]} for r in tried]}
        np.savez_compressed(OUT / f"simp_{a.name}_{var}.npz", xbar=xc,
                            xbar_final=xc * trim_mask(xc, fin["trim"]), trim=json.dumps(fin["trim"]))
        stage.unlink(missing_ok=True)
        res["variants"][var] = v
        rel = v["3d"]["rel"]
        print(f"  {var} final: 3D split {rel['split_percent']:+.2f}% ({'matched' if matched else 'NOT matched'}) "
              f"area x{rel['area_rel']:.2f} (@fref x{rel['area_rel_at_fref']:.2f}) P_A x{rel['A']['P_rel']:.2f} "
              f"P_B x{rel['B']['P_rel']:.2f} f {rel['mean_freq_hz']:.1f} Hz", flush=True)
        (OUT / f"simp_{a.name}.json").write_text(json.dumps(res, indent=1, default=float))
    res["seconds"] = time.time() - t0
    (OUT / f"simp_{a.name}.json").write_text(json.dumps(res, indent=1, default=float))


# -- report ---------------------------------------------------------------------------


def cmd_report(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = {n: json.loads((OUT / f"simp_{n}.json").read_text())
            for n in DESIGNS if (OUT / f"simp_{n}.json").exists()}
    B = json.loads((OUT / "base.json").read_text())
    rows = []
    for n, r in have.items():
        label, _, method, outline = DESIGNS[n]
        for var, v in r["variants"].items():
            if "3d" not in v:
                continue
            rel = v["3d"]["rel"]
            rows.append({
                "design": n, "label": label, "method": method, "outline": outline, "cleanup": var,
                "raw_min_solid_el": r["raw"]["solid_width"]["min_width_elements"],
                "raw_min_void_el": r["raw"]["void_width"]["min_width_elements"],
                "raw_cut_2d": r["raw"]["plate_model_cut"],
                "clean_min_solid_el": v["solid_width"]["min_width_elements"],
                "clean_min_void_el": v["void_width"]["min_width_elements"],
                "elements_changed": v["elements_removed"] + v["elements_added"],
                "clean_2d_untrimmed": v["plate_model_untrimmed"], "clean_2d_trimmed": v["plate_model_trimmed"],
                "trim_2d": v["trim_2d"], "trim_3d": v["3d"]["trim"], "matched_3d": v["3d"]["matched"],
                "split_3d": rel["split_percent"], "area_3d": rel["area_rel"], "area_3d_at_fref": rel["area_rel_at_fref"],
                "P_A_3d": rel["A"]["P_rel"], "P_B_3d": rel["B"]["P_rel"], "f_mean_3d_hz": rel["mean_freq_hz"],
                "coupling_A": rel["A"]["coupling_rel"], "coupling_B": rel["B"]["coupling_rel"],
                "gear_A": rel["A"]["gear_rel"], "gear_B": rel["B"]["gear_rel"],
                "pzt_share": [rel["A"]["pzt_share"], rel["B"]["pzt_share"]],
                "one_frequency_product": {q: rel["one_frequency"][q]["product"] for q in rel["one_frequency"]},
                "nearest_gap_percent": [rel["A"]["nearest_gap_percent"], rel["B"]["nearest_gap_percent"]],
                "vs_notch_area": v["3d"]["vs"]["notch"]["area"],
                "vs_notch_area_at_fref": v["3d"]["vs"]["notch"]["area_at_fref"],
                "vs_paper_ls_area": v["3d"]["vs"]["ours"]["area"],
            })
    out = {"reference_3d": {k: B["rel"][k]["area_rel"] for k in ("notch", "slits", "ours")},
           "f_ref_hz": B["f_ref_hz"], "rows": rows}
    (OUT / "simp_compare.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{'design':14s} {'clean':7s} {'raw s/v':>9s} {'cln s/v':>9s} {'2D out':>6s} {'2D spl':>7s} "
          f"{'3D spl':>7s} {'out':>5s} {'@fref':>5s} {'P_A':>5s} {'P_B':>5s} {'f':>6s} {'cA':>5s} {'cB':>5s} {'vsLS':>5s}")
    for r in rows:
        tr = r["clean_2d_trimmed"]
        print(f"{r['design']:14s} {r['cleanup']:7s} {r['raw_min_solid_el']:4.1f}/{r['raw_min_void_el'] or 0:4.1f} "
              f"{r['clean_min_solid_el']:4.1f}/{r['clean_min_void_el'] or 0:4.1f} {tr.get('area_rel', np.nan):6.2f} "
              f"{tr.get('split_percent', np.nan):+7.2f} {r['split_3d']:+7.2f}{'' if r['matched_3d'] else '!'} "
              f"{r['area_3d']:5.2f} {r['area_3d_at_fref']:5.2f} {r['P_A_3d']:5.2f} {r['P_B_3d']:5.2f} "
              f"{r['f_mean_3d_hz']:6.1f} {r['coupling_A']:5.2f} {r['coupling_B']:5.2f} {r['vs_paper_ls_area']:5.2f}")
    # figure: raw cut (top) and cleaned + trimmed as evaluated (bottom, 'open' cleanup)
    names = [n for n in DESIGNS if n in have]
    if not names:
        return
    fig, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 4.2), squeeze=False,
                             constrained_layout=True)
    ext = (0, 12, 0, 10)
    for j, n in enumerate(names):
        d = np.load(ROOT / DESIGNS[n][1])
        raw = (d["xbar"] >= 0.5).reshape(b.NX, b.NY).T
        var = "open" if "open" in have[n]["variants"] else next(iter(have[n]["variants"]))
        fin = np.load(OUT / f"simp_{n}_{var}.npz")["xbar_final"].reshape(b.NX, b.NY).T
        v = have[n]["variants"][var]
        for i, (img, title) in enumerate((
                (raw, f"{DESIGNS[n][0]}\nraw cut, min solid {have[n]['raw']['solid_width']['min_width_elements']:.1f} el"),
                (fin, f"{var} + trim: 3D x{v['3d']['rel']['area_rel']:.2f}, "
                      f"split {v['3d']['rel']['split_percent']:+.2f}%"))):
            ax = axes[i, j]
            ax.imshow(img, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
            ax.set_title(title, fontsize=6.5)
            ax.set_xticks([0, 6, 12])
            ax.set_yticks([0, 5, 10])
            ax.tick_params(labelsize=6)
    fig.savefig(OUT / "simp_compare.png", dpi=200)
    print("wrote", OUT / "simp_compare.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("design")
    p.add_argument("name")
    p.add_argument("path")
    p.add_argument("--variants", nargs="+", default=["open", "thicken"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--laminate", choices=["off", "neutral"], default="neutral",
                   help="plate model of the 2D steps: bare plate, or patches bonded in")
    p.set_defaults(fn=cmd_design)
    p = sub.add_parser("report")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
