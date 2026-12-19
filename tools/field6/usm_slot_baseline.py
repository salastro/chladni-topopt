"""Hand-tuned slot baseline for the two-mode stator.

What a designer does without topology optimization: take the plain plate,
pick a family of symmetric cuts with one or two dimensions, sweep them, and
keep the design that best matches the two frequencies while meeting the
stator's other conditions.  Every design here is crisp (each element plate
or hole), so it compares with the optimised stator *as cut*.

Families, all mirror-symmetric about both centre lines (plate 2.4 x 2.0 m;
x along the slider's normal, the drag line is y = 1):

* ``edge``    notches into both long edges, centred at x = 1.2: half-width a,
              depth b;
* ``end``     slots from both short edges along the drag line y = 1: length
              L, half-width h;
* ``corner``  rectangular cutouts at the four corners: cx by cy;
* ``side``    two notches into each long edge at x = 1.2 +- xc, half-width
              0.06: position xc, depth b.

The tip pad, the support pads and the patches are always kept solid.  Each
design is solved on the 120 x 100 mesh; push and drag are picked by MAC with
the optimised stator's modes.  A design is *feasible* when it meets the
conditions the optimiser enforces or achieves, measured the same way:

* patch strain-sign uniformity u >= 0.95 for both groups;
* tip motion t_A and t_B at least half the plain plate's;
* supports still: largest |w| at a support <= 0.10 of the plate's RMS;
* both patterns traced >= 95 %.

    python tools/field6/usm_slot_baseline.py [--workers 6] [--n 13]

Writes ``results/usm_slot_baseline/{family}.json``, ``summary.json`` and
``best.png``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Six worker processes share the machine: two BLAS threads each.  Set before
# numpy loads, overriding run_full.sh's all-cores setting.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import DofSet, FreeEdges  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402
from chladni_topopt.levelset import LevelSetConfig  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.mesh import StructuredQuadMesh  # noqa: E402
from chladni_topopt.metrics import nodal_line_fit, nodal_lines  # noqa: E402
from chladni_topopt.usm import StatorFormulation, StatorGeometry  # noqa: E402

E, RHO, NU = 110e9, 8800.0, 0.3
N_MODES = 14
LX, LY, NX, NY = 2.4, 2.0, 120, 100
OUT = ROOT / "results" / "usm_slot_baseline"

_ctx: dict = {}


def _init():
    mesh = StructuredQuadMesh(lx=LX, ly=LY, nx=NX, ny=NY)
    geom = StatorGeometry()
    dofs = DofSet.from_mesh(mesh, FreeEdges())
    ls = LevelSetConfig()
    d = np.load(ROOT / "results" / "usm_p3_full" / "design.npz")
    c = mesh.elem_centroids()
    keep = np.zeros(mesh.n_elem, bool)
    for x0, y0, x1, y1 in geom.solid_regions():
        keep |= (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
    _ctx.update(
        mesh=mesh, geom=geom, dofs=dofs, c=c, keep=keep,
        asm=Assembler(mesh, MindlinQ4(thickness=0.2, poisson=NU), dofs),
        mat=SolidVoidErsatz(e=E, rho=RHO, e_void=ls.e_void, rho_void=ls.rho_void),
        form=StatorFormulation(mesh=mesh, geometry=geom),
        refs=(d["phi_a"], d["phi_b"]),
    )


def _box(c, x0, y0, x1, y1):
    return (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)


def _mirror(c, x0, y0, x1, y1):
    """A rectangle and its images about both centre lines."""
    m = np.zeros(len(c), bool)
    for xa, xb in ((x0, x1), (LX - x1, LX - x0)):
        for ya, yb in ((y0, y1), (LY - y1, LY - y0)):
            m |= _box(c, xa, ya, xb, yb)
    return m


def design(family: str, p: float, q: float) -> np.ndarray:
    c, keep = _ctx["c"], _ctx["keep"]
    if family == "edge":  # half-width p, depth q, centred on x = 1.2
        cut = _mirror(c, LX / 2 - p, -1, LX / 2 + p, q)
    elif family == "end":  # length p, half-width q, along y = 1
        cut = _mirror(c, -1, LY / 2 - q, p, LY / 2 + q)
    elif family == "corner":  # cx p, cy q
        cut = _mirror(c, -1, -1, p, q)
    elif family == "side":  # notch centre x = 1.2 + p, depth q, half-width 0.06
        cut = _mirror(c, LX / 2 + p - 0.06, -1, LX / 2 + p + 0.06, q)
    elif family == "plain":
        cut = np.zeros(len(c), bool)
    else:
        raise ValueError(family)
    x = np.ones(len(c))
    x[cut & ~keep] = 0.0
    return x


def mac(a, b):
    return float((a @ b) ** 2 / ((a @ a) * (b @ b)))


def evaluate(xbar: np.ndarray, return_modes: bool = False) -> dict:
    mesh, dofs, asm, mat, form = (_ctx[k] for k in ("mesh", "dofs", "asm", "mat", "form"))
    geom = _ctx["geom"]
    K, M = asm.stiffness(mat.youngs(xbar)), asm.mass(mat.density(xbar))
    vals, vecs = sla.eigsh(K, N_MODES, M, sigma=-1.0e4, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    full = np.zeros((mesh.n_dof, N_MODES))
    full[dofs.free] = vecs
    conn = mesh.connectivity()
    s, cnt = np.zeros(mesh.n_node), np.zeros(mesh.n_node)
    np.add.at(s, conn.ravel(), np.repeat(xbar, 4))
    np.add.at(cnt, conn.ravel(), 1.0)
    solid = (s / cnt) >= 0.5
    patch_w = [g.weights(mesh) for g in geom.patch_groups()]
    out: dict = {}
    modes = []
    used = set()
    for tag, ref, curves, pw, tipdof in zip(
        "AB", _ctx["refs"], (geom.push_curves(), geom.drag_curves()), patch_w,
        (form._tip_w, form._tip_tx),
    ):
        cand = [k for k in range(3, N_MODES) if k not in used]
        k = max(cand, key=lambda j: mac(full[0::3, j], ref[0::3]))
        used.add(k)
        phi = full[:, k]
        w = phi[0::3]
        msq = float(np.mean(w[solid] ** 2))
        fit = nodal_line_fit(mesh, phi, open_curves=curves, dofs=dofs, solid=xbar)
        u, Q, _ = form._patch(pw, phi)
        out[tag] = dict(
            position=k + 1, mac=mac(w, ref[0::3]),
            freq_hz=float(np.sqrt(vals[k]) / 2 / np.pi),
            traced=float(fit.traced), gap_mm=1e3 * float(fit.mean_gap),
            support=float(np.abs(phi[form._support_w]).max() / np.sqrt(msq)),
            patch_u=float(u), coupling=float(Q * Q / vals[k]),
            tip=float(phi[tipdof] ** 2 / msq),
            # Performance: resonant tip amplitude per volt, up to constants,
            # for the mass-normalised mode: |charge x tip motion| / lambda.
            Q=float(Q), m=float(phi[tipdof]),
            P=float(abs(Q * phi[tipdof]) / vals[k]),
        )
        modes.append(phi)
    fa, fb = out["A"]["freq_hz"], out["B"]["freq_hz"]
    out["split_percent"] = 100.0 * (fb - fa) / (0.5 * (fa + fb))
    out["solid_fraction"] = float(xbar.mean())
    if return_modes:
        return out, modes
    return out


def _job(args):
    family, p, q = args
    x = design(family, p, q)
    try:
        r = evaluate(x)
    except Exception as exc:  # a disconnected or degenerate design
        return dict(family=family, p=p, q=q, error=str(exc))
    return dict(family=family, p=p, q=q, **r)


GRIDS = {
    # (p range, q range) in metres, swept at element resolution or coarser.
    "edge": ((0.04, 0.60), (0.04, 0.36)),
    "end": ((0.04, 0.60), (0.02, 0.14)),
    "corner": ((0.04, 0.50), (0.04, 0.40)),
    "side": ((0.10, 1.00), (0.04, 0.36)),
}


def feasible(r: dict, plain: dict) -> bool:
    if "error" in r:
        return False
    return all(
        r[t]["patch_u"] >= 0.95 and r[t]["tip"] >= 0.5 * plain[t]["tip"]
        and r[t]["support"] <= 0.10 and r[t]["traced"] >= 0.95
        for t in "AB"
    )


def plot_best(r: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh, geom = _ctx["mesh"], _ctx["geom"]
    x = design(r["family"], r["p"], r["q"])
    res, modes = evaluate(x, return_modes=True)
    xs = np.linspace(0, LX, NX + 1)
    ys = np.linspace(0, LY, NY + 1)
    img = x.reshape(NX, NY).T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].imshow(img, origin="lower", extent=(0, LX, 0, LY), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title(f"best hand-tuned: {r['family']} p={r['p']:.2f} q={r['q']:.2f}")
    for ax, phi, curves, name, tag in zip(
        axes[1:], modes, (geom.push_curves(), geom.drag_curves()), ("push A", "drag B"), "AB"
    ):
        w = phi[0::3].reshape(NX + 1, NY + 1).T
        lim = np.abs(w).max()
        ax.imshow(img, origin="lower", extent=(0, LX, 0, LY), cmap="Greys", vmin=-1, vmax=1.4)
        ax.contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
        for line in nodal_lines(mesh, phi, _ctx["dofs"], solid=x):
            ax.plot(line[:, 0], line[:, 1], "k-", lw=1.4)
        for cv in curves:
            ax.plot(cv[:, 0], cv[:, 1], "--", color="tab:blue", lw=1.0)
        ax.set_title(f"{name}: {res[tag]['freq_hz']:.1f} Hz")
    for ax in axes:
        ax.plot(*geom.supports.T, "s", color="tab:green", ms=6)
        ax.plot(*geom.tip, "*", color="tab:red", ms=11)
        ax.set_aspect("equal")
        ax.set_xlim(0, LX)
        ax.set_ylim(0, LY)
    fig.suptitle(f"split {res['split_percent']:+.2f}%")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=13, help="grid points per dimension")
    ap.add_argument("--families", nargs="*", default=list(GRIDS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _init()
    plain = evaluate(design("plain", 0, 0))
    print(f"plain plate: split {plain['split_percent']:+.2f}%  traced A/B "
          f"{100 * plain['A']['traced']:.0f}/{100 * plain['B']['traced']:.0f}%")
    summary = {"plain": plain, "families": {}}
    with Pool(args.workers, initializer=_init) as pool:
        for fam in args.families:
            (p0, p1), (q0, q1) = GRIDS[fam]
            jobs = [(fam, float(p), float(q))
                    for p in np.linspace(p0, p1, args.n) for q in np.linspace(q0, q1, args.n)]
            rows = pool.map(_job, jobs)
            (OUT / f"{fam}.json").write_text(json.dumps(rows, indent=1))
            ok = [r for r in rows if feasible(r, plain)]
            any_ = [r for r in rows if "error" not in r]
            best = min(ok, key=lambda r: abs(r["split_percent"])) if ok else None
            best_any = min(any_, key=lambda r: abs(r["split_percent"]))
            summary["families"][fam] = {"n": len(rows), "n_feasible": len(ok),
                                        "best_feasible": best, "best_split_any": best_any}
            bf = f"{best['split_percent']:+.2f}% at p={best['p']:.2f} q={best['q']:.2f}" if best else "none"
            print(f"{fam:7s} {len(ok):3d}/{len(rows)} feasible; best feasible split {bf}; "
                  f"best split ignoring conditions {best_any['split_percent']:+.2f}% "
                  f"(traced {100 * best_any['A']['traced']:.0f}/{100 * best_any['B']['traced']:.0f}%, "
                  f"support {best_any['A']['support']:.3f}/{best_any['B']['support']:.3f})", flush=True)
    feas = [v["best_feasible"] for v in summary["families"].values() if v["best_feasible"]]
    if feas:
        overall = min(feas, key=lambda r: abs(r["split_percent"]))
        summary["overall_best_feasible"] = overall
        plot_best(overall, OUT / "best.png")
    anys = [v["best_split_any"] for v in summary["families"].values()]
    overall_any = min(anys, key=lambda r: abs(r["split_percent"]))
    summary["overall_best_any"] = overall_any
    plot_best(overall_any, OUT / "best_any.png")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def _entry():
    if "--perf" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--perf", action="store_true")
        ap.add_argument("--workers", type=int, default=6)
        ap.add_argument("--no-combo", action="store_true")
        a = ap.parse_args()
        perf_main(a.workers, combo=not a.no_combo)
        return
    if "--score-designs" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--score-designs", nargs="+", required=True)
        a = ap.parse_args()
        score_designs(a.score_designs)
        return
    if "--relaxed" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--relaxed", action="store_true")
        ap.add_argument("--workers", type=int, default=6)
        ap.add_argument("--limit", type=float, default=2.0, help="largest |split| in percent to re-check")
        ap.add_argument("--optimised", nargs="*", default=[], help="design.npz files to judge the same way")
        a = ap.parse_args()
        relaxed_main(a.workers, a.limit, a.optimised)
    else:
        main()


# -- fair comparison: supports wherever both modes are still ---------------
#
# The sweep's feasibility asks the nodal lines to lie on *our* target lines.
# A designer would instead put the supports wherever both modes happen to be
# still.  ``free_support`` finds that point: the solid node minimising the
# larger of the two modes' |w| over their plate RMS (by symmetry its mirror
# images are equally good).  A design then needs only what the motor needs:
# a still support point, one strain sign per patch, the tip motion, and the
# split.


def free_support(xbar: np.ndarray) -> dict:
    mesh = _ctx["mesh"]
    res, modes = evaluate(xbar, return_modes=True)
    conn = mesh.connectivity()
    s, cnt = np.zeros(mesh.n_node), np.zeros(mesh.n_node)
    np.add.at(s, conn.ravel(), np.repeat(xbar, 4))
    np.add.at(cnt, conn.ravel(), 1.0)
    solid = (s / cnt) >= 0.999  # every element round the node is plate
    rel = []
    for phi in modes:
        w = phi[0::3]
        rel.append(np.abs(w) / np.sqrt(np.mean(w[(s / cnt) >= 0.5] ** 2)))
    worst = np.maximum(rel[0], rel[1])
    worst[~solid] = np.inf
    n = int(np.argmin(worst))
    res["free_support"] = float(worst[n])
    res["free_support_xy"] = mesh.node_coords()[n].tolist()
    return res


def relaxed_feasible(r: dict, plain: dict) -> bool:
    return r["free_support"] <= 0.10 and all(
        r[t]["patch_u"] >= 0.95 and r[t]["tip"] >= 0.5 * plain[t]["tip"] for t in "AB")


def _relaxed_job(args):
    family, p, q = args
    return dict(family=family, p=p, q=q, **free_support(design(family, p, q)))


def _crisp_job(path):
    d = np.load(path)
    return dict(family="optimised", p=0.0, q=0.0, source=str(path),
                **free_support((d["xbar"] >= 0.5).astype(float)))


def relaxed_main(workers: int, limit: float, extra: list[str]):
    _init()
    plain = free_support(design("plain", 0, 0))
    jobs = []
    for fam in GRIDS:
        f = OUT / f"{fam}.json"
        if f.exists():
            jobs += [(r["family"], r["p"], r["q"]) for r in json.loads(f.read_text())
                     if "error" not in r and abs(r["split_percent"]) <= limit]
    with Pool(workers, initializer=_init) as pool:
        rows = pool.map(_relaxed_job, jobs)
        opt = pool.map(_crisp_job, extra)
    ok = [r for r in rows if relaxed_feasible(r, plain)]
    best = min(ok, key=lambda r: abs(r["split_percent"])) if ok else None
    out = {"plain": plain, "n": len(rows), "n_feasible": len(ok), "best_feasible": best,
           "rows": rows, "optimised": opt}
    (OUT / "relaxed.json").write_text(json.dumps(out, indent=1))
    print(f"plain: split {plain['split_percent']:+.2f}%  free support {plain['free_support']:.3f}")
    print(f"{len(ok)}/{len(rows)} slot designs within {limit}% split meet the relaxed conditions")
    for r in sorted(rows, key=lambda r: abs(r["split_percent"]))[:8]:
        print(f"  {r['family']} p={r['p']:.3f} q={r['q']:.3f} split {r['split_percent']:+.2f}% "
              f"free support {r['free_support']:.3f} at {np.round(r['free_support_xy'], 2)} "
              f"u {r['A']['patch_u']:.3f}/{r['B']['patch_u']:.3f} tip {r['A']['tip']:.2f}/{r['B']['tip']:.2f}"
              f"{'  FEASIBLE' if relaxed_feasible(r, plain) else ''}")
    for r in opt:
        print(f"  optimised {Path(r['source']).parent.name}: split {r['split_percent']:+.2f}% "
              f"free support {r['free_support']:.3f} at {np.round(r['free_support_xy'], 2)} "
              f"u {r['A']['patch_u']:.3f}/{r['B']['patch_u']:.3f} tip {r['A']['tip']:.2f}/{r['B']['tip']:.2f}"
              f"{'  FEASIBLE' if relaxed_feasible(r, plain) else ''}")
    if best:
        plot_best(best, OUT / "best_relaxed.png")



# -- performance baseline: notches tuned to an exact match, scored by output --
#
# Score = P_A * P_B with P_s = |Q_s m_s| / lambda_s for the mass-normalised
# mode s (``evaluate``): Q the patch charge, m the tip motion (normal for the
# push mode, tilt for the drag mode).  Under a constant modal damping ratio
# the resonant tip amplitude per volt is proportional to P_s, so the score is
# the tip ellipse's area per V^2, up to constants.  Feasible: |split| <= 0.5%,
# a support point still in both modes (free support <= 0.05) and one strain
# sign per patch group (u >= 0.95).

SPLIT_OK, SUPPORT_OK, U_OK = 0.5, 0.05, 0.95
DEPTHS = np.round(np.arange(0.02, 0.4001, 0.02), 2)  # element resolution


def _support_from(xbar, modes):
    mesh = _ctx["mesh"]
    conn = mesh.connectivity()
    s, cnt = np.zeros(mesh.n_node), np.zeros(mesh.n_node)
    np.add.at(s, conn.ravel(), np.repeat(xbar, 4))
    np.add.at(cnt, conn.ravel(), 1.0)
    frac = s / cnt
    rel = []
    for phi in modes:
        w = phi[0::3]
        rel.append(np.abs(w) / np.sqrt(np.mean(w[frac >= 0.5] ** 2)))
    worst = np.maximum(rel[0], rel[1])
    worst[frac < 0.999] = np.inf
    n = int(np.argmin(worst))
    return float(worst[n]), mesh.node_coords()[n].tolist()


def perf_eval(xbar):
    res, modes = evaluate(xbar, return_modes=True)
    res["free_support"], res["free_support_xy"] = _support_from(xbar, modes)
    res["score"] = res["A"]["P"] * res["B"]["P"]
    return res


def perf_feasible(r):
    return ("error" not in r and abs(r["split_percent"]) <= SPLIT_OK
            and r["free_support"] <= SUPPORT_OK
            and all(r[t]["patch_u"] >= U_OK for t in "AB"))


def design_params(params: dict) -> np.ndarray:
    """Side notches (xc, hw, b) on both long edges, plus optional end slots (L, h)."""
    c, keep = _ctx["c"], _ctx["keep"]
    cut = np.zeros(len(c), bool)
    if params.get("b", 0) > 0:
        xc, hw, b = params["xc"], params["hw"], params["b"]
        cut |= _mirror(c, LX / 2 + xc - hw, -1, LX / 2 + xc + hw, b)
    if params.get("L", 0) > 0:
        cut |= _mirror(c, -1, LY / 2 - params["h"], params["L"], LY / 2 + params["h"])
    x = np.ones(len(c))
    x[cut & ~keep] = 0.0
    return x


def _tune_depth(base: dict):
    """Bisect the notch depth (element resolution) for the smallest |split|.

    Returns every evaluated design.  The split falls as the notches deepen
    over the useful range; without a sign change the shallower or deeper
    end is kept, whichever is closer to zero.
    """
    seen = {}

    def at(i):
        if i not in seen:
            pr = dict(base, b=float(DEPTHS[i]))
            try:
                seen[i] = dict(params=pr, **perf_eval(design_params(pr)))
            except Exception as exc:
                seen[i] = dict(params=pr, error=str(exc))
        return seen[i]

    def sp(i):
        r = at(i)
        return np.nan if "error" in r else r["split_percent"]

    lo, hi = 0, len(DEPTHS) - 1
    slo, shi = sp(lo), sp(hi)
    if np.isfinite(slo) and np.isfinite(shi) and slo * shi < 0:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            sm = sp(mid)
            if not np.isfinite(sm):
                break
            if sm * slo < 0:
                hi, shi = mid, sm
            else:
                lo, slo = mid, sm
        # Neighbours of the crossing, for the element-resolution optimum.
        for j in (lo - 1, hi + 1):
            if 0 <= j < len(DEPTHS):
                sp(j)
    return list(seen.values())


def perf_main(workers: int, combo: bool = True):
    _init()
    plain = perf_eval(design("plain", 0, 0))
    bases = [dict(xc=float(xc), hw=float(hw))
             for xc in np.round(np.linspace(0.10, 1.00, 10), 2)
             for hw in (0.04, 0.08, 0.12, 0.16, 0.20)]
    if combo:
        bases += [dict(xc=float(xc), hw=float(hw), L=L, h=h)
                  for L in (0.2, 0.4) for h in (0.04, 0.08)
                  for xc in (0.2, 0.4, 0.6, 0.8, 1.0) for hw in (0.06, 0.14)]
    with Pool(workers, initializer=_init) as pool:
        groups = pool.map(_tune_depth, bases)
    rows = [r for g in groups for r in g]
    ok = [r for r in rows if perf_feasible(r)]
    best = max(ok, key=lambda r: r["score"]) if ok else None
    rel = lambda r, k: r[k]["P"] / plain[k]["P"]  # noqa: E731
    out = {"plain": plain, "n_evaluated": len(rows), "n_feasible": len(ok),
           "n_split_ok": sum(1 for r in rows if "error" not in r and abs(r["split_percent"]) <= SPLIT_OK),
           "best": best, "feasible": ok, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "perf.json").write_text(json.dumps(out, indent=1))
    print(f"plain: split {plain['split_percent']:+.2f}%  free support {plain['free_support']:.3f}  "
          f"P_A {plain['A']['P']:.4e}  P_B {plain['B']['P']:.4e}  score {plain['score']:.4e}")
    print(f"{len(rows)} designs evaluated; {out['n_split_ok']} with |split| <= {SPLIT_OK}%; "
          f"{len(ok)} feasible")
    for r in sorted(ok, key=lambda r: -r["score"])[:8]:
        print(f"  {r['params']}  split {r['split_percent']:+.2f}%  support {r['free_support']:.3f}"
              f"  P_A x{rel(r, 'A'):.3f}  P_B x{rel(r, 'B'):.3f}  score x{r['score'] / plain['score']:.3f}"
              f"  solid {r['solid_fraction']:.3f}")
    if best:
        _plot_params(best, OUT / "best_perf.png")


def _plot_params(r, path):
    # plot_best() takes a family/p/q record; draw the params design the same way.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh, geom = _ctx["mesh"], _ctx["geom"]
    x = design_params(r["params"])
    res, modes = evaluate(x, return_modes=True)
    xs = np.linspace(0, LX, NX + 1)
    ys = np.linspace(0, LY, NY + 1)
    img = x.reshape(NX, NY).T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].imshow(img, origin="lower", extent=(0, LX, 0, LY), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("best hand-tuned notches: " + ", ".join(f"{k}={v:.2f}" for k, v in r["params"].items()),
                      fontsize=9)
    for ax, phi, name, tag in zip(axes[1:], modes, ("push A", "drag B"), "AB"):
        w = phi[0::3].reshape(NX + 1, NY + 1).T
        lim = np.abs(w).max()
        ax.imshow(img, origin="lower", extent=(0, LX, 0, LY), cmap="Greys", vmin=-1, vmax=1.4)
        ax.contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
        for line in nodal_lines(mesh, phi, _ctx["dofs"], solid=x):
            ax.plot(line[:, 0], line[:, 1], "k-", lw=1.4)
        ax.set_title(f"{name}: {res[tag]['freq_hz']:.1f} Hz")
    sx, sy = r["free_support_xy"]
    for ax in axes:
        ax.plot([sx, LX - sx, sx, LX - sx], [sy, sy, LY - sy, LY - sy], "s", color="tab:green", ms=6)
        ax.plot(*geom.tip, "*", color="tab:red", ms=11)
        ax.set_aspect("equal")
        ax.set_xlim(0, LX)
        ax.set_ylim(0, LY)
    fig.suptitle(f"split {res['split_percent']:+.2f}%  (supports: best free point)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_designs(paths):
    """Score crisp versions (xbar >= 0.5) of saved designs like the baseline."""
    _init()
    plain = perf_eval(design("plain", 0, 0))
    print(f"plain: split {plain['split_percent']:+.2f}%  P_A {plain['A']['P']:.4e}  "
          f"P_B {plain['B']['P']:.4e}  score {plain['score']:.4e}")
    out = {}
    for path in paths:
        d = np.load(path)
        x = (d["xbar"] >= 0.5).astype(float)
        if len(x) != _ctx["mesh"].n_elem:
            print(f"{path}: mesh mismatch ({len(x)} elements), skipped")
            continue
        r = perf_eval(x)
        out[str(path)] = r
        print(f"{path}: split {r['split_percent']:+.2f}%  free support {r['free_support']:.3f}  "
              f"u {r['A']['patch_u']:.3f}/{r['B']['patch_u']:.3f}  "
              f"P_A x{r['A']['P'] / plain['A']['P']:.3f}  P_B x{r['B']['P'] / plain['B']['P']:.3f}  "
              f"score x{r['score'] / plain['score']:.3f}  {'FEASIBLE' if perf_feasible(r) else 'infeasible'}")
    return out


if __name__ == "__main__":
    _entry()
