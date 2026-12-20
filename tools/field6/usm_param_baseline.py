"""State-of-the-art parametric baseline: Li et al. (2025) style cut optimisation.

Li et al. (Micromachines 16(2):239, 2025) design a MEMS ultrasonic-motor
stator by its cuts: cut lengths at a few interpolation points are the design
variables, searched by an extended Nelder-Mead simplex with bounds handled by
a sine transform and Monte Carlo initialisation.  This applies the same
method to our stator and our objective:

* design: kirigami slits, as in Li et al., cut in from the plate edges and
  mirror-symmetric about both centre lines.  Five slits run in from the
  long edges at x = 0.2, 0.45, 0.7, 0.95 and 1.2 m of the quarter (the last
  on the centre line), three from the short edges at y = 0.3, 0.7 and
  1.0 m (the last on the drag line); each is 0.04 m wide (two voxels) and
  its length is a design variable, in [0, 0.45] m from the long edges and
  [0, 0.55] m from the short ones: 8 parameters.  Elements whose centre
  lies in a slit become holes; the tip pad, support pads and patches stay
  solid, as in every other design here.  (Wide edge cuts were tried first:
  they remove mass at the free edges and raise both frequencies, to about
  300 Hz, far from the 158.4 Hz target; narrow slits cut stiffness instead.)
* objective: maximise P_A P_B (tip-ellipse area per V^2, ``perf_eval``)
  subject to the same feasibility (``perf_feasible``: split <= 0.5 %, free
  support <= 0.05, patch u >= 0.95) and the operating frequency, mean of
  f_A and f_B within 2 % of 158.4 Hz; constraints enter as a penalty:

      J = -ln(score / score_plain) + W * sum of normalised violations;

* search: sine-transformed bounds p = lo + (hi - lo) (1 + sin z) / 2,
  ``N_MC`` Monte Carlo starts, then Nelder-Mead from the best ``N_NM``
  starts, ``NM_BUDGET`` evaluations each, run in parallel.  Designs are
  cached by their voxel pattern.

The voxel grid makes J piecewise constant in the slit lengths (0.02 m
steps), so the simplex starts with steps of about 0.09 m (four or five
elements), restarts when it shrinks below one element, and can still stall
on a plateau; several starts mitigate this.

    python tools/field6/usm_param_baseline.py [--workers 6]

Writes results/usm_param_baseline/{summary.json, best.npz, best.png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402  (pins 2 BLAS threads per worker)

import numpy as np  # noqa: E402

OUT = b.ROOT / "results" / "usm_param_baseline"
XS_L = np.array([0.2, 0.45, 0.7, 0.95, 1.2])   # slit stations along the long edge (quarter)
YS_S = np.array([0.3, 0.7, 1.0])               # slit stations along the short edge (quarter)
N_PAR = len(XS_L) + len(YS_S)
LO = np.zeros(N_PAR)
HI = np.array([0.45] * len(XS_L) + [0.55] * len(YS_S))
HALF_W = 0.02                                  # slit half-width: two voxels
F_TARGET, F_TOL = 158.4, 0.02
W = 10.0
N_MC, N_NM, NM_BUDGET = 36, 6, 80

_cache: dict = {}
_plain: dict = {}


def params_of(z):
    return LO + (HI - LO) * 0.5 * (1.0 + np.sin(np.asarray(z, float)))


def design(p) -> np.ndarray:
    c, keep = b._ctx["c"], b._ctx["keep"]
    xf = np.minimum(c[:, 0], b.LX - c[:, 0])
    yf = np.minimum(c[:, 1], b.LY - c[:, 1])
    cut = np.zeros(len(c), bool)
    for xs, length in zip(XS_L, p[:len(XS_L)]):   # slits from the long edges
        cut |= (np.abs(xf - xs) < HALF_W) & (yf < length)
    for ys, length in zip(YS_S, p[len(XS_L):]):   # slits from the short edges
        cut |= (np.abs(yf - ys) < HALF_W) & (xf < length)
    x = np.ones(len(c))
    x[cut & ~keep] = 0.0
    return x


def violation(r) -> float:
    if "error" in r:
        return 1e3
    v = max(0.0, abs(r["split_percent"]) - b.SPLIT_OK) / b.SPLIT_OK
    v += max(0.0, r["free_support"] - b.SUPPORT_OK) / b.SUPPORT_OK
    v += sum(max(0.0, b.U_OK - r[t]["patch_u"]) / (1 - b.U_OK) for t in "AB")
    fbar = 0.5 * (r["A"]["freq_hz"] + r["B"]["freq_hz"])
    v += max(0.0, abs(fbar / F_TARGET - 1.0) - F_TOL) / F_TOL
    return v


def _init():
    b._init()
    if not _plain:
        _plain.update(b.perf_eval(b.design("plain", 0, 0)))


def evaluate(p):
    """Penalised objective and record of one parameter vector (cached by voxels)."""
    x = design(p)
    key = np.packbits(x.astype(bool)).tobytes()
    if key not in _cache:
        try:
            r = b.perf_eval(x)
        except Exception as exc:  # noqa: BLE001
            r = {"error": str(exc)}
        _cache[key] = r
        r["_new"] = True
    else:
        r = dict(_cache[key], _new=False)
    rel = r["score"] / _plain["score"] if "error" not in r else 1e-9
    J = -np.log(max(rel, 1e-9)) + W * violation(r)
    return J, r


def _mc_job(z):
    J, r = evaluate(params_of(z))
    return dict(z=list(map(float, z)), J=float(J), new=r.pop("_new"), r=_strip(r))


def _strip(r):
    return {k: v for k, v in r.items() if k not in ("_new",)}


def nelder_mead(z0, budget, step=0.4):
    """Plain Nelder-Mead in the sine-transformed space, with a hard budget."""
    n = len(z0)
    simplex = [np.array(z0, float)]
    for i in range(n):
        z = np.array(z0, float)
        z[i] += step
        simplex.append(z)
    vals, recs, used, calls = [], [], 0, 0
    def f(z):
        nonlocal used, calls
        calls += 1
        J, r = evaluate(params_of(z))
        used += r.pop("_new")
        recs.append((float(J), list(map(float, z)), _strip(r)))
        return J
    vals = [f(z) for z in simplex]
    while used < budget and calls < 4 * budget:
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i])
        # A simplex shrunk below one element cannot see further change: restart
        # around the best point with the initial step.
        spread = np.max(np.abs(params_of(np.array(simplex)) - params_of(simplex[0])))
        if spread < 0.02 and used < budget and calls < 4 * budget:
            z0 = simplex[0]
            simplex = [z0] + [z0 + step * np.eye(n)[i] for i in range(n)]
            vals = [vals[0]] + [f(z) for z in simplex[1:]]
    return dict(new_evals=used, records=recs)


def _nm_job(z0):
    return nelder_mead(z0, NM_BUDGET)


def plot(x, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from chladni_topopt.metrics import nodal_lines

    res, modes = b.evaluate(x, return_modes=True)
    mesh, geom = b._ctx["mesh"], b._ctx["geom"]
    xs, ys = np.linspace(0, b.LX, b.NX + 1), np.linspace(0, b.LY, b.NY + 1)
    img = x.reshape(b.NX, b.NY).T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].imshow(img, origin="lower", extent=(0, b.LX, 0, b.LY), cmap="Greys", vmin=0, vmax=1)
    rel = r["score"] / _plain["score"]
    axes[0].set_title(f"parametric cuts (Li-style): split {r['split_percent']:+.2f}%, area x{rel:.2f}")
    for ax, phi, name, tag in zip(axes[1:], modes, ("push A", "drag B"), "AB"):
        w = phi[0::3].reshape(b.NX + 1, b.NY + 1).T
        lim = np.abs(w).max()
        ax.imshow(img, origin="lower", extent=(0, b.LX, 0, b.LY), cmap="Greys", vmin=-1, vmax=1.4)
        ax.contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
        for line in nodal_lines(mesh, phi, b._ctx["dofs"], solid=x):
            ax.plot(line[:, 0], line[:, 1], "k-", lw=1.2)
        ax.set_title(f"{name}: {res[tag]['freq_hz']:.1f} Hz, P x{r[tag]['P'] / _plain[tag]['P']:.2f}")
    for ax in axes:
        ax.plot(*geom.tip, "*", color="red", ms=10)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _init()
    rng = np.random.default_rng(a.seed)
    # Monte Carlo starts: uniform in the parameters, i.e. arcsin in z.
    starts = [np.arcsin(2 * rng.uniform(size=N_PAR) - 1) for _ in range(N_MC)]
    with Pool(a.workers, initializer=_init) as pool:
        mc = pool.map(_mc_job, starts)
        mc.sort(key=lambda m: m["J"])
        print(f"Monte Carlo: {len(mc)} starts, best J {mc[0]['J']:.3f}", flush=True)
        nm = pool.map(_nm_job, [m["z"] for m in mc[:N_NM]])
    records = [(m["J"], m["z"], m["r"]) for m in mc]
    for run in nm:
        records += run["records"]
    n_evals = len(mc) + sum(run["new_evals"] for run in nm)
    feas = [rec for rec in records if "error" not in rec[2] and b.perf_feasible(rec[2])
            and violation(rec[2]) == 0.0]
    summary = {"method": "Li et al. 2025 style: 8 slit-length parameters, sine-transformed bounds, "
                         f"{N_MC} Monte Carlo starts + {N_NM} x Nelder-Mead ({NM_BUDGET} new evals each)",
               "evaluations": n_evals, "n_feasible": len(feas),
               "plain": _strip(_plain), "seconds": time.time() - t0}
    if feas:
        J, z, r = min(feas, key=lambda rec: rec[0])
        p = params_of(z)
        x = design(p)
        np.savez_compressed(OUT / "best.npz", xbar=x, params=p)
        fbar = 0.5 * (r["A"]["freq_hz"] + r["B"]["freq_hz"])
        summary["best"] = dict(
            params={"long_edge_slit_lengths_at_x": dict(zip(map(str, XS_L), map(float, p[:len(XS_L)]))),
                    "short_edge_slit_lengths_at_y": dict(zip(map(str, YS_S), map(float, p[len(XS_L):])))},
            split_percent=r["split_percent"], free_support=r["free_support"],
            patch_u=[r["A"]["patch_u"], r["B"]["patch_u"]],
            P_A_rel=r["A"]["P"] / _plain["A"]["P"], P_B_rel=r["B"]["P"] / _plain["B"]["P"],
            area_rel=r["score"] / _plain["score"], mean_freq_hz=fbar,
            solid_fraction=r["solid_fraction"])
        plot(x, r, OUT / "best.png")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "plain"}, indent=1, default=float))


if __name__ == "__main__":
    main()
