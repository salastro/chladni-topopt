"""Density-based (SIMP) baseline for the two-mode stator.

The established way to topology-optimise piezoelectric motor structures
(Silva 2001; Rubio and Silva 2009; M'Boungui, Loveday and Long 2011): an
element density per element, SIMP stiffness, a density filter with a
threshold projection under continuation, and MMA.  Everything else is the
level-set stator's problem, so the two methods are compared on one problem:

* free phosphor-bronze plate, 2.4 x 2.0 x 0.2 m, 120 x 100 Mindlin mesh;
* mirror symmetry about both centre lines (design variables on a quarter);
* tip pad, support pads and patches kept solid;
* :class:`chladni_topopt.usm.StatorPerformanceFormulation`: maximise the tip
  ellipse area per volt, split <= 0.5 %, mean frequency held, one strain sign
  per patch, a free support point still in both modes.

Material, solid and void::

    E   = E0  (e_min + (1 - e_min) x^3)
    rho = rho0 x              for x > 0.1
    rho = rho0 1e5 x^6        for x <= 0.1   (Pedersen's low-density mass fix)

The mass fix keeps low-density regions from vibrating on their own at low
frequency (spurious localised modes).

    python examples/usm_stator_simp.py --quick
    python examples/usm_stator_simp.py            # 120 x 100
    python examples/usm_stator_simp.py --outline-frozen --beta-max 32   # outline kept, crisp

``--outline-frozen`` keeps the outer ring of elements solid, the density
counterpart of the level set's fixed outline (holes may approach the edge but
not break through it).  The reported design is the best feasible iterate
once the projection has reached ``--beta-max`` (the design that is cut), or
the last iterate if none is feasible there.

Results go to ``results/usm_simp[_quick]/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chladni_topopt.analysis import ChladniAnalysis  # noqa: E402
from chladni_topopt.bc import FreeEdges  # noqa: E402
from chladni_topopt.config import (  # noqa: E402
    MeshConfig,
    OptimizerConfig,
    ProblemConfig,
    TargetConfig,
    build_common,
)
from chladni_topopt.driver import TopologyOptimizer, WindowedConvergence  # noqa: E402
from chladni_topopt.eigen import ShiftInvertEigen  # noqa: E402
from chladni_topopt.filters import BetaContinuation, DensityFilter, ExponentialThreshold  # noqa: E402
from chladni_topopt.io import save_history  # noqa: E402
from chladni_topopt.optimizers.mma import MMA  # noqa: E402
from chladni_topopt.usm import PatchLaminate, StatorGeometry, StatorPerformanceFormulation  # noqa: E402
from examples.usm_stator import BRONZE, DRAG_MODE, ELEMENT, PUSH_MODE, laminate  # noqa: E402


@dataclass(frozen=True)
class SolidVoidSIMP:
    """SIMP stiffness with Pedersen's low-density mass interpolation.

    Floors as in the level-set model (``e_min = 1e-3``, ``rho_min = 1e-5`` of
    the solid), so both methods see the same void::

        E   = E0   (e_min   + (1 - e_min)   x^p)
        rho = rho0 (rho_min + (1 - rho_min) g(x)),  g = x (x > 0.1), 1e5 x^6 (x <= 0.1)
    """

    e: float
    rho: float
    penal: float = 3.0
    e_min: float = 1e-3
    rho_min: float = 1e-5
    x_switch: float = 0.1

    @property
    def _c(self) -> float:
        return self.x_switch ** -5  # g continuous at x_switch

    def _g(self, x):
        return np.where(x > self.x_switch, x, self._c * x**6)

    def _dg(self, x):
        return np.where(x > self.x_switch, 1.0, 6.0 * self._c * x**5)

    def youngs(self, x):
        x = np.clip(x, 0.0, 1.0)
        return self.e * (self.e_min + (1.0 - self.e_min) * x**self.penal)

    def d_youngs(self, x):
        x = np.clip(x, 0.0, 1.0)
        return self.e * (1.0 - self.e_min) * self.penal * x ** (self.penal - 1.0)

    def density(self, x):
        x = np.clip(x, 0.0, 1.0)
        return self.rho * (self.rho_min + (1.0 - self.rho_min) * self._g(x))

    def d_density(self, x):
        x = np.clip(x, 0.0, 1.0)
        return self.rho * (1.0 - self.rho_min) * self._dg(x)


class SymmetricFrozenFilter:
    """Quarter design variables -> mirrored full field -> density filter -> frozen = 1.

    ``forward`` maps the ``n_q`` quarter variables to the filtered density of
    every element; frozen elements (tip pad, support pads, patches) are set
    solid after filtering.  ``backward`` is its adjoint: frozen elements pass
    no sensitivity, and mirror images are summed back onto their quarter
    variable.
    """

    def __init__(self, base: DensityFilter, index: np.ndarray, frozen: np.ndarray, n_q: int):
        self.base, self.index, self.frozen, self.n_q = base, index, frozen, n_q

    def forward(self, z):
        xt = self.base.forward(np.asarray(z)[self.index])
        xt = xt.copy()
        xt[self.frozen] = 1.0
        return xt

    def backward(self, g):
        g = np.asarray(g).copy()
        g[self.frozen] = 0.0
        return np.bincount(self.index, weights=self.base.backward(g), minlength=self.n_q)


def quarter_index(nx: int, ny: int) -> tuple[np.ndarray, int]:
    """Element (i, j) -> its quarter variable, for index = i * ny + j."""
    qx, qy = nx // 2, ny // 2
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    qi = np.minimum(i, nx - 1 - i)
    qj = np.minimum(j, ny - 1 - j)
    return (qi * qy + qj).ravel(), qx * qy


class _ClampedPerformance(StatorPerformanceFormulation):
    """The stator loss with the soft-min support measure kept positive.

    With many near-still candidate nodes (a grey density design has them)
    the log-sum-exp soft minimum can fall below zero, and ``ln S`` is then
    undefined.  Below ``1e-8`` the support condition is met many times over,
    so ``S`` is clamped there with zero gradient.
    """

    def _support(self, phis, xbar):
        S, grads, worst, where = super()._support(phis, xbar)
        if not np.isfinite(S) or S < 1e-8:
            return 1e-8, [np.zeros_like(g) for g in grads], worst, where
        return S, grads, worst, where


class BestFeasible:
    """Keeps the best iterate that meets every constraint (to ``tol``).

    A density run can lose its target mode late, when thin regions leave
    near-rigid pieces whose modes crowd the spectrum; the best feasible
    iterate is the fair result to report.
    """

    def __init__(self, tol: float = 1e-3, path: Path | None = None, ready=None):
        self.tol, self.obj, self.it, self.state, self.x = tol, np.inf, None, None, None
        self.path = path
        #: ``ready()`` is True once iterates count (e.g. the projection is at beta_max).
        self.ready = ready or (lambda: True)

    def __call__(self, it, state, responses, history):
        if not self.ready():
            return
        if np.all(np.isfinite(responses.values)) and np.all(responses.constraints <= self.tol):
            if responses.objective < self.obj:
                self.obj, self.it, self.state = responses.objective, it, state
                self.diag = dict(responses.diagnostics)
                self.cons = np.array(responses.constraints, float)
                if self.path is not None:  # survives a crash later in the run
                    np.savez_compressed(self.path, x=state.design.x, xbar=state.design.xbar,
                                        phi_a=state.modes[0].phi_full, phi_b=state.modes[1].phi_full,
                                        iteration=it, objective=self.obj)


class FinalMove:
    """Shrinks the MMA move limit once the projection is at beta_max.

    A crisp design flips whole elements for small density steps, and with the
    eigenvalue constraints a large move limit makes the last stage oscillate
    between two designs; a smaller limit lets it settle.
    """

    def __init__(self, driver, beta_max: float, move: float):
        self.driver, self.beta_max, self.move = driver, beta_max, move

    def __call__(self, it, state, responses, history):
        if self.driver.continuation.beta >= self.beta_max - 1e-9:
            self.driver.optimizer.move = min(self.driver.optimizer.move, self.move)


def build(args):
    geom = StatorGeometry()
    mesh_cfg = MeshConfig(lx=geom.lx, ly=geom.ly, nx=round(geom.lx / ELEMENT),
                          ny=round(geom.ly / ELEMENT), thickness=0.2)
    targets = [
        TargetConfig(loops=(), open_curves=tuple(geom.push_curves()),
                     mode_index=PUSH_MODE - 1, side_mode="parity"),
        TargetConfig(loops=(), open_curves=tuple(geom.drag_curves()),
                     mode_index=DRAG_MODE - 1, side_mode="parity"),
    ]
    config = ProblemConfig(targets=targets, mesh=mesh_cfg, material=BRONZE,
                           boundary=FreeEdges(), n_modes=args.n_modes, solver=args.solver)
    if args.quick:
        config = config.coarsen(2)
    mesh = config.mesh.build()
    # Patches bonded into the plate model, exactly as in the level-set runs.
    reference = getattr(args, "patch_laminate", "off")
    lag = getattr(args, "shear_lag", None)
    thickness = getattr(args, "patch_t", 0.05)
    charge = None
    if reference != "off" and lag:
        charge = PatchLaminate(thickness=thickness, shear_lag=lag).efficiencies(mesh, geom)
    formulation = _ClampedPerformance(
        mesh=mesh, geometry=geom, split=0.005, kappa_patch=0.05,
        support_max=0.0025, freq_hz=args.freq_hz, freq_tol=0.02,
        charge_efficiency=charge,
    )
    config = replace(config, formulation=formulation)
    parts = build_common(config, verbose=True)

    c = mesh.elem_centroids()
    frozen = np.zeros(mesh.n_elem, bool)
    for x0, y0, x1, y1 in geom.solid_regions():
        frozen |= (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
    if getattr(args, "outline_frozen", False):   # the outer ring of elements stays solid
        h = parts.unit
        frozen |= ((c[:, 0] < h) | (c[:, 0] > geom.lx - h) | (c[:, 1] < h) | (c[:, 1] > geom.ly - h))
    index, n_q = quarter_index(mesh.nx, mesh.ny)
    rmin = args.rmin_elements * parts.unit
    filt = SymmetricFrozenFilter(DensityFilter(rmin=rmin, centroids=c), index, frozen, n_q)
    projection = ExponentialThreshold(eta=0.5, beta=1.0)
    analysis = ChladniAnalysis(
        assembler=parts.assembler, dofs=parts.dofs,
        material=SolidVoidSIMP(e=BRONZE.e1, rho=BRONZE.rho1),
        filter=filt, projection=projection,
        eigen_solver=ShiftInvertEigen(n_modes=parts.n_modes, sigma=-1.0e4,
                                      factorizer=parts.factorizer),
        factorizer=parts.factorizer, formulation=formulation,
        selections=parts.selections, trackers=parts.trackers, weights=parts.weights,
    )
    laminate(SimpleNamespace(analysis=analysis, mesh=mesh, assembler=parts.assembler),
             reference, thickness, shear_lag=lag)
    driver = TopologyOptimizer(
        analysis=analysis,
        optimizer=MMA(n=n_q, m=len(formulation.constraint_names), move=args.move),
        continuation=BetaContinuation(projection=projection, beta0=1.0,
                                      beta_max=args.beta_max, interval=args.beta_interval),
        convergence=WindowedConvergence(window=5, tol=args.tol),
        max_iterations=args.iterations, verbose=True,
    )
    x0 = np.full(n_q, args.x0)
    return geom, mesh, analysis, driver, x0, formulation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--iterations", type=int, default=800)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--x0", type=float, default=0.72, help="uniform starting density")
    ap.add_argument("--rmin-elements", type=float, default=3.0)
    ap.add_argument("--move", type=float, default=0.05)
    ap.add_argument("--beta-max", type=float, default=8.0)
    ap.add_argument("--beta-interval", type=int, default=60)
    ap.add_argument("--freq-hz", type=float, default=153.8)
    ap.add_argument("--n-modes", type=int, default=24)
    ap.add_argument("--solver", choices=["auto", "superlu", "pardiso"], default="auto")
    ap.add_argument("--move-final", type=float, default=0.01,
                    help="MMA move limit once beta has reached --beta-max")
    ap.add_argument("--outline-frozen", action="store_true",
                    help="keep the outer ring of elements solid (the level set's fixed outline)")
    ap.add_argument("--patch-laminate", choices=["off", "neutral", "plate"], default="off",
                    help="bond the piezo patches into the plate model (as examples/usm_stator.py)")
    ap.add_argument("--patch-t", type=float, default=0.05, help="piezo layer thickness, model scale (m)")
    ap.add_argument("--shear-lag", type=float, default=None,
                    help="shear-lag length of the patches, model scale (m)")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    outdir = args.outdir or Path("results") / ("usm_simp_quick" if args.quick else "usm_simp_full")
    outdir.mkdir(parents=True, exist_ok=True)

    geom, mesh, analysis, driver, x0, formulation = build(args)
    best = BestFeasible(path=outdir / "best_feasible.npz",
                        ready=lambda: driver.continuation.beta >= args.beta_max - 1e-9)
    driver.callbacks = [best, FinalMove(driver, args.beta_max, args.move_final)]
    result = driver.run(x0)
    save_history(outdir / "history.json", result.history)
    rec = result.history.records
    if best.state is not None:
        state, d, cons = best.state, best.diag, best.cons
        print(f"best feasible iterate: {best.it} (objective {best.obj:.4f})")
    else:
        state, d, cons = result.state, rec[-1].diagnostics, rec[-1].constraints
        print("no feasible iterate; reporting the last one")
    grey = float(((state.design.xbar > 0.05) & (state.design.xbar < 0.95)).mean())
    summary = {
        "converged": result.converged, "iterations": result.iterations,
        "best_feasible_iteration": best.it,
        "constraints": dict(zip(formulation.constraint_names, map(float, cons))),
        "perf": d.get("perf"), "perf_A": d.get("perf_A"), "perf_B": d.get("perf_B"),
        "free_support": d.get("free_support"), "mean_freq_hz": d.get("mean_freq_hz"),
        "freq_A": state.modes[0].frequency, "freq_B": state.modes[1].frequency,
        "solid_fraction": state.design.volume_fraction, "grey_fraction": grey,
        "beta": driver.continuation.beta,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "design.npz", x=state.design.x, xbar=state.design.xbar,
                        phi_a=state.modes[0].phi_full, phi_b=state.modes[1].phi_full)
    print(json.dumps({k: summary[k] for k in ("converged", "iterations", "best_feasible_iteration", "perf", "perf_A", "perf_B",
                                                 "free_support", "freq_A", "freq_B",
                                                 "solid_fraction", "grey_fraction", "beta")}, indent=1))
    print("constraints", summary["constraints"])
    print(f"written to {outdir}/")


if __name__ == "__main__":
    main()
