"""A two-mode ultrasonic-motor stator, designed by cutting holes in one plate.

A free phosphor-bronze plate carries a driving tip at its centre.  Two of its
bending modes are tuned to the same frequency:

* the **push** mode (A), with the tip at an antinode -- target ``=``, two
  nodal lines across the plate;
* the **drag** mode (B), with the tip on a nodal line, so the plate tilts
  under it and drags a slider along ``y`` -- target ``#``, the line through
  the tip and two lines across it.

The plate is held at the four crossings of the ``=`` and the ``#``, where both
modes are still.  The holes are designed by the level-set method of the paper
with the loss of :class:`chladni_topopt.usm.StatorFormulation`: each pattern by
the paper's signed loss, plus matched frequencies, one strain sign under each
piezo patch, and the tip motion.  The design is mirror-symmetric about both
centre lines.

The plate is 2.4 x 2.0 x 0.2 m, the paper's plate, so the level-set settings
carry over unchanged.  A Mindlin plate's mode shapes depend only on its
proportions and its frequencies scale as 1/size, so the design is equally a
48 x 40 x 4 mm stator at 50 times the frequencies (``--scale``).

    python examples/usm_stator.py --inspect          # initial spectrum, by symmetry
    python examples/usm_stator.py --quick            # 60 x 50 preview
    python examples/usm_stator.py                    # 120 x 100

Results go to ``results/usm_stator/`` (``results/usm_stator_quick/``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chladni_topopt.bc import FreeEdges  # noqa: E402
from chladni_topopt.config import (  # noqa: E402
    MaterialConfig,
    MeshConfig,
    OptimizerConfig,
    ProblemConfig,
    TargetConfig,
)
from chladni_topopt.io import save_history  # noqa: E402
from chladni_topopt.levelset import LevelSetConfig, build_levelset_problem  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.metrics import nodal_line_fit, nodal_lines  # noqa: E402
from chladni_topopt.regularizers import count_holes  # noqa: E402
from chladni_topopt.usm import (  # noqa: E402
    PatchLaminate,
    StatorFormulation,
    StatorGeometry,
    StatorPerformanceFormulation,
    laminated_assembler,
    patch_elements,
)

#: Phosphor bronze (CuSn8), a common stator metal.
BRONZE = MaterialConfig(e1=110e9, rho1=8800.0, poisson=0.3)
ELEMENT = 0.02
#: Spectrum positions (1-based, rigid-body modes included) of the push and
#: drag modes of the initial perforated plate; ``--inspect`` lists them.
PUSH_MODE, DRAG_MODE = 6, 7


@dataclass(frozen=True)
class PenalisedErsatz(SolidVoidErsatz):
    """Stiffness ``e (e_void + (1 - e_void) xbar^power)``, mass linear as before.

    With ``power = 1`` a grey element is as stiff for its weight as the plate,
    and a design can lean on a band of intermediate density that the cut
    plate does not have.  With ``power = 3`` grey is soft for its weight and
    behaves like the hole it becomes when the plate is cut.
    """

    power: float = 3.0

    def youngs(self, xbar):
        return self.e * (self.e_void + (1.0 - self.e_void) * np.asarray(xbar) ** self.power)

    def d_youngs(self, xbar):
        x = np.maximum(np.asarray(xbar), 0.0)
        return self.e * (1.0 - self.e_void) * self.power * x ** (self.power - 1.0)


def penalise(problem, power: float):
    """Swap the problem's material for :class:`PenalisedErsatz` (analysis and adjoint)."""
    if power == 1.0:
        return problem
    base = problem.analysis.material
    material = PenalisedErsatz(e=base.e, rho=base.rho, e_void=base.e_void,
                               rho_void=base.rho_void, power=power)
    problem.analysis.material = material
    problem.analysis.sensitivity.material = material
    return problem


def laminate(problem, reference: str | None, thickness: float = 0.05, efficiency: float = 1.0,
             shear_lag: float | None = None):
    """Bond the piezo patches into the plate model (analysis and adjoint).

    ``reference`` is ``None`` (bare plate under the patches, the default) or a
    :class:`~chladni_topopt.usm.PatchLaminate` reference surface,
    ``"neutral"`` or ``"plate"``; ``shear_lag`` switches to the edge-loss
    model (see the class).  The patches are frozen solid, so the laminate is
    a constant addition to ``K`` and ``M``.
    """
    if reference in (None, "off"):
        return problem
    material = problem.analysis.material
    geom = StatorGeometry()
    assembler = laminated_assembler(
        problem.analysis.assembler, patch_elements(problem.mesh, geom),
        PatchLaminate(thickness=thickness, reference=reference, efficiency=efficiency,
                      shear_lag=shear_lag),
        material.e, material.rho, geom,
    )
    problem.analysis.assembler = assembler
    problem.analysis.sensitivity.assembler = assembler
    problem.assembler = assembler
    return problem


def build(args):
    geom = StatorGeometry()
    mesh = MeshConfig(lx=geom.lx, ly=geom.ly, nx=round(geom.lx / ELEMENT),
                      ny=round(geom.ly / ELEMENT), thickness=0.2)
    targets = [
        TargetConfig(loops=(), open_curves=tuple(geom.push_curves()),
                     mode_index=args.push_mode - 1, side_mode="parity"),
        TargetConfig(loops=(), open_curves=tuple(geom.drag_curves()),
                     mode_index=args.drag_mode - 1, side_mode="parity"),
    ]
    config = ProblemConfig(
        targets=targets, mesh=mesh, material=BRONZE, boundary=FreeEdges(), n_modes=12,
        optimizer=OptimizerConfig(max_iterations=args.iterations, tol=args.tol),
        solver=args.solver,
    )
    factor = getattr(args, "coarsen", None) or (2 if args.quick else 1)
    if factor > 1:
        config = config.coarsen(factor)
    # With a shear-lag patch model the patch charge counts the share of the
    # plate's strain the piezo layer takes up, as the laminate's stiffness does.
    charge = None
    if getattr(args, "patch_laminate", "off") not in (None, "off") and getattr(args, "shear_lag", None):
        charge = PatchLaminate(thickness=args.patch_t, shear_lag=args.shear_lag).efficiencies(
            config.mesh.build(), geom)
    if getattr(args, "loss", "pattern") == "perf":
        # Performance loss: tip-ellipse area, matched frequencies, one strain
        # sign per patch, and a support point still in both modes, wherever
        # it falls.  No nodal-line targets, so no corridors either.
        args.no_protect = True
        formulation = StatorPerformanceFormulation(
            mesh=config.mesh.build(), geometry=geom, split=args.split,
            split_target=getattr(args, "split_target", 0.0), kappa_patch=args.kappa_patch,
            support_max=getattr(args, "support_max", 0.0025),
            freq_hz=getattr(args, "freq_hz", None), freq_tol=getattr(args, "freq_tol", 0.02),
            charge_efficiency=charge,
        )
    else:
        formulation = StatorFormulation(
            mesh=config.mesh.build(), geometry=geom, split=args.split,
            split_target=getattr(args, "split_target", 0.0),
            kappa_patch=args.kappa_patch, support_weight=getattr(args, "support_weight", 0.0),
            charge_efficiency=charge,
        )
    config = replace(config, formulation=formulation)
    levelset = LevelSetConfig(
        holes=tuple(args.holes),
        symmetric=True,
        symmetric_y=True,
        solid_regions=geom.solid_regions(),
        eigen_shift=-1.0e4,
        protect_target=not args.no_protect,
        perimeter_weight=args.perimeter_weight,
        live_edge=args.live_edge,
        # A smaller floor on the boundary move lets the split settle inside
        # its tolerance instead of stepping across it (default: the paper's).
        step_min=getattr(args, "step_min", None) or LevelSetConfig.step_min,
        width=getattr(args, "width", None) or LevelSetConfig.width,
        step=getattr(args, "step", None) or LevelSetConfig.step,
        hole_radius=getattr(args, "hole_radius", None) or LevelSetConfig.hole_radius,
        smooth_length=getattr(args, "smooth_length", None) or LevelSetConfig.smooth_length,
    )
    return geom, config, levelset


def symmetry_table(mesh, solution, n):
    """Parity of each mode's ``w`` about the two centre lines."""
    w = solution.full[0::3].reshape(mesh.nx + 1, mesh.ny + 1, -1)
    rows = []
    for q in range(min(n, w.shape[2])):
        W = w[:, :, q]
        norm = np.sum(W * W)
        rows.append((q + 1, float(solution.frequencies[q]),
                     float(np.sum(W * W[::-1]) / norm), float(np.sum(W * W[:, ::-1]) / norm)))
    return rows


class FirstState:
    """Keeps the modal state of iteration 0, for before/after comparisons."""

    def __init__(self):
        self.state = None

    def __call__(self, it, state, responses, history):
        if self.state is None:
            self.state = state


def metrics(problem, geom, state, diag, scale):
    mesh, dofs = problem.mesh, problem.dofs
    xbar = state.design.xbar
    out = {}
    for mode, curves, tag in zip(state.modes, (geom.push_curves(), geom.drag_curves()), "AB"):
        fit = nodal_line_fit(mesh, mode.phi_full, open_curves=curves, dofs=dofs, solid=xbar)
        out[f"mode_{tag}"] = {
            "spectrum_position": mode.index + 1,
            "frequency_hz": mode.frequency,
            "frequency_scaled_khz": mode.frequency * scale / 1e3,
            "traced": fit.traced,
            "mean_gap_mm": 1e3 * fit.mean_gap,
            "band_ratio": diag[f"band_ratio_{tag}"],
            "sign_agreement": diag[f"sign_agreement_{tag}"],
            "patch_uniformity": diag[f"patch_uniformity_{tag}"],
            "coupling_vs_initial": diag[f"coupling_{tag}"],
            "crosstalk": diag[f"crosstalk_{tag}"],
            "support_amplitude": diag[f"support_{tag}"],
            "tip_vs_initial": diag[f"tip_{tag}"],
        }
    fa, fb = (m.frequency for m in state.modes)
    out["split_percent"] = 100.0 * (fb - fa) / (0.5 * (fa + fb))
    out["solid_fraction"] = state.design.volume_fraction
    out["holes"] = count_holes(mesh, xbar)
    return out


def tip_output(problem, geom, modes, charge=None):
    """Absolute ``[P_A, P_B]``, ``P_s = |Q_s m_s| / lambda_s``, of ``(phi_full, lambda)`` pairs.

    The modes are mass-normalised; ``Q_s`` is patch group ``s``'s charge and
    ``m_A = w``, ``m_B = theta_x`` at the tip, as in
    :class:`~chladni_topopt.usm.StatorPerformanceFormulation`.
    """
    f = StatorFormulation(mesh=problem.mesh, geometry=geom, charge_efficiency=charge)
    out = []
    for (phi, lam), w, dof in zip(modes, f._patch_w, (f._tip_w, f._tip_tx)):
        _, q, _ = f._patch(w, phi)
        out.append(float(abs(q * phi[dof]) / lam))
    return out


def plain_plate_modes(problem, references):
    """Push and drag modes of the uncut plate (``xbar = 1``), same model and material law.

    Picked by MAC of ``w`` against ``references`` (the start's push and drag
    modes), skipping rigid-body modes.  Returns ``[(phi_full, lambda)]`` and
    the two MAC values.
    """
    an = problem.analysis
    ones = np.ones(problem.mesh.n_elem)
    k = an.assembler.stiffness(an.material.youngs(ones))
    m = an.assembler.mass(an.material.density(ones))
    sol = an.eigen_solver.solve(k, m, problem.dofs)
    nd = problem.mesh.ndof_per_node
    picks, macs = [], []
    for ref in references:
        r = ref[0::nd]

        def mac(j):
            w = sol.full[0::nd, j]
            return float((w @ r) ** 2 / ((w @ w) * (r @ r))) if sol.values[j] > 1.0 else 0.0

        j = max(range(sol.full.shape[1]), key=mac)
        picks.append((sol.full[:, j], float(sol.values[j])))
        macs.append(mac(j))
    return picks, macs


def plot_design(problem, geom, state, title, path):
    mesh = problem.mesh
    xs = np.linspace(0, mesh.lx, mesh.nx + 1)
    ys = np.linspace(0, mesh.ly, mesh.ny + 1)
    img = state.design.xbar.reshape(mesh.nx, mesh.ny).T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=0, vmax=1)
    for g, color in zip(geom.patch_groups(), ("tab:orange", "tab:purple")):
        for (x0, y0, x1, y1), pol in zip(g.rects, g.polarity):
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.6))
            ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), f"P{g.name}{'+' if pol > 0 else '-'}",
                    ha="center", va="center", color=color, fontsize=8)
    ax.plot(*geom.supports.T, "s", color="tab:green", ms=7, label="supports")
    ax.plot(*geom.tip, "*", color="tab:red", ms=13, label="tip")
    ax.set_title("design (grey: plate, white: holes)")
    ax.legend(loc="upper right", fontsize=7)
    for ax, mode, curves, name in zip(
        axes[1:], state.modes, (geom.push_curves(), geom.drag_curves()), ("push A", "drag B")
    ):
        w = mode.phi_full[0::3].reshape(mesh.nx + 1, mesh.ny + 1).T
        lim = np.abs(w).max()
        ax.imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=-1, vmax=1.4)
        ax.contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
        for line in nodal_lines(mesh, mode.phi_full, problem.dofs, solid=state.design.xbar):
            ax.plot(line[:, 0], line[:, 1], "k-", lw=1.4)
        for c in curves:
            ax.plot(c[:, 0], c[:, 1], "--", color="tab:blue", lw=1.0)
        ax.plot(*geom.supports.T, "s", color="tab:green", ms=6)
        ax.plot(*geom.tip, "*", color="tab:red", ms=11)
        ax.set_title(f"{name}: {mode.frequency:.1f} Hz (mode {mode.index + 1})")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(0, mesh.lx)
        ax.set_ylim(0, mesh.ly)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history, path):
    f = history.target_frequencies
    it = np.arange(len(f))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    axes[0].plot(it, f[:, 0], label="push A")
    axes[0].plot(it, f[:, 1], label="drag B")
    axes[0].set_ylabel("frequency (Hz)")
    axes[0].legend()
    split = 100 * np.abs(f[:, 1] - f[:, 0]) / (0.5 * (f[:, 0] + f[:, 1]))
    axes[1].semilogy(it, np.maximum(split, 1e-4))
    axes[1].set_ylabel("|f_B - f_A| / f (%)")
    if "perf" in history.records[0].diagnostics:
        for key, label in (("perf_A", "push at tip"), ("perf_B", "drag at tip"), ("perf", "ellipse area")):
            axes[2].plot(it, history.diagnostic(key), label=label)
        axes[2].set_ylabel("tip motion per volt / start")
    else:
        for key, label in (("band_ratio_A", "band ratio A"), ("band_ratio_B", "band ratio B")):
            axes[2].semilogy(it, history.diagnostic(key), label=label)
        axes[2].set_ylabel("r / r0")
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="half-resolution preview")
    parser.add_argument("--inspect", action="store_true", help="list the initial spectrum and stop")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--push-mode", type=int, default=PUSH_MODE)
    parser.add_argument("--drag-mode", type=int, default=DRAG_MODE)
    parser.add_argument("--holes", type=int, nargs=2, default=(5, 4))
    parser.add_argument("--split", type=float, default=0.005, help="allowed |f_B - f_A| / f")
    parser.add_argument("--loss", choices=["pattern", "perf"], default="pattern",
                        help="pattern: nodal lines on the target curves (the paper's loss); "
                             "perf: tip-ellipse area with free support point")
    parser.add_argument("--support-max", type=float, default=0.0025,
                        help="perf loss: bound on w_A^2/msq_A + w_B^2/msq_B at the support")
    parser.add_argument("--freq-hz", type=float, default=None,
                        help="perf loss: operating frequency of the full-size plate (mean of A and B)")
    parser.add_argument("--freq-tol", type=float, default=0.02)
    parser.add_argument("--split-target", type=float, default=0.0,
                        help="model split to aim at, as a fraction; minus the measured "
                             "model-to-cut bias gives a cut plate with equal frequencies")
    parser.add_argument("--kappa-patch", type=float, default=0.05)
    parser.add_argument("--patch-laminate", choices=["off", "neutral", "plate"], default="off",
                        help="model the piezo patches as a PZT-5A layer bonded under the plate: "
                             "bending about the section's neutral surface or the plate's mid-plane")
    parser.add_argument("--patch-t", type=float, default=0.05,
                        help="piezo layer thickness at model scale, m (with --patch-laminate)")
    parser.add_argument("--shear-lag", type=float, default=None,
                        help="shear-lag length of the patches at model scale, m: edge losses in "
                             "the laminate's stiffness and in the patch charge (with --patch-laminate)")
    parser.add_argument("--patch-efficiency", type=float, default=1.0,
                        help="fraction of the piezo layer's modulus the laminate carries "
                             "(edge effect of patches a few plate thicknesses wide)")
    parser.add_argument("--power", type=float, default=1.0,
                        help="stiffness exponent of the ersatz void: E ~ xbar^power, mass linear")
    parser.add_argument("--step-min", type=float, default=None,
                        help="floor of the level-set boundary move, metres (default 0.002)")
    parser.add_argument("--hole-radius", type=float, default=None,
                        help="initial hole radius as a fraction of the hole spacing (default 0.35)")
    parser.add_argument("--smooth-length", type=float, default=None,
                        help="length over which the boundary speed is smoothed, m (default 0.057)")
    parser.add_argument("--width", type=float, default=None,
                        help="Heaviside half-width in metres (default: the paper's 0.08)")
    parser.add_argument("--step", type=float, default=None,
                        help="initial boundary move per iteration in metres (default 0.008)")
    parser.add_argument("--init", type=Path, default=None,
                        help="start from the nodal Phi saved in a design.npz (polish stage)")
    parser.add_argument("--support-weight", type=float, default=0.0,
                        help="weight of the support motion of both modes in the objective")
    parser.add_argument("--perimeter-weight", type=float, default=0.2)
    parser.add_argument("--live-edge", action="store_true", help="let the outline move inward too")
    parser.add_argument("--no-protect", action="store_true", help="let holes cross the target lines")
    parser.add_argument("--scale", type=float, default=50.0,
                        help="report frequencies for a plate this many times smaller")
    parser.add_argument("--solver", choices=["auto", "superlu", "pardiso"], default="auto")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = Path("results") / ("usm_stator_quick" if args.quick else "usm_stator")

    geom, config, levelset = build(args)
    problem = penalise(build_levelset_problem(config, levelset), args.power)
    problem = laminate(problem, args.patch_laminate, args.patch_t, args.patch_efficiency, args.shear_lag)
    if args.init is not None:
        # Polish: restart from a saved design, typically with a narrower
        # Heaviside band so the grey boundary the model sees is closer to the
        # cut plate.  Frozen regions are re-imposed by the problem as usual.
        phi = np.load(args.init)["phi"]
        if phi.shape != problem.x0.shape:
            raise ValueError(f"{args.init}: Phi has {phi.shape}, mesh needs {problem.x0.shape}")
        problem = replace(problem, initial=phi)

    if args.inspect:
        state = problem.analysis.solve(problem.x0)
        print("mode  f (Hz)   x-parity  y-parity   (+1 even, -1 odd; ~0 = rigid/mixed)")
        for q, f, sx, sy in symmetry_table(problem.mesh, state.solution, 12):
            mark = {args.push_mode: "  <- push A", args.drag_mode: "  <- drag B"}.get(q, "")
            print(f"{q:4d} {f:8.1f}   {sx:+.2f}     {sy:+.2f}{mark}")
        return

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    first = FirstState()
    problem.driver.callbacks = [first]
    print(f"mesh {problem.mesh.nx} x {problem.mesh.ny}, push mode {args.push_mode}, "
          f"drag mode {args.drag_mode}, split tolerance {100 * args.split:.2f}%")
    result = problem.run()
    save_history(outdir / "history.json", result.history)

    records = result.history.records
    before = metrics(problem, geom, first.state, records[0].diagnostics, args.scale)
    after = metrics(problem, geom, result.state, records[-1].diagnostics, args.scale)
    summary = {
        "converged": result.converged,
        "iterations": result.iterations,
        "constraints": dict(zip(config.formulation.constraint_names,
                                map(float, records[-1].constraints))),
        "initial": before,
        "final": after,
        "scale": args.scale,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    inner = problem.analysis.formulation
    inner = getattr(inner, "inner", inner)
    if getattr(inner, "perf_ref", None):
        # Absolute tip motion per volt (P_A, P_B), comparable across runs with
        # different starting designs; "perf" diagnostics are relative to the start.
        d = records[-1].diagnostics
        summary["perf_abs"] = {"A": d["perf_A"] * inner.perf_ref[0],
                               "B": d["perf_B"] * inner.perf_ref[1]}
        summary["perf_abs"]["area"] = summary["perf_abs"]["A"] * summary["perf_abs"]["B"]
    # Absolute output per volt of the uncut plate and of the start, in this
    # run's model, so histories can be read relative to the plain plate.
    inner_f = getattr(config.formulation, "inner", config.formulation)
    charge = getattr(inner_f, "charge_efficiency", None)
    start = [(m.phi_full, m.value) for m in first.state.modes]
    plain, plain_mac = plain_plate_modes(problem, [phi for phi, _ in start])
    summary["P_plain"] = tip_output(problem, geom, plain, charge)
    summary["P_plain_mac"] = plain_mac
    summary["f_plain_hz"] = [float(np.sqrt(lam) / (2 * np.pi)) for _, lam in plain]
    summary["P_start"] = tip_output(problem, geom, start, charge)
    summary["P_final"] = tip_output(problem, geom, [(m.phi_full, m.value) for m in result.state.modes],
                                    charge)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "design.npz", phi=result.x, xbar=result.state.design.xbar,
                        xbar0=first.state.design.xbar, phi0=problem.x0,
                        phi_a=result.state.modes[0].phi_full, phi_b=result.state.modes[1].phi_full)

    plot_design(problem, geom, first.state, "initial perforated plate", outdir / "initial.png")
    plot_design(problem, geom, result.state, "optimised stator", outdir / "design.png")
    plot_history(result.history, outdir / "history.png")

    for label, m in (("initial", before), ("final", after)):
        a, b = m["mode_A"], m["mode_B"]
        print(f"\n{label}: split {m['split_percent']:+.2f}%  holes {m['holes']}  "
              f"solid {m['solid_fraction']:.3f}")
        for tag, x in (("A push", a), ("B drag", b)):
            print(f"  {tag}: {x['frequency_hz']:7.1f} Hz ({x['frequency_scaled_khz']:.1f} kHz at 1/{args.scale:g})"
                  f"  traced {100 * x['traced']:5.1f}%  gap {x['mean_gap_mm']:5.1f} mm"
                  f"  patch u {x['patch_uniformity']:.3f}  support {x['support_amplitude']:.3f}"
                  f"  crosstalk {x['crosstalk']:.1e}")
    print(f"\nconverged={result.converged} after {result.iterations} iterations; written to {outdir}/")


if __name__ == "__main__":
    main()
