"""Boundary design for vehicle and robot hardware: four single-mode applications.

All four cut holes in one metal plate with the paper's level-set method,
mirror-symmetric about both centre lines.  The plate is 2.0 x 2.0 x 0.2 m or
2.4 x 2.0 x 0.2 m so the paper's level-set settings carry over unchanged; a
Mindlin plate's mode shapes depend only on its proportions, and its
frequencies scale as 1/size (``--scale``).

``projector``  Flexural sonar / airborne-ultrasound projector.  A rim-clamped
               aluminium bender plate driven at its centre, in a high mode.
               (A free plate cannot work: every elastic mode of a free plate
               has zero net momentum, sum rho w dA = 0, holes or not.)  Loss: :class:`InPhaseFormulation` over the whole
               solid face, i.e. on-axis pressure against a piston.
``haptics``    Ultrasonic friction-modulation panel.  A free glass panel
               whose touch area must hold no nodal line; holes only in the
               frame around it.  Loss: :class:`InPhaseFormulation` over the
               touch area, with its share of the motion held.
``harvester``  Piezo energy harvester on a clamped aluminium skin panel.  The
               fundamental mode is retuned to the excitation frequency and its
               coupling to a centre patch raised.  Loss:
               :class:`HarvesterFormulation`.
``mount``      Equipment mount on a clamped aluminium panel.  The panel mode
               nearest the excitation is moved until its nodal lines run
               through the four feet of an equipment box, at the same
               frequency.  Loss: :class:`.field6.NodalMountFormulation`.

    python examples/field6_apps.py projector --inspect
    python examples/field6_apps.py projector --quick
    python examples/field6_apps.py projector

Results go to ``results/field6_<app>[_quick]/``.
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

from chladni_topopt.bc import ClampedEdges, FreeEdges  # noqa: E402
from chladni_topopt.config import (  # noqa: E402
    MaterialConfig,
    MeshConfig,
    OptimizerConfig,
    ProblemConfig,
    TargetConfig,
)
from chladni_topopt.field6 import (  # noqa: E402
    HarvesterFormulation,
    InPhaseFormulation,
    NodalMountFormulation,
)
from chladni_topopt.io import save_history  # noqa: E402
from chladni_topopt.levelset import LevelSetConfig, build_levelset_problem  # noqa: E402
from chladni_topopt.metrics import nodal_lines  # noqa: E402
from chladni_topopt.regularizers import count_holes  # noqa: E402
from chladni_topopt.usm import PatchGroup  # noqa: E402

ALUMINIUM = MaterialConfig(e1=70e9, rho1=2700.0, poisson=0.33)
GLASS = MaterialConfig(e1=72e9, rho1=2500.0, poisson=0.22)
ELEMENT = 0.02
Rect = tuple[float, float, float, float]


def _box(cx, cy, hx, hy) -> Rect:
    return (cx - hx, cy - hy, cx + hx, cy + hy)


@dataclass(frozen=True)
class MountLayout:
    """Duck-types :class:`.anchors.ResonatorLayout`: the box's feet are the anchors.

    ``electrode`` is the whole plate and its guard is switched off
    (``electrode_min = 0``): a panel mode that moves away from the box is
    welcome.  The frequency band keeps the mode at the excitation.
    """

    lx: float = 2.4
    ly: float = 2.0
    feet: tuple[float, float] = (0.45, 0.35)  # half-spacing of the feet in x and y
    pad: float = 0.06

    @property
    def anchor_points(self) -> np.ndarray:
        cx, cy = 0.5 * self.lx, 0.5 * self.ly
        hx, hy = self.feet
        return np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx - hx, cy + hy], [cx + hx, cy + hy]])

    @property
    def electrode(self) -> Rect:
        return (0.0, 0.0, self.lx, self.ly)

    def solid_regions(self) -> tuple[Rect, ...]:
        p = self.pad
        return tuple((x - p, y - p, x + p, y + p) for x, y in self.anchor_points)


# -- the four setups ------------------------------------------------------
#
# Each returns (description dict, material, boundary, plate size, solid
# regions, formulation factory, mode default, hole grid default, scale).

def setup(app: str):
    if app == "projector":
        lx = ly = 2.0
        drive = _box(1.0, 1.0, 0.1, 0.1)
        return dict(
            material=ALUMINIUM, boundary=ClampedEdges(), lx=lx, ly=ly, shift=0.0,
            solid=(drive,), mode=16, holes=(6, 6), scale=20.0,
            make=lambda mesh, a: InPhaseFormulation(
                mesh=mesh, region=None, weight_by_solid=True, drive=drive,
                freq_tol=a.freq_tol, share_min=0.0, drive_min=a.guard_min, ipr_min=a.ipr_min),
            region=None, points=np.array([[1.0, 1.0]]), rects=(drive,),
            note="rim-clamped Al bender plate, driver at the centre; 1/20 scale: 100 x 100 x 10 mm",
        )
    if app == "haptics":
        lx, ly = 2.4, 2.0
        # Half-size of the touch area in metres, "hx,hy" (FIELD6_TOUCH): a
        # node-free area must fit inside the bound r0 = 2.405 / k of
        # tools/field6/inphase_haptics_bound.py.
        import os
        hx, hy = (float(v) for v in os.environ.get("FIELD6_TOUCH", "0.55,0.45").split(","))
        touch = _box(1.2, 1.0, hx, hy)
        return dict(
            material=GLASS, boundary=FreeEdges(), lx=lx, ly=ly, shift=-1.0e4,
            solid=(touch,), mode=18, holes=(6, 5), scale=40.0,
            make=lambda mesh, a: InPhaseFormulation(
                mesh=mesh, region=touch, weight_by_solid=False, drive=None,
                freq_tol=a.freq_tol, share_min=a.guard_min, drive_min=0.0),
            region=touch, points=np.empty((0, 2)), rects=(touch,),
            note="free glass panel, touch area kept solid; 1/40 scale: 60 x 50 x 5 mm",
        )
    if app == "harvester":
        lx, ly = 2.4, 2.0
        patch = _box(1.2, 1.0, 0.3, 0.25)
        group = PatchGroup("H", (patch,), (1.0,))
        return dict(
            material=ALUMINIUM, boundary=ClampedEdges(), lx=lx, ly=ly, shift=0.0,
            solid=(patch,), mode=1, holes=(6, 5), scale=10.0,
            make=lambda mesh, a: HarvesterFormulation(
                mesh=mesh, patch=group, freq_hz=a.freq_hz, freq_tol=a.freq_tol),
            region=None, points=np.empty((0, 2)), rects=(patch,),
            note="clamped Al skin panel, piezo patch at the centre; 1/10 scale: 240 x 200 x 20 mm",
        )
    if app == "mount":
        layout = MountLayout()
        return dict(
            material=ALUMINIUM, boundary=ClampedEdges(), lx=layout.lx, ly=layout.ly, shift=0.0,
            solid=layout.solid_regions(), mode=6, holes=(6, 5), scale=10.0,
            make=lambda mesh, a: NodalMountFormulation(
                mesh=mesh, feet=layout.anchor_points, pad=layout.pad, lever=a.lever,
                freq_tol=a.freq_tol, ipr_min=a.ipr_min),
            region=None, points=layout.anchor_points, rects=(),
            note="clamped Al panel, equipment box on four feet; 1/10 scale: 240 x 200 x 20 mm",
        )
    raise ValueError(app)


def build(args):
    s = setup(args.app)
    mesh = MeshConfig(lx=s["lx"], ly=s["ly"], nx=round(s["lx"] / ELEMENT),
                      ny=round(s["ly"] / ELEMENT), thickness=0.2)
    # The target only names the mode for MAC tracking; no loss here uses its zones.
    loop = np.array([[0.3, 0.3], [s["lx"] - 0.3, 0.3], [s["lx"] - 0.3, s["ly"] - 0.3], [0.3, s["ly"] - 0.3]])
    target = TargetConfig(loops=(loop,), mode_index=(args.mode or s["mode"]) - 1)
    config = ProblemConfig(
        targets=[target], mesh=mesh, material=s["material"], boundary=s["boundary"], n_modes=24,
        optimizer=OptimizerConfig(max_iterations=args.iterations, tol=args.tol),
        solver=args.solver,
    )
    factor = getattr(args, "coarsen", None) or (2 if args.quick else 1)
    if factor > 1:
        config = config.coarsen(factor)
    config = replace(config, formulation=s["make"](config.mesh.build(), args))
    levelset = LevelSetConfig(
        holes=tuple(args.holes or s["holes"]),
        symmetric=True,
        symmetric_y=True,
        solid_regions=s["solid"],
        eigen_shift=s["shift"],
        protect_target=False,
        perimeter_weight=args.perimeter_weight,
        live_edge=args.live_edge,
    )
    return s, config, levelset


class FirstState:
    def __init__(self):
        self.state = None

    def __call__(self, it, state, responses, history):
        if self.state is None:
            self.state = state


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def metrics(app, problem, state, diag, scale):
    mode = state.modes[0]
    out = {
        "spectrum_position": mode.index + 1,
        "frequency_hz": mode.frequency,
        "frequency_scaled_khz": mode.frequency * scale / 1e3,
        "solid_fraction": state.design.volume_fraction,
        "holes": count_holes(problem.mesh, state.design.xbar),
    }
    keys = {
        "projector": ("in_phase", "freq_error", "drive_ratio"),
        "haptics": ("in_phase", "freq_error", "share_ratio"),
        "harvester": ("coupling_vs_initial", "patch_uniformity", "freq_error"),
        "mount": ("feet_ratio", "feet_w", "feet_rotation", "freq_error", "worst_foot",
                  "participation_vs_initial"),
    }[app]
    out.update({k: float(diag[k]) for k in keys})
    if app == "projector":
        out["participation_vs_initial"] = float(diag["participation_vs_initial"])
    if app == "mount":
        out["per_foot_w"] = _inner(problem).per_foot(mode.phi_full, state.design.xbar).tolist()
    return out


def plot(problem, s, state, title, path):
    mesh = problem.mesh
    xs = np.linspace(0, mesh.lx, mesh.nx + 1)
    ys = np.linspace(0, mesh.ly, mesh.ny + 1)
    img = state.design.xbar.reshape(mesh.nx, mesh.ny).T
    mode = state.modes[0]
    w = mode.phi_full[0::3].reshape(mesh.nx + 1, mesh.ny + 1).T
    lim = np.abs(w).max()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("design (black: plate, white: holes)")
    axes[1].imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=-1, vmax=1.4)
    axes[1].contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
    for line in nodal_lines(mesh, mode.phi_full, problem.dofs, solid=state.design.xbar):
        axes[1].plot(line[:, 0], line[:, 1], "k-", lw=1.4)
    axes[1].set_title(f"mode {mode.index + 1}: {mode.frequency:.1f} Hz")
    for ax in axes:
        for x0, y0, x1, y1 in s["rects"]:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="tab:orange", lw=1.6))
        if len(s["points"]):
            ax.plot(*s["points"].T, "s", color="tab:green", ms=7)
        ax.set_aspect("equal")
        ax.set_xlim(0, mesh.lx)
        ax.set_ylim(0, mesh.ly)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(app, history, path):
    it = np.arange(len(history.records))
    keys = {
        "projector": ("in_phase", "drive_ratio", "freq_error"),
        "haptics": ("in_phase", "share_ratio", "freq_error"),
        "harvester": ("coupling_vs_initial", "patch_uniformity", "freq_error"),
        "mount": ("feet_ratio", "worst_foot", "participation_vs_initial"),
    }[app]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, k in zip(axes, keys):
        y = history.diagnostic(k)
        (ax.semilogy if k == "feet_ratio" else ax.plot)(it, y)
        ax.set_ylabel(k)
        ax.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect(problem, s, args):
    """Spectrum with parity and the application's measure per mode."""
    state = problem.analysis.solve(problem.x0)
    sol = state.solution
    mesh = problem.mesh
    w = sol.full[0::3].reshape(mesh.nx + 1, mesh.ny + 1, -1)
    inner = _inner(problem)
    xbar = state.design.xbar
    print(f"{s['note']}\nmode  f (Hz)  scaled kHz  x-par  y-par  measure")
    for q in range(w.shape[2]):
        W = w[:, :, q]
        n = np.sum(W * W)
        phi = sol.full[:, q]
        if isinstance(inner, InPhaseFormulation):
            meas = f"in-phase u = {inner.in_phase(phi, xbar)[0]:.3f}"
        elif isinstance(inner, HarvesterFormulation):
            Q, _, u, _ = inner.charge(phi)
            lam = (2 * np.pi * sol.frequencies[q]) ** 2
            meas = f"coupling Q^2/lam = {Q * Q / max(lam, 1e-9):.3e}  patch u = {u:.3f}"
        else:
            meas = f"worst foot |w|/rms = {inner.per_foot(phi, xbar).max():.3f}"
        mark = "  <-" if q + 1 == (args.mode or s["mode"]) else ""
        print(f"{q + 1:4d} {sol.frequencies[q]:8.1f} {sol.frequencies[q] * s['scale'] / 1e3:9.2f}"
              f"   {np.sum(W * W[::-1]) / n:+.2f}  {np.sum(W * W[:, ::-1]) / n:+.2f}  {meas}{mark}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("app", choices=["projector", "haptics", "harvester", "mount"])
    parser.add_argument("--quick", action="store_true", help="half-resolution preview")
    parser.add_argument("--inspect", action="store_true", help="list the initial spectrum and stop")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--mode", type=int, default=None, help="spectrum position, 1-based")
    parser.add_argument("--holes", type=int, nargs=2, default=None)
    parser.add_argument("--freq-tol", type=float, default=0.02)
    parser.add_argument("--freq-hz", type=float, default=None,
                        help="harvester: target frequency of the full-size plate (default: initial)")
    parser.add_argument("--retune", type=float, default=None,
                        help="harvester: target frequency as a multiple of the initial one")
    parser.add_argument("--guard-min", type=float, default=0.5)
    parser.add_argument("--lever", type=float, default=0.2)
    parser.add_argument("--ipr-min", type=float, default=0.7,
                        help="participation guard (mount, projector); 0 turns it off")
    parser.add_argument("--perimeter-weight", type=float, default=0.2)
    parser.add_argument("--live-edge", action="store_true")
    parser.add_argument("--solver", choices=["auto", "superlu", "pardiso"], default="auto")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = Path("results") / f"field6_{args.app}{args.tag}{'_quick' if args.quick else ''}"

    if args.retune is not None:
        # Solve the initial design once to turn the multiple into hertz.
        s, config, levelset = build(args)
        probe = build_levelset_problem(config, levelset, verbose=False)
        st = probe.analysis.solve(probe.x0)
        args.freq_hz = args.retune * st.modes[0].frequency
    s, config, levelset = build(args)
    problem = build_levelset_problem(config, levelset)
    if args.inspect:
        inspect(problem, s, args)
        return

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    first = FirstState()
    problem.driver.callbacks = [first]
    print(f"{args.app}: {s['note']}; mesh {problem.mesh.nx} x {problem.mesh.ny}")
    result = problem.run()
    save_history(outdir / "history.json", result.history)
    records = result.history.records
    before = metrics(args.app, problem, first.state, records[0].diagnostics, s["scale"])
    after = metrics(args.app, problem, result.state, records[-1].diagnostics, s["scale"])
    summary = {
        "app": args.app, "note": s["note"], "args": {k: (str(v) if isinstance(v, Path) else v)
                                                      for k, v in vars(args).items()},
        "converged": result.converged, "iterations": result.iterations,
        "constraints": dict(zip(config.formulation.constraint_names, map(float, records[-1].constraints))),
        "initial": before, "final": after, "scale": s["scale"],
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "design.npz", phi=result.x, xbar=result.state.design.xbar,
                        mode=result.state.modes[0].phi_full, mode0=first.state.modes[0].phi_full,
                        xbar0=first.state.design.xbar)
    plot(problem, s, first.state, f"{args.app}: initial plate", outdir / "initial.png")
    plot(problem, s, result.state, f"{args.app}: optimised", outdir / "design.png")
    plot_history(args.app, result.history, outdir / "history.png")
    for label, m in (("initial", before), ("final", after)):
        print(f"{label:8s} " + "  ".join(
            f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
    print(f"converged={result.converged} after {result.iterations} iterations; written to {outdir}/")


if __name__ == "__main__":
    main()
