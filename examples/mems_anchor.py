"""Anchor placement for a MEMS plate resonator, by designing its release holes.

A free silicon plate is held at four anchors and driven by a centre
electrode in its drum mode (one closed nodal loop, antinode at the centre).
The release holes are designed so that the mode is still at the anchors --
both its displacement and its rotation, which together set the anchor loss --
while the electrode region keeps moving and the frequency stays within 2 %.
The loss is :class:`chladni_topopt.anchors.AnchorFormulation`; the plate is
free (:class:`chladni_topopt.bc.FreeEdges`) and mirror-symmetric about both
centre lines.

The plate is 2.0 x 2.0 x 0.2 m, so the paper's level-set settings carry over;
at 1/10^4 scale (``--scale``) it is a 200 x 200 x 20 um SOI plate, and the
frequencies are 10^4 times higher.

    python examples/mems_anchor.py --inspect                # spectrum, by symmetry
    python examples/mems_anchor.py --quick                  # 50 x 50 preview
    python examples/mems_anchor.py --anchors corners --quick

Results go to ``results/mems_anchor_<anchors>[_quick]/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chladni_topopt.anchors import AnchorFormulation, ResonatorLayout  # noqa: E402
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
from chladni_topopt.metrics import nodal_lines  # noqa: E402
from chladni_topopt.regularizers import count_holes  # noqa: E402

#: Single-crystal silicon along <110>, the usual resonator orientation.
SILICON = MaterialConfig(e1=169e9, rho1=2330.0, poisson=0.28)
ELEMENT = 0.02
#: Spectrum position (1-based, rigid-body modes included) of the drum mode.
DRUM_MODE = 6


def build(args):
    layout = ResonatorLayout(anchors=args.anchors)
    mesh = MeshConfig(lx=layout.lx, ly=layout.ly, nx=round(layout.lx / ELEMENT),
                      ny=round(layout.ly / ELEMENT), thickness=0.2)
    # The target only identifies the mode for MAC tracking; the loss does not
    # use its zones.
    target = TargetConfig(loops=(layout.electrode_loop(),), mode_index=args.mode - 1)
    config = ProblemConfig(
        targets=[target], mesh=mesh, material=SILICON, boundary=FreeEdges(), n_modes=12,
        optimizer=OptimizerConfig(max_iterations=args.iterations, tol=args.tol),
        solver=args.solver,
    )
    factor = getattr(args, "coarsen", None) or (2 if args.quick else 1)
    if factor > 1:
        config = config.coarsen(factor)
    formulation = AnchorFormulation(
        mesh=config.mesh.build(), layout=layout, lever=args.lever,
        electrode_min=args.electrode_min, freq_tol=args.freq_tol,
    )
    config = replace(config, formulation=formulation)
    levelset = LevelSetConfig(
        holes=tuple(args.holes),
        symmetric=True,
        symmetric_y=True,
        solid_regions=layout.solid_regions(),
        eigen_shift=-1.0e4,
        protect_target=False,
        perimeter_weight=args.perimeter_weight,
        live_edge=args.live_edge,
    )
    return layout, config, levelset


class FirstState:
    def __init__(self):
        self.state = None

    def __call__(self, it, state, responses, history):
        if self.state is None:
            self.state = state


def metrics(problem, formulation, state, diag, scale):
    mode = state.modes[0]
    return {
        "spectrum_position": mode.index + 1,
        "frequency_hz": mode.frequency,
        "frequency_scaled_mhz": mode.frequency * scale / 1e6,
        "anchor_ratio": diag["anchor_ratio"],
        "anchor_w": diag["anchor_w"],
        "anchor_rotation": diag["anchor_rotation"],
        "per_anchor_w": formulation.per_anchor(mode.phi_full).tolist(),
        "electrode_ratio": diag["electrode_ratio"],
        "solid_fraction": state.design.volume_fraction,
        "holes": count_holes(problem.mesh, state.design.xbar),
    }


def plot(problem, layout, state, title, path):
    mesh = problem.mesh
    xs = np.linspace(0, mesh.lx, mesh.nx + 1)
    ys = np.linspace(0, mesh.ly, mesh.ny + 1)
    img = state.design.xbar.reshape(mesh.nx, mesh.ny).T
    mode = state.modes[0]
    w = mode.phi_full[0::3].reshape(mesh.nx + 1, mesh.ny + 1).T
    lim = np.abs(w).max()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    axes[0].imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=0, vmax=1)
    x0, y0, x1, y1 = layout.electrode
    axes[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="tab:orange", lw=1.6))
    axes[0].set_title("design (black: plate, white: holes)")
    axes[1].imshow(img, origin="lower", extent=(0, mesh.lx, 0, mesh.ly), cmap="Greys", vmin=-1, vmax=1.4)
    axes[1].contourf(xs, ys, w, 21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
    for line in nodal_lines(mesh, mode.phi_full, problem.dofs, solid=state.design.xbar):
        axes[1].plot(line[:, 0], line[:, 1], "k-", lw=1.4)
    axes[1].set_title(f"target mode: {mode.frequency:.1f} Hz (mode {mode.index + 1})")
    for ax in axes:
        ax.plot(*layout.anchor_points.T, "s", color="tab:green", ms=9, clip_on=False, label="anchors")
        ax.set_aspect("equal")
        ax.set_xlim(0, mesh.lx)
        ax.set_ylim(0, mesh.ly)
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history, path):
    it = np.arange(len(history.records))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    axes[0].semilogy(it, history.diagnostic("anchor_ratio"))
    axes[0].set_ylabel("anchor motion a / a0")
    axes[1].plot(it, history.diagnostic("electrode_ratio"))
    axes[1].set_ylabel("electrode motion t / t0")
    axes[2].plot(it, 100 * history.diagnostic("freq_shift"))
    axes[2].set_ylabel("frequency shift (%)")
    for ax in axes:
        ax.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchors", choices=["midsides", "corners"], default="midsides")
    parser.add_argument("--quick", action="store_true", help="half-resolution preview")
    parser.add_argument("--inspect", action="store_true", help="list the initial spectrum and stop")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--mode", type=int, default=DRUM_MODE)
    parser.add_argument("--holes", type=int, nargs=2, default=(5, 5), help="initial release-hole grid")
    parser.add_argument("--lever", type=float, default=0.2,
                        help="weight of rotation against displacement at the anchors, metres")
    parser.add_argument("--electrode-min", type=float, default=0.5)
    parser.add_argument("--freq-tol", type=float, default=0.02, help="allowed relative frequency shift")
    parser.add_argument("--perimeter-weight", type=float, default=0.2)
    parser.add_argument("--live-edge", action="store_true", help="let the outline move inward too")
    parser.add_argument("--scale", type=float, default=1e4,
                        help="report frequencies for a plate this many times smaller")
    parser.add_argument("--solver", choices=["auto", "superlu", "pardiso"], default="auto")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = Path("results") / f"mems_anchor_{args.anchors}{'_quick' if args.quick else ''}"

    layout, config, levelset = build(args)
    problem = build_levelset_problem(config, levelset)
    formulation = config.formulation

    if args.inspect:
        state = problem.analysis.solve(problem.x0)
        w = state.solution.full[0::3].reshape(problem.mesh.nx + 1, problem.mesh.ny + 1, -1)
        print("mode  f (Hz)   x-parity  y-parity  worst anchor |w|/rms")
        for q in range(w.shape[2]):
            W = w[:, :, q]
            n = np.sum(W * W)
            worst = formulation.per_anchor(state.solution.full[:, q]).max()
            mark = "  <- drum" if q + 1 == args.mode else ""
            print(f"{q + 1:4d} {state.solution.frequencies[q]:8.1f}   {np.sum(W * W[::-1]) / n:+.2f}"
                  f"     {np.sum(W * W[:, ::-1]) / n:+.2f}     {worst:.3f}{mark}")
        return

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    first = FirstState()
    problem.driver.callbacks = [first]
    print(f"mesh {problem.mesh.nx} x {problem.mesh.ny}, {args.anchors} anchors, mode {args.mode}")
    result = problem.run()
    save_history(outdir / "history.json", result.history)

    records = result.history.records
    inner = problem.analysis.formulation
    inner = getattr(inner, "inner", inner)
    before = metrics(problem, inner, first.state, records[0].diagnostics, args.scale)
    after = metrics(problem, inner, result.state, records[-1].diagnostics, args.scale)
    summary = {
        "anchors": args.anchors,
        "converged": result.converged,
        "iterations": result.iterations,
        "constraints": dict(zip(formulation.constraint_names, map(float, records[-1].constraints))),
        "initial": before,
        "final": after,
        "scale": args.scale,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(outdir / "design.npz", phi=result.x, xbar=result.state.design.xbar,
                        mode=result.state.modes[0].phi_full)
    plot(problem, layout, first.state, "initial plate (release-hole grid)", outdir / "initial.png")
    plot(problem, layout, result.state, "optimised release holes", outdir / "design.png")
    plot_history(result.history, outdir / "history.png")

    for label, m in (("initial", before), ("final", after)):
        print(f"{label:8s} f {m['frequency_hz']:7.1f} Hz ({m['frequency_scaled_mhz']:.2f} MHz)  "
              f"anchor a/a0 {m['anchor_ratio']:.4f} (w {m['anchor_w']:.2e}, rot {m['anchor_rotation']:.2e})  "
              f"worst anchor |w|/rms {max(m['per_anchor_w']):.3f}  electrode {m['electrode_ratio']:.2f}  "
              f"holes {m['holes']}  solid {m['solid_fraction']:.3f}")
    print(f"converged={result.converged} after {result.iterations} iterations; written to {outdir}/")


if __name__ == "__main__":
    main()
