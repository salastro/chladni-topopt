"""The paper's letters D, T and U by the level-set method of Wang et al. (2003).

Same plate, supports, targets and Chladni formulation as the density examples,
but the design is the plate's own boundary: the zero contour of a level-set
function ``Phi`` that cuts holes into a single-material (aluminium) plate.
The run starts from a perforated plate, because a level set can move and
merge holes but not open new ones.

    python examples/levelset_letters.py --shape d --quick           # 50 x 60 preview
    python examples/levelset_letters.py --shape t                   # 120 x 100
    python examples/levelset_letters.py --shape u --update adamw    # AdamW on Phi

Each letter is shaped on its own mode, as a single-mode problem, with the
paper's targets: D is Case 1's closed outline on the upright 2 x 2.4 m plate;
T (a bar and stem) and U (an open stroke) are Case 2's, on the sideways
2.4 x 2.0 m plate.  The carriers are not the paper's.  Its modes 5, 7 and 10
belong to the uniform two-material plate; a perforated aluminium plate orders
its modes differently, and a carrier sweep found:

* D -- mode 5, as in the paper.
* T -- mode 9.  The paper's mode 7 gives vertical nodal lines only.
* U -- mode 7.  The paper's mode 10 traces one arm.

``--update hj`` (default) is Wang et al.'s upwind Hamilton-Jacobi step;
``--update adamw`` updates the nodal values of ``Phi`` with AdamW instead.
Results go to ``results/levelset_<shape>_<update>/``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chladni_topopt.checkpoint import FigureCheckpoint  # noqa: E402
from chladni_topopt.config import (  # noqa: E402
    MeshConfig,
    OptimizerConfig,
    ProblemConfig,
    TargetConfig,
)
from chladni_topopt.domain import PlateInDomain  # noqa: E402
from chladni_topopt.formulations import (  # noqa: E402
    ConstraintFormulation,
    SignedPatternFormulation,
)
from chladni_topopt.io import save_design, save_history  # noqa: E402
from chladni_topopt.levelset import LevelSetConfig, build_levelset_problem  # noqa: E402
from chladni_topopt.metrics import nodal_line_fit  # noqa: E402
from chladni_topopt.regularizers import count_holes  # noqa: E402
from chladni_topopt.postprocess import (  # noqa: E402
    DESIGN_STYLES,
    figure_design,
    figure_history,
    plot_selection,
)
from examples.shapes import (  # noqa: E402
    hi_block_loops,
    hi_curves,
    hi_loops,
    letter_d,
    letter_s,
    letter_s_stroke,
    liang_t_stroke,
    liang_u_stroke,
    u_curve,
)

ELEMENT = 0.02  # element size in metres, as in the paper's 100 x 120 mesh

#: Letter -> (plate (lx, ly), closed loops, open curves, carrier mode (1-based),
#: initial holes along x and y).  The hole grid follows the plate's orientation.
LETTERS = {
    "d": ((2.0, 2.4), letter_d(cx=1.0, cy=1.2, width=1.0, height=1.2), (), 5, (4, 5)),
    "t": ((2.4, 2.0), (), liang_t_stroke(), 9, (5, 4)),
    "u": ((2.4, 2.0), (), liang_u_stroke(), 7, (5, 4)),
    # The U as measured from Fig. 8(a) of the paper (300 dpi): centred on the
    # plate, arms 0.86 m apart, from 1.64 m down to 0.43 m.
    "u_paper": ((2.4, 2.0), (), liang_u_stroke(cx=1.21, r=0.43, bottom=0.43, top=1.64), 10, (5, 4)),
    # The U extended to the top edge: a nodal line must end on the boundary,
    # and this one does.  Drawn for whichever plate is used (see --plate).
    "u_ext": (
        (2.0, 2.4),
        (),
        lambda lx, ly: u_curve(cx=lx / 2, width=1.2, bottom=ly - 1.4, plate=(lx, ly)),
        6,
        (4, 5),
    ),
    # The S run out to the left and right edges; the density method's carrier
    # for it is mode 13.
    "s": (
        (2.0, 2.4),
        (),
        lambda lx, ly: letter_s(cx=lx / 2, cy=ly / 2, radius=0.4, plate=(lx, ly), hook=70.0),
        13,
        (4, 5),
    ),
    # The S as drawn, without the tails to the edges.
    "s_norm": (
        (2.0, 2.4),
        (),
        lambda lx, ly: letter_s_stroke(cx=lx / 2, cy=ly / 2, radius=0.4, hook=70.0),
        13,
        (4, 5),
    ),
    "ts": ((2.4, 2.0), (), liang_t_stroke(stem_x=1.2), 7, (5, 4)),
    "hib": ((2.4, 2.0), hi_block_loops(), (), 7, (5, 4)),
    "hh": ((2.4, 2.0), hi_block_loops(cx=1.2)[:1], (), 7, (5, 4)),
    "hi_only": ((2.4, 2.0), hi_block_loops()[1:], (), 7, (5, 4)),
    "hh2": ((2.4, 2.0), hi_block_loops(leg=0.5, h_width=1.4, bar=0.45, h_height=1.4)[:1], (), 7, (5, 4)),
    "hil": ((2.4, 2.0), hi_loops(), (), 7, (5, 4)),
    "hi": ((2.4, 2.0), (), hi_curves(), 7, (5, 4)),
}


TUNED = {
    "d": {"set": []},
    "u": {"set": ["ls.perimeter_weight=0.0", "ls.step=0.016", "ls.width=0.04"]},
    "ts": {
        "mode": 7,
        "side_mode": "parity",
        "set": [
            "ls.perimeter_weight=0.0", "ls.hole_radius=0.45", "ls.smooth_length=0.04",
            "ls.step_min=0.001", "ls.symmetric=true", "ls.slot_extensions=true", "ls.slot_start=0.24",
        ],
    },
}


def build_config(args: argparse.Namespace) -> tuple[ProblemConfig, LevelSetConfig]:
    (lx, ly), loops, curves, mode, holes = LETTERS[args.shape]
    # Options added later are read with their defaults, so settings built by
    # hand (as in the tests) without them still work.
    plate = getattr(args, "plate", None)
    if plate is not None and (plate == "sideways") != (lx > ly):
        # Turn the plate (and its hole grid) the other way round.
        lx, ly, holes = ly, lx, holes[::-1]
    if callable(curves):
        curves = curves(lx, ly)
    domain = None
    mesh = MeshConfig(
        lx=lx, ly=ly, nx=round(lx / ELEMENT), ny=round(ly / ELEMENT), thickness=0.2
    )
    extra = {}
    if args.domain_margin > 0.0:
        # The plate sits inside a larger, void-filled domain so its outline
        # can grow as well as shrink; targets and clamps move with it.
        domain = PlateInDomain(plate=(lx, ly), margin=args.domain_margin, element=ELEMENT)
        mesh = domain.mesh()
        loops, curves = domain.shift(loops), domain.shift(curves)
        extra["boundary"] = domain.clamps()
    config = ProblemConfig(
        targets=[
            TargetConfig(
                loops=tuple(loops),
                open_curves=tuple(curves),
                mode_index=(args.mode or mode) - 1,
                side_reach_elements=args.side_reach,
                side_mode=args.side_mode,
                complete_surround=args.complete_surround,
                **({"band_elements": args.band_elements} if args.band_elements else {}),
            )
        ],
        mesh=mesh,
        formulation=(
            SignedPatternFormulation(vstar=args.vstar)
            if args.loss == "signed"
            else ConstraintFormulation(
                eps=getattr(args, "eps", ConstraintFormulation.eps),
                tau=ConstraintFormulation.tau if getattr(args, "tau", None) is None else args.tau,
                vstar=args.vstar,
            )
        ),
        optimizer=OptimizerConfig(
            max_iterations=args.iterations, tol=getattr(args, "tol", OptimizerConfig.tol)
        ),
        solver=args.solver,
        gpu_products=getattr(args, "gpu", False),
        **extra,
    )
    levelset = LevelSetConfig(
        domain=domain,
        update=args.update,
        holes=tuple(args.holes or holes),
        protect_target=not args.no_protect,
        perimeter_weight=args.perimeter_weight,
        live_edge=args.live_edge,
    )
    config = config.coarsen(2) if args.quick else config
    return config, apply_overrides(config, levelset, args.set)


def _coerce(current, text: str):
    if isinstance(current, bool):
        return text.lower() in ("1", "true", "yes")
    if isinstance(current, tuple):
        return tuple(type(c)(t) for c, t in zip(current, text.lower().split("x")))
    return type(current)(text)


def apply_overrides(config, levelset, overrides):
    changes = {}
    for item in overrides or []:
        key, _, text = item.partition("=")
        scope, _, name = key.partition(".")
        if scope == "ls":
            if not hasattr(levelset, name):
                raise SystemExit(f"unknown level-set parameter {name!r}")
            changes[name] = _coerce(getattr(levelset, name), text)
        elif scope == "loss":
            if not hasattr(config.formulation, name):
                raise SystemExit(f"unknown loss parameter {name!r}")
            setattr(config.formulation, name, _coerce(getattr(config.formulation, name), text))
        else:
            raise SystemExit(f"--set expects ls.<name>=<value> or loss.<name>=<value>, got {item!r}")
    return replace(levelset, **changes) if changes else levelset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=sorted(LETTERS), default="d")
    parser.add_argument(
        "--plate", choices=["upright", "sideways"], default=None,
        help="plate orientation (default per letter); only shapes drawn for "
        "either plate (u_ext, s, s_norm) should be turned",
    )
    parser.add_argument(
        "--tol", type=float, default=OptimizerConfig.tol,
        help="convergence: relative objective change over the window, once feasible "
        "(the paper's runs use 1e-4)",
    )
    parser.add_argument(
        "--eps", type=float, default=ConstraintFormulation.eps,
        help="paper loss: cap on the band amplitude relative to the initial design",
    )
    parser.add_argument(
        "--tau", type=float, default=None,
        help="paper loss: cap on the surround variance relative to the initial design "
        f"(default {ConstraintFormulation.tau})",
    )
    parser.add_argument("--update", choices=["hj", "adamw"], default="hj")
    parser.add_argument("--quick", action="store_true", help="half-resolution preview run")
    parser.add_argument("--mode", type=int, default=None, help="carrier mode, 1-based (default per letter)")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument(
        "--holes", type=int, nargs=2, default=None, metavar=("NX", "NY"),
        help="initial perforation, holes along x and y (default per letter)",
    )
    parser.add_argument(
        "--perimeter-weight", type=float, default=LevelSetConfig.perimeter_weight,
        help="weight of the hole-perimeter penalty P/P0 on the objective (0 to disable)",
    )
    parser.add_argument(
        "--live-edge", action="store_true",
        help="let the plate outline move too, not only the holes (experimental)",
    )
    parser.add_argument(
        "--no-protect", action="store_true",
        help="let holes cross the target (by default its band and gap stay solid)",
    )
    parser.add_argument(
        "--domain-margin", type=float, default=0.3,
        help="void margin round the plate, in metres, so the outline can grow (0: mesh = plate)",
    )
    parser.add_argument(
        "--loss", choices=["signed", "paper"], default="signed",
        help="signed: scale-free band ratio + sign agreement + zone-energy guard; "
        "paper: Eq. (15) of Xue et al.",
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="ls.NAME=VALUE",
        help="override a LevelSetConfig field (ls.NAME) or a loss field (loss.NAME); repeatable",
    )
    parser.add_argument(
        "--tuned", action="store_true",
        help="apply the best settings found for this letter (see TUNED in this file); explicit flags win",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="keep the run state in OUTDIR/state.pkl every 10 iterations and continue from it if present",
    )
    parser.add_argument(
        "--band-elements", type=float, default=None,
        help="band half-width in full-mesh elements (default 1 = 0.02 m); --quick halves it "
        "but not below one element, so the quick mesh's band is 0.04 m",
    )
    parser.add_argument(
        "--side-mode", choices=["nearest", "parity"], default="nearest",
        help="signed loss: side of the target from the nearest part, or a two-colouring "
        "of the plate with open curves continued to the boundary",
    )
    parser.add_argument(
        "--complete-surround", action="store_true",
        help="build the surround zone around the open curves' continuations to the plate boundary too",
    )
    parser.add_argument(
        "--side-reach", type=float, default=0.0,
        help="signed loss: drop nodes where two parts of the target within this many "
        "elements disagree on the side (0: keep all)",
    )
    parser.add_argument(
        "--vstar", type=float, default=None,
        help="cap on the solid fraction of the mesh (default: no cap)",
    )
    parser.add_argument("--solver", choices=["auto", "superlu", "pardiso"], default="auto")
    parser.add_argument(
        "--gpu", action="store_true",
        help="do the eigensolver's products with M on a CUDA GPU (PyTorch); solves stay on the CPU",
    )
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=25,
        metavar="N",
        help="refresh the figures every N iterations while running (0 to disable)",
    )
    args = parser.parse_args()
    if args.tuned:
        preset = TUNED.get(args.shape)
        if preset is None:
            raise SystemExit(f"no tuned preset for --shape {args.shape}; tuned letters: {', '.join(sorted(TUNED))}")
        if args.mode is None:
            args.mode = preset.get("mode")
        if args.side_mode == "nearest":
            args.side_mode = preset.get("side_mode", args.side_mode)
        args.set = preset["set"] + list(args.set)
    if args.outdir is None:
        args.outdir = Path("results") / f"levelset_{args.shape}_{args.update}"

    config, levelset = build_config(args)
    problem = build_levelset_problem(config, levelset)
    target = config.targets[0]
    loops, curves = list(target.loops), list(target.open_curves)
    print(
        f"mesh {config.mesh.nx} x {config.mesh.ny} "
        f"({problem.mesh.n_elem} elements, {problem.dofs.n_free} free DOFs)\n"
        f"target: {args.shape.upper()} on mode {target.mode_index + 1}, "
        f"{args.loss} loss, level-set update {args.update}, {levelset.holes[0]} x {levelset.holes[1]} "
        f"initial holes\n"
        f"target corridor {'solid' if levelset.protect_target else 'unprotected'}, "
        f"perimeter weight {levelset.perimeter_weight}, "
        + (
            f"outline moving in a {levelset.domain.margin:g} m void margin\n"
            if levelset.domain is not None
            else f"outline {'moving inward' if levelset.live_edge else 'fixed'}\n"
        )
    )

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        problem.driver.state_path = outdir / "state.pkl"
    if args.checkpoint:
        problem.driver.callbacks = [
            FigureCheckpoint(
                outdir=outdir,
                mesh=problem.mesh,
                target_loops=loops,
                target_curves=curves,
                every=args.checkpoint,
                method="levelset",
            )
        ]

    result = problem.run()
    save_design(outdir / "design.npz", result, problem.mesh, method="levelset")
    save_history(outdir / "history.json", result.history)

    mode = result.state.modes[0]
    xbar = result.state.design.xbar
    save = dict(dpi=160, bbox_inches="tight")
    fig = figure_design(
        problem.mesh,
        xbar,
        mode.phi_full,
        loops,
        mode.frequency,
        target_curves=curves,
        selection=mode.selection,
        **DESIGN_STYLES["levelset"],
    )
    fig.savefig(outdir / "design.png", facecolor=fig.get_facecolor(), **save)
    plt.close(fig)

    fig = figure_history(result.history)
    fig.savefig(outdir / "history.png", facecolor=fig.get_facecolor(), **save)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.8))
    plot_selection(problem.mesh, problem.analysis.selections[0], ax=ax)
    fig.tight_layout()
    fig.savefig(outdir / "selection.png", facecolor=fig.get_facecolor(), **save)
    plt.close(fig)

    final = result.history.records[-1]
    formulation = config.formulation
    fit = nodal_line_fit(
        problem.mesh, mode.phi_full, loops=loops, open_curves=curves,
        dofs=problem.dofs, solid=xbar,
    )
    print(
        f"\nconverged={result.converged} after {result.iterations} iterations\n"
        f"objective          {final.objective:.4f}\n"
        + "".join(
            f"{name:18s} {value:+.4f}  (<= 0 is met)\n"
            for name, value in zip(formulation.constraint_names, final.constraints)
        )
        + f"Avg(L, phi) ratio  {final.diagnostics['avg_shape_ratio']:.4f}  (the paper's indicator)\n"
        + (
            f"sign agreement     {final.diagnostics['sign_agreement']:.4f}\n"
            f"zone energy        {final.diagnostics['zone_energy_ratio']:.4f} of the initial\n"
            if "sign_agreement" in final.diagnostics else ""
        )
        + f"solid fraction     {final.diagnostics['volume_fraction']:.4f}  "
        f"({'no cap' if formulation.vstar is None else f'limit {formulation.vstar}'})\n"
        f"target frequency   {final.target_frequencies[0]:.2f} Hz  "
        f"(spectrum position {final.target_indices[0] + 1})\n"
        f"nodal line fit     {fit.summary()}  (holes masked)\n"
        f"holes              {count_holes(problem.mesh, xbar, exclude_border=levelset.domain is not None)}"
        + (
            f"  (perimeter {final.diagnostics['perimeter_ratio']:.3f} of the initial)\n"
            if "perimeter_ratio" in final.diagnostics
            else "\n"
        )
        + f"written to {outdir}/  (replot any time: python examples/plot_result.py {outdir})"
    )


if __name__ == "__main__":
    main()
