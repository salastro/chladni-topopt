"""Paper figure: best hand-tuned notch stator against the optimised one, both as cut.

Row 1: the best of the notch baseline (results/usm_slot_baseline/perf.json).
Row 2: the performance-optimised stator, cut at xbar = 0.5 and trimmed with
the best notch pair of results/usm_perf2_full/trim.json.
Columns: the plate (black) and holes (white); the push mode A; the drag mode
B, each with its nodal lines, the tip and the free support points.

    python tools/field6/usm_paper_figure.py out.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chladni_topopt.metrics import nodal_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def rows():
    b._init()
    plain = b.perf_eval(b.design("plain", 0, 0))
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]
    hand = b.design_params(perf["params"])
    trim = json.loads((ROOT / "results/usm_perf2_full/trim.json").read_text())["best"]["params"]
    d = np.load(ROOT / "results/usm_perf2_full/design.npz")
    ours = (d["xbar"] >= 0.5).astype(float) * b.design_params(trim)
    simp = (np.load(ROOT / "results/usm_simp_full/design.npz")["xbar"] >= 0.5).astype(float)
    slits = (np.load(ROOT / "results/usm_param_baseline/best.npz")["xbar"] >= 0.5).astype(float)
    return plain, [("hand notches", hand), ("parametric slits", slits),
                   ("density-based", simp), ("level set (ours)", ours)]


def main(out):
    plain, designs = rows()
    mesh, geom = b._ctx["mesh"], b._ctx["geom"]
    xs = np.linspace(0, b.LX, b.NX + 1)
    ys = np.linspace(0, b.LY, b.NY + 1)
    plt.rcParams.update({"font.size": 6.2, "font.family": "serif"})
    # two designs per row, each as design | push | drag
    fig, axes = plt.subplots(2, 6, figsize=(7.3, 2.75), constrained_layout=True)
    groups = [axes[0, :3], axes[0, 3:], axes[1, :3], axes[1, 3:]]
    for row, (name, x) in zip(groups, designs):
        r, modes = b.evaluate(x, return_modes=True)
        sup, sxy = b._support_from(x, modes)
        score = r["A"]["P"] * r["B"]["P"] / (plain["A"]["P"] * plain["B"]["P"])
        img = x.reshape(b.NX, b.NY).T
        row[0].imshow(img, origin="lower", extent=(0, b.LX, 0, b.LY), cmap="Greys", vmin=0, vmax=1)
        row[0].set_title(f"{name}\nsplit {r['split_percent']:+.2f}%, area x{score:.1f}")
        sx, sy = sxy
        pts = np.array([[sx, sy], [b.LX - sx, sy], [sx, b.LY - sy], [b.LX - sx, b.LY - sy]])
        for ax, phi, tag, label in zip(row[1:], modes, "AB", ("push A", "drag B")):
            w = phi[0::3].reshape(b.NX + 1, b.NY + 1).T
            lim = np.abs(w).max()
            ax.imshow(img, origin="lower", extent=(0, b.LX, 0, b.LY), cmap="Greys", vmin=-1, vmax=1.4)
            ax.contourf(xs, ys, np.ma.masked_where(False, w), 21, cmap="RdBu_r",
                        vmin=-lim, vmax=lim, alpha=0.7)
            for line in nodal_lines(mesh, phi, b._ctx["dofs"], solid=x):
                ax.plot(line[:, 0], line[:, 1], "k-", lw=0.9)
            rel = r[tag]["P"] / plain[tag]["P"]
            ax.set_title(f"{label}\n{r[tag]['freq_hz']:.1f} Hz")
        for ax in row:
            ax.plot(*pts.T, "s", color="tab:green", ms=3.5, mec="k", mew=0.4)
            ax.plot(*geom.tip, "*", color="red", ms=6, mec="k", mew=0.4)
            ax.set_aspect("equal")
            ax.set_xlim(0, b.LX)
            ax.set_ylim(0, b.LY)
            ax.set_xticks([0, 2.4])
            ax.set_yticks([0, 2])
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "usm_compare.pdf")
