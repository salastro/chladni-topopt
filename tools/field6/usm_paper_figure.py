"""Paper figure: the three stators as cut, in the plate model (paper Fig. 3).

Columns: the best tuned-notch design (results/usm_slot_baseline/perf.json), the
best parametric-slit design (results/usm_param_baseline/best.npz) and the
level-set design, cut at xbar >= 0.5 and trimmed with the notch pair of its
trim.json, and optionally a SIMP design.  Rows: the plate (black) and holes (white) with the patch
outlines; the push mode A; the drag mode B, each with its nodal lines, the
tip and the support points still in both modes.  Lengths and frequencies are
shown at the paper's 12 x 10 x 1 mm size (model lengths / 200, frequencies
x 200).

    python tools/field6/usm_paper_figure.py out.pdf [--ours results/usm_perf2_full]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chladni_topopt.metrics import nodal_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MM = 5.0  # mm of the 12 mm stator per metre of the 2.4 m model
KHZ = 0.2  # kHz of the 12 mm stator per Hz of the model
PATCH_A, PATCH_B = "#e07b00", "#7b3fa0"  # the patch colours of Fig. 1


SLITS = [12, 16, 10, 2, 15, 0, 1, 22]  # the slit design kept after the 3D re-tune (slits5_retuned.json, rank 2)


def rows(ours_dir: Path, simp: Path | None = None):
    b._init()
    plain = b.perf_eval(b.design("plain", 0, 0))
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]
    notch = b.design_params(perf["params"])
    trim = json.loads((ours_dir / "trim.json").read_text())["best"]["params"]
    d = np.load(ours_dir / "design.npz")
    ours = (d["xbar"] >= 0.5).astype(float) * b.design_params(trim)
    import usm_metrics as um
    slits = (np.asarray(um.slit_design(SLITS)).ravel() >= 0.5).astype(float)
    out = [("tuned notches", notch), ("parametric slits", slits),
           ("level set (ours), trimmed", ours)]
    if simp:
        out.append(("SIMP, thickened, trimmed", (np.load(simp)["xbar_final"] >= 0.5).astype(float), simp))
    return plain, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="usm_compare.pdf")
    ap.add_argument("--ours", type=Path, default=ROOT / "results/usm_perf2_full")
    ap.add_argument("--simp", type=Path, default=None, help="usm_simp_eval.py design file: adds a SIMP row")
    ap.add_argument("--simp-refs", type=Path, default=None, help="design.npz holding that design's own modes")
    a = ap.parse_args()
    plain, designs = rows(a.ours, a.simp)
    mesh, geom = b._ctx["mesh"], b._ctx["geom"]
    lx, ly = b.LX * MM, b.LY * MM
    xs = np.linspace(0, lx, b.NX + 1)
    ys = np.linspace(0, ly, b.NY + 1)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.5})
    fig, axes = plt.subplots(3, len(designs), figsize=(7.16, 15.6 / len(designs) + 0.75),
                             constrained_layout=True)
    axes = axes.T  # one stator per column: design, push mode, drag mode
    for i, (row, (name, x, *own)) in enumerate(zip(axes, designs)):
        if own and a.simp_refs:  # follow the design's own modes
            d = np.load(a.simp_refs)
            b._ctx["refs"] = (d["phi_a"], d["phi_b"])
        r, modes = b.evaluate(x, return_modes=True)
        # one sign convention: the tip moves up in A and the upper half moves up in B
        mid = b.NX // 2 * (b.NY + 1) + b.NY // 2  # nodes run along y first
        tip = (mid, mid + b.NY // 8)
        modes = [phi * (np.sign(phi[0::3][n]) or 1.0) for phi, n in zip(modes, tip)]
        sup, sxy = b._support_from(x, modes)
        score = r["A"]["P"] * r["B"]["P"] / (plain["A"]["P"] * plain["B"]["P"])
        img = x.reshape(b.NX, b.NY).T
        ext = (0, lx, 0, ly)
        row[0].imshow(img, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
        row[0].set_title(f"{name}\nsplit {r['split_percent']:+.2f}%, output {score:.2f}".replace("-", "\N{MINUS SIGN}"))
        for rect, col in ((geom.patch_a, PATCH_A), *((pb, PATCH_B) for pb in geom.patch_b)):
            x0, y0, x1, y1 = (v * MM for v in rect)
            row[0].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                                ec=col, lw=1.0))
        sx, sy = sxy
        pts = MM * np.array([[sx, sy], [b.LX - sx, sy], [sx, b.LY - sy], [b.LX - sx, b.LY - sy]])
        for ax, phi, tag, label in zip(row[1:], modes, "AB", ("push A", "drag B")):
            w = phi[0::3].reshape(b.NX + 1, b.NY + 1).T
            m = np.pad(img >= 0.5, 1)
            metal = m[1:, 1:] | m[1:, :-1] | m[:-1, 1:] | m[:-1, :-1]  # nodes touching metal
            lim = np.abs(w[metal]).max()
            ax.contourf(xs, ys, np.clip(w, -lim, lim), np.linspace(-lim, lim, 23), cmap="RdBu_r", alpha=0.8)
            # no metal, no motion: blank the cuts and draw their edges
            hole = np.zeros((*img.shape, 4))
            hole[img < 0.5] = 1.0
            ax.imshow(hole, origin="lower", extent=ext, interpolation="nearest", zorder=1.5)
            fine = np.kron(np.pad(img, 1), np.ones((8, 8)))  # the voxel outline, plate edge included
            step = MM * b.LX / b.NX / 8
            ax.contour((np.arange(fine.shape[1]) - 7.5) * step, (np.arange(fine.shape[0]) - 7.5) * step, fine,
                       [0.5], colors="0.25", linewidths=0.4, zorder=1.6)
            for line in nodal_lines(mesh, phi, b._ctx["dofs"], solid=x):
                ax.plot(MM * line[:, 0], MM * line[:, 1], "k-", lw=0.9)
            ax.spines[:].set_visible(False)  # the plate edge is drawn, open where a cut meets it
            rel = r[tag]["P"] / plain[tag]["P"]
            ax.set_title(f"{label}: {KHZ * r[tag]['freq_hz']:.2f} kHz, "
                         f"$P_{tag}$ {rel:.2f}")
        for j, ax in enumerate(row):
            ax.plot(*pts.T, "s", color="#2e8b3a", ms=5, mec="k", mew=0.5)
            ax.plot(*(MM * geom.tip), "*", color="red", ms=9, mec="k", mew=0.5)
            ax.set_aspect("equal")
            ax.set_xlim(0, lx)
            ax.set_ylim(0, ly)
            ax.set_xticks([0, 6, 12])
            ax.set_yticks([0, 5, 10])
            ax.tick_params(width=0.5, length=2)
            if j == 2:
                ax.set_xlabel("$x$ (mm)")
            if i == 0:
                ax.set_ylabel("$y$ (mm)")
    fig.savefig(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
