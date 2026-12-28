"""Paper figure: the stators as cut, their modes and their stress (paper Fig. 3).

Rows: the best tuned-notch design (results/usm_slot_baseline/perf.json), the
best parametric-slit design (results/usm_param_baseline/best.npz) and the
level-set design, cut at xbar >= 0.5 and trimmed with the notch pair of its
trim.json, and optionally a SIMP design.  Columns: the plate (black) and holes (white) with the patch
outlines; the push mode A; the drag mode B, each with its nodal lines, the
tip and the support points still in both modes; then, from usm_stress.py, the
peak von Mises stress through the thickness for the same tip motion.  Lengths and frequencies are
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
           ("level set (ours)", ours)]
    if simp:
        out.append(("SIMP, thickened", (np.load(simp)["xbar_final"] >= 0.5).astype(float), simp))
    return plain, out


STRESS = ["notch_round1_0.019_0.01_4", "slits_round_0.009_0.01_4", "ls_0.019_0.01_4", "simp_thick_0.019_0.01_4"]
SMAX = (50.0, 100.0)     # colour range: MPa per um, MPa per mrad
BLUES = ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0b2f63"]


def stress_maps(axs, run, ims):
    """Peak stress through the thickness on the smooth quarter mesh, mirrored to the full plate."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation
    d = np.load(ROOT / "results/stress/mesh" / run / "last.npz")
    p, T = d["p"] * MM, d["T"]
    tri = np.vstack([T[:, [0, 3, 5]], T[:, [3, 1, 4]], T[:, [5, 4, 2]], T[:, [3, 4, 5]]])
    cmap = LinearSegmentedColormap.from_list("stress", BLUES)
    lx, ly = b.LX * MM, b.LY * MM
    for k, (ax, key, scale) in enumerate(zip(axs, ("SA", "SB"), (200 * 1e-12, 1e-9))):
        v = d[key] * scale
        for fx in (0, 1):
            for fy in (0, 1):
                q = np.c_[lx - p[:, 0] if fx else p[:, 0], ly - p[:, 1] if fy else p[:, 1]]
                ims[k] = ax.tripcolor(Triangulation(q[:, 0], q[:, 1], tri), v, shading="gouraud", cmap=cmap,
                                      vmin=0, vmax=SMAX[k], rasterized=True)
        e = np.sort(np.vstack([T[:, [0, 3]], T[:, [3, 1]], T[:, [1, 4]], T[:, [4, 2]], T[:, [2, 5]], T[:, [5, 0]]]), 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        u = u[c == 1]
        m = p[u].mean(1)
        u = u[(m[:, 0] < lx / 2 - 1e-6) & (m[:, 1] < ly / 2 - 1e-6)]
        from matplotlib.collections import LineCollection
        for fx in (0, 1):
            for fy in (0, 1):
                q = np.c_[lx - p[:, 0] if fx else p[:, 0], ly - p[:, 1] if fy else p[:, 1]]
                ax.add_collection(LineCollection(q[u], colors="0.25", linewidths=0.4))
        i = int(np.argmax(v))
        for x in (p[i, 0], lx - p[i, 0]):
            for y in (p[i, 1], ly - p[i, 1]):
                ax.plot(x, y, "o", mfc="none", mec="#c62828", ms=4.5, mew=0.7)
        ax.spines[:].set_visible(False)
        ax.set_title(f"peak {v[i]:.0f} MPa/" + ("\N{MICRO SIGN}m", "mrad")[k], pad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="usm_compare.pdf")
    ap.add_argument("--ours", type=Path, default=ROOT / "results/usm_perf2_full")
    ap.add_argument("--simp", type=Path, default=None, help="usm_simp_eval.py design file: adds a SIMP row")
    ap.add_argument("--stress", action="store_true", help="add the two stress columns")
    ap.add_argument("--simp-refs", type=Path, default=None, help="design.npz holding that design's own modes")
    a = ap.parse_args()
    plain, designs = rows(a.ours, a.simp)
    mesh, geom = b._ctx["mesh"], b._ctx["geom"]
    lx, ly = b.LX * MM, b.LY * MM
    xs = np.linspace(0, lx, b.NX + 1)
    ys = np.linspace(0, ly, b.NY + 1)
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.5})
    nc = 5 if a.stress else 3
    w, h0 = 7.16, (7.16 - 0.3) / nc * ly / lx
    fig, axes = plt.subplots(len(designs), nc, figsize=(w, len(designs) * (h0 + 0.085) + 0.62),
                             constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(w_pad=0.015, h_pad=0.01, wspace=0.01, hspace=0.0)
    ims = {}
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
        row[0].set_title(f"split {r['split_percent']:+.2f}%, output {score:.2f}".replace("-", "\N{MINUS SIGN}"), pad=2)
        row[0].set_ylabel(f"{name}\n$y$ (mm)", labelpad=1)
        for rect, col in ((geom.patch_a, PATCH_A), *((pb, PATCH_B) for pb in geom.patch_b)):
            x0, y0, x1, y1 = (v * MM for v in rect)
            row[0].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                                ec=col, lw=1.0))
        sx, sy = sxy
        pts = MM * np.array([[sx, sy], [b.LX - sx, sy], [sx, b.LY - sy], [b.LX - sx, b.LY - sy]])
        for ax, phi, tag in zip(row[1:], modes, "AB"):
            w = phi[0::3].reshape(b.NX + 1, b.NY + 1).T
            m = np.pad(img >= 0.5, 1)
            metal = m[1:, 1:] | m[1:, :-1] | m[:-1, 1:] | m[:-1, :-1]  # nodes touching metal
            lim = np.abs(w[metal]).max()
            motion = ax.contourf(xs, ys, np.clip(w / lim, -1, 1), np.linspace(-1, 1, 23), cmap="RdBu_r", alpha=0.8)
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
            ax.set_title(f"{KHZ * r[tag]['freq_hz']:.2f} kHz, "
                         f"$P_{tag}$ {rel:.2f}", pad=2)
        if a.stress:
            stress_maps(row[3:], STRESS[i], ims)
        for j, ax in enumerate(row):
            if j < 3:
                ax.plot(*pts.T, "s", color="#2e8b3a", ms=4, mec="k", mew=0.4)
                ax.plot(*(MM * geom.tip), "*", color="red", ms=7, mec="k", mew=0.4)
            ax.set_aspect("equal")
            ax.set_xlim(0, lx)
            ax.set_ylim(0, ly)
            ax.set_xticks([0, 6, 12])
            ax.set_yticks([0, 5, 10])
            ax.tick_params(width=0.5, length=2, labelbottom=i == len(designs) - 1, labelleft=j == 0, pad=1.5)
            if i == len(designs) - 1:
                ax.set_xlabel("$x$ (mm)", labelpad=1)
    for ax, head in zip(axes[0], ("as cut", "push mode A", "drag mode B", "stress, push", "stress, drag")):
        ax.set_title(head + "\n" + ax.get_title(), pad=2, linespacing=1.15)
    # both bars at one height, each exactly as wide as the two panels above it
    inch = 1 / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0.6 * inch, 1, 1 - 0.6 * inch))
    fig.canvas.draw()
    fig.set_layout_engine("none")

    def bar(mappable, first, **kw):
        x0, x1 = axes[-1, first].get_position().x0, axes[-1, first + 1].get_position().x1
        cb = fig.colorbar(mappable, cax=fig.add_axes((x0, 0.31 * inch, x1 - x0, 0.075 * inch)),
                          orientation="horizontal", **kw)
        cb.ax.tick_params(width=0.5, length=2, pad=1.5)
        cb.outline.set_linewidth(0.4)
        return cb

    def inward(labels):  # end labels stay within the bar
        labels[0].set_ha("left")
        labels[-1].set_ha("right")

    cb = bar(motion, 1, ticks=[-1, -0.5, 0, 0.5, 1])
    inward(cb.ax.get_xticklabels())
    cb.set_label("normal motion / its largest value", labelpad=1)
    if a.stress:  # one bar, two scales: push above, drag below
        ratio = SMAX[1] / SMAX[0]
        cb = bar(ims[1], 3, ticks=[0, 20, 40, 60, 80, 100])
        cb.ax.set_xticklabels(["0", "20", "40", "60", "80", "100+"])
        inward(cb.ax.get_xticklabels())
        cb.set_label("push (above): MPa/\N{MICRO SIGN}m;  drag (below): MPa/mrad", labelpad=1)
        top = cb.ax.secondary_xaxis("top", functions=(lambda v: v / ratio, lambda v: v * ratio))
        top.set_xticks([0, 10, 20, 30, 40, 50], ["0", "10", "20", "30", "40", "50+"])
        top.tick_params(width=0.5, length=2, pad=1)
        inward(top.get_xticklabels())
    fig.savefig(a.out, dpi=300)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
