"""Paper Fig. 1: the motor and its two modes.

The layout follows Figs. 17 and 18 of T. Mori, "Vibration-type actuator",
U.S. Patent 7,952,258 (Canon): the motor in perspective, then one column per
mode with the deformed plate in perspective and in section.  Everything is
redrawn for this stator (one tip, three patches), and the deformed shapes are
the computed modes of the plain plate, not sketches.

    python tools/field6/usm_motor_figure.py out.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chladni_topopt.metrics import nodal_lines  # noqa: E402

MM = 5.0
LX, LY, H = 12.0, 10.0, 1.0
TIP, TIPW = 2.4, 0.9                        # drawn tip height and width, mm
EX, EY = np.array([0.74, -0.33]), np.array([0.74, 0.33])   # screen directions of x and y
CA, CB, SUP, SL = "#e07b00", "#7b3fa0", "#2e8b3a", "#cfd8f5"
BLUE, RED = "#1f4e9c", "#b3202a"
ARROW = dict(arrowstyle="<->", lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7)


def P(x, y, z):
    x, y, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, z)))
    return x * EX[0] + y * EY[0], x * EX[1] + y * EY[1] + z


def poly(ax, pts, **kw):
    X, Y = P(*np.array(pts, float).T)
    ax.fill(X, Y, **{"ec": "k", "lw": 0.6, "joinstyle": "round", **kw})


def box(ax, x0, x1, y0, y1, z0, z1, fc, shift=(0.0, 0.0), **kw):
    """Visible faces of a box: top, the x = x1 side and the y = y0 side; the top moves by ``shift``."""
    dx, dy = shift
    top = [(x0 + dx, y0 + dy, z1), (x1 + dx, y0 + dy, z1), (x1 + dx, y1 + dy, z1), (x0 + dx, y1 + dy, z1)]
    dark = tuple(0.8 * c for c in matplotlib.colors.to_rgb(fc))
    mid = tuple(0.9 * c for c in matplotlib.colors.to_rgb(fc))
    poly(ax, [(x1, y0, z0), (x1, y1, z0), top[2], top[1]], fc=dark, **kw)
    poly(ax, [(x0, y0, z0), (x1, y0, z0), top[1], top[0]], fc=mid, **kw)
    poly(ax, top, fc=fc, **kw)


def arrow(ax, p, q, color, style="<->"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(ARROW, arrowstyle=style, color=color), zorder=9)


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "usm_motor.pdf"
    b._init()
    x = b.design("plain", 0, 0)
    _, modes = b.evaluate(x, return_modes=True)
    mesh, geom = b._ctx["mesh"], b._ctx["geom"]
    nx, ny = b.NX, b.NY
    xs, ys = np.linspace(0, LX, nx + 1), np.linspace(0, LY, ny + 1)
    W, lines = [], []
    for k, phi in enumerate(modes):
        w = phi[0::3].reshape(nx + 1, ny + 1)
        s = np.sign(w[nx // 2, ny // 2] if k == 0 else w[nx // 2, ny // 4])  # A: tip up; B: tip's top toward +y
        W.append(s * w / np.abs(w).max())
        lines.append([MM * ln for ln in nodal_lines(mesh, phi, b._ctx["dofs"], solid=x)])
    rect = lambda r: tuple(MM * v for v in r)  # noqa: E731
    pa, pbs = rect(geom.patch_a), sorted((rect(r) for r in geom.patch_b), key=lambda r: r[1])
    sup = [(sx, sy) for sx in (2.9, 9.1) for sy in (2.35, 7.65)]
    cx, cy, t = LX / 2, LY / 2, TIPW / 2

    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.45, 5.15))
    axm = fig.add_axes([0.0, 0.655, 1.0, 0.345])
    pw, x0s = 0.46, (0.06, 0.54)
    rows = {"view": (0.445, 0.175), "sec": (0.30, 0.13), "top": (0.005, 0.27)}

    # -- (a) the motor ---------------------------------------------------------------
    ax = axm
    for sx, sy in sup:  # supports, under the plate
        X, Y = P(sx, sy, 0)
        ax.fill([X - 0.28, X + 0.28, X], [Y - 3.1, Y - 3.1, Y], fc=SUP, ec="k", lw=0.5, zorder=0)
        ax.plot([X - 0.55, X + 0.55], [Y - 3.1] * 2, "k-", lw=0.8, zorder=0)
    box(ax, 0, LX, 0, LY, 0, H, "#e4e4e4")
    for r, c in ((pa, CA), *((q, CB) for q in pbs)):
        poly(ax, [(r[0], r[1], H), (r[2], r[1], H), (r[2], r[3], H), (r[0], r[3], H)], fc=c, alpha=0.35, lw=0)
        poly(ax, [(r[0], r[1], H), (r[2], r[1], H), (r[2], r[3], H), (r[0], r[3], H)], fc="none", ec=c, ls="--", lw=0.8)
    box(ax, cx - t, cx + t, cy - t, cy + t, H, H + TIP, "#9a9a9a")
    zs = H + TIP
    box(ax, cx - 0.9, cx + 0.9, -3.2, LY + 3.2, zs, zs + 1.0, SL)
    top = P(cx, cy, zs + 1.0)
    arrow(ax, (top[0], top[1] + 2.3), (top[0], top[1] + 0.05), "k", "->")
    ax.text(top[0] - 0.4, top[1] + 1.9, "preload", ha="right", va="center")
    p, q = P(cx, cy + 3.0, zs + 2.0), P(cx, cy + 8.0, zs + 2.0)
    arrow(ax, p, q, BLUE)
    ax.text(0.5 * (p[0] + q[0]) - 0.3, 0.5 * (p[1] + q[1]) + 0.35, "slider motion", ha="right", va="bottom", color=BLUE)
    def label(txt, at, xy, ha="left"):  # noqa: E306
        ax.annotate(txt, xy=P(*at), xytext=xy, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1, shrinkB=0))
    label("slider", (cx - 0.9, -1.6, zs + 0.9), (0.6, 4.1), "right")
    label("tip", (cx + t, cy, H + 1.3), (12.5, 3.1))
    label("plate (stator)", (11.0, 8.6, H), (17.0, 2.5))
    label("$B+$", (0.5 * (pbs[1][0] + pbs[1][2]) + 0.7, 0.5 * (pbs[1][1] + pbs[1][3]), H), (12.2, 0.9))
    label("$A$", (pa[2] - 0.2, 0.5 * (pa[1] + pa[3]), H), (14.3, -3.3), "center")
    label("$B-$", (pbs[0][2] - 0.4, 0.5 * (pbs[0][1] + pbs[0][3]), H), (11.9, -4.6), "center")
    ax.text(15.2, -3.95, "piezo patches,\nunder the plate", ha="left", va="center")
    label("support", (sup[0][0], sup[0][1], -2.5), (1.0, -4.3), "center")
    o = np.array([-1.6, 6.6])
    for d, name in ((EX, "$x$"), (EY, "$y$"), (np.array([0, 0.8]), "$z$")):
        e = o + 1.9 * d
        arrow(ax, o, e, "k", "->")
        ax.text(*(o + 2.5 * d), name, ha="center", va="center")
    ax.set_xlim(-3.4, 21.8)
    ax.set_ylim(-5.6, 10.8)
    ax.text(-3.1, 9.7, "(a)", fontweight="bold", fontsize=8.5)

    # -- (b) one column per mode --------------------------------------------------------
    for k, (w, nl, name, col) in enumerate(zip(W, lines, ("push mode $A$", "drag mode $B$"), (BLUE, RED))):
        x0 = x0s[k]
        amp = 1.5
        ax = fig.add_axes([x0, rows["view"][0], pw, rows["view"][1]])
        ax.set_title(name, fontsize=8.5, color=col, pad=1)
        poly(ax, [(0, 0, 0), (LX, 0, 0), (LX, LY, 0), (0, LY, 0)], fc="none", ec="0.55", ls=(0, (4, 2)), lw=0.5)
        st = 5
        for i in range(0, nx, st):  # x grows toward the viewer: far strips first
            for j in range(ny - st, -1, -st):
                c = [(i, j), (i + st, j), (i + st, j + st), (i, j + st)]
                val = np.mean([w[a] for a in c])
                poly(ax, [(xs[a], ys[q], amp * w[a, q]) for a, q in c], fc=plt.cm.RdBu_r(0.5 + 0.42 * val), ec="none",
                     lw=0, antialiased=False)
        for e in ([(i, 0) for i in range(nx + 1)], [(i, ny) for i in range(nx + 1)],
                  [(0, j) for j in range(ny + 1)], [(nx, j) for j in range(ny + 1)]):
            ax.plot(*P([xs[i] for i, _ in e], [ys[j] for _, j in e], [amp * w[i, j] for i, j in e]), "k-", lw=0.7)
        for ln in nl:
            ax.plot(*P(ln[:, 0], ln[:, 1], 0 * ln[:, 0]), "k-", lw=0.9)
        z0 = amp * w[nx // 2, ny // 2]
        slope = amp * (w[nx // 2, ny // 2 + 4] - w[nx // 2, ny // 2 - 4]) / (ys[ny // 2 + 4] - ys[ny // 2 - 4])
        box(ax, cx - t, cx + t, cy - t, cy + t, z0, z0 + TIP, "#9a9a9a", shift=(0, -slope * TIP))
        for sx, sy in sup:
            ax.plot(*P(sx, sy, 0), "s", color=SUP, mec="k", mew=0.4, ms=3.4, zorder=6)
        ax.set_xlim(-0.7, 17.0)
        ax.set_ylim(-5.6, 5.6)

        # section through the tip, along the slider
        ax = fig.add_axes([x0, rows["sec"][0], pw, rows["sec"][1]])
        ws = amp * w[nx // 2]
        dw = np.gradient(ws, ys)
        off = lambda d: (ys - dw * d, ws + d)  # noqa: E731
        ax.axhline(0, color="0.5", lw=0.6, ls=(0, (6, 2, 1, 2)))
        for (r, c) in ((pbs[0], CB), (pa, CA), (pbs[1], CB)):
            m = (ys >= r[1] - 1e-9) & (ys <= r[3] + 1e-9)
            a, bb = off(-0.4), off(-0.75)
            on = (c == CA) == (k == 0)
            ax.fill(np.r_[a[0][m], bb[0][m][::-1]], np.r_[a[1][m], bb[1][m][::-1]], fc=c if on else "0.88",
                    ec="k" if on else "0.6", lw=0.4)
        a, bb = off(0.4), off(-0.4)
        ax.fill(np.r_[a[0], bb[0][::-1]], np.r_[a[1], bb[1][::-1]], fc="#e4e4e4", ec="k", lw=0.6)
        base = np.array([cy, ws[ny // 2] + 0.4])
        u, v = np.array([1.0, slope]), np.array([-slope, 1.0])
        q = np.array([base - 0.4 * u, base + 0.4 * u, base + 0.4 * u + TIP * v, base - 0.4 * u + TIP * v])
        if k == 1:
            ax.fill([cy - 0.4, cy + 0.4, cy + 0.4, cy - 0.4], [0.4, 0.4, 0.4 + TIP, 0.4 + TIP], fc="none", ec="0.55", lw=0.5, ls="--")
        ax.fill(*q.T, fc="#9a9a9a", ec="k", lw=0.6, zorder=3)
        tp = base + TIP * v
        if k == 0:
            arrow(ax, (cy + 1.1, tp[1] - 1.7), (cy + 1.1, tp[1] + 0.1), col)
            ax.text(cy + 1.5, tp[1] - 0.7, " up and down", color=col, va="center")
        else:
            arrow(ax, (cy - 1.1, tp[1] + 0.55), (cy + 1.7, tp[1] + 0.55), col)
            ax.text(cy + 2.1, tp[1] + 0.45, "along $y$", color=col, va="center")
        if k == 0:
            for sy in (2.35, 7.65):
                ax.plot(sy, 0, "s", color=SUP, mec="k", mew=0.4, ms=3.4, zorder=6)
        ax.set_xlim(-0.6, LY + 0.6)
        ax.set_ylim(-2.4, 5.2)

        # top view: nodal lines, the mode's patches, supports
        ax = fig.add_axes([x0, rows["top"][0], pw, rows["top"][1]])
        ax.add_patch(plt.Rectangle((0, 0), LX, LY, fc="#efefef", ec="k", lw=0.7))
        for r, c, txt in ((pa, CA, "$A$"), (pbs[0], CB, "$B-$"), (pbs[1], CB, "$B+$")):
            on = (c == CA) == (k == 0)
            ax.add_patch(plt.Rectangle(r[:2], r[2] - r[0], r[3] - r[1], fc=c if on else "none", ec=c if on else "0.65",
                                       lw=0.7, alpha=0.75 if on else 1))
            if on:
                ax.text(r[0] + (0.45 if c == CA else 1.25), 0.5 * (r[1] + r[3]), txt, ha="center", va="center", fontsize=7)
        for ln in nl:
            ax.plot(ln[:, 0], ln[:, 1], "-", color=col, lw=1.0)
        for sx, sy in sup:
            ax.plot(sx, sy, "s", color=SUP, mec="k", mew=0.4, ms=4)
        ax.plot(cx, cy, "*", color="red", mec="k", mew=0.4, ms=7)
        if k == 0:
            ax.text(0.3, 7.95, "nodal line", color=col, va="bottom", fontsize=7)
            ax.annotate("support", xy=(2.9, 2.35), xytext=(3.4, 0.9), fontsize=7, va="center")
        else:
            ax.text(9.35, 5.15, "drag line", color=col, va="bottom", fontsize=6.5)
        ax.set_xlim(-0.4, LX + 0.4)
        ax.set_ylim(-0.4, LY + 0.4)
    for ax in fig.axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.013, 0.632, "(b)", fontweight="bold", fontsize=8.5, va="center")
    for key, txt in (("view", "deformed plate"), ("sec", "section along $y$"), ("top", "seen from above")):
        y0, h = rows[key]
        fig.text(0.028, y0 + h / 2, txt, rotation=90, ha="center", va="center", fontsize=7, color="0.25")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
