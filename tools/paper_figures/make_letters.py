"""The paper's letters figure: per letter, the target areas once, then each method's layout and mode.

Drawn at the paper's text width (516 pt = 7.17 in) with 8 pt text, so it is
included at 100 % scale. Text is written to the SVG as text
(``svg.fonttype = none``) and set by LaTeX through the svg package, so it is
in the paper's font; ``\\$...\\$`` in a label reaches LaTeX as math.


Usage: python tools/paper_figures/make_letters.py [OUT.svg|OUT.png]  (SVG: text set by LaTeX; PNG: by matplotlib).
Reads the runs under results/; writes results/paper_figures/ by default.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path.insert(0, str(ROOT))
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["hatch.linewidth"] = 0.5
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from chladni_topopt.io import load_design
from chladni_topopt.mesh import StructuredQuadMesh
from chladni_topopt.postprocess import THEME, _default_selection, plot_material, plot_mode, plot_selection

plt.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif"],  # Times metrics, so spacing matches LaTeX
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 8,
    "axes.unicode_minus": False,  # a plain hyphen: pdflatex cannot set U+2212
})

R = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "paper_figures/letters.svg"
#: SVG: text set by LaTeX, math escaped as \$..\$.  Anything else (PNG for the
#: README): matplotlib renders the math itself.
LATEX_TEXT = OUT.suffix == ".svg"
if not LATEX_TEXT:
    plt.rcParams["mathtext.fontset"] = "stix"  # serif math, close to Times
ROWS = [("D", "paper_full/density_D", "paper_full/levelset_D"),
        ("T", "paper_full/density_T", "rahma_t_repro/t_mode7"),
        ("U", "paper_runs/u_paper_density", "paper_runs/u_paper_levelset"),
        ("S", "paper_full/density_S", "paper_full/levelset_S")]
COLUMNS = ["Target areas", "MD layout", "MD mode", "BD layout", "BD mode"]
WIDTH = 516.0 / 72.27  # IEEE two-column text width, inches


def load(run):
    d = load_design(R / run / "design.npz")
    mesh = StructuredQuadMesh(float(d["lx"]), float(d["ly"]), int(d["nx"]), int(d["ny"]))
    f = float(d["frequencies"][int(d["target_indices"][0])])
    return d, mesh, f


# Fixed grid: every column the same width; each row as tall as its plate's
# aspect ratio needs, so all panels line up and fill their cells exactly.
LEFT, RIGHT, TOP, BOTTOM = 0.20, 0.72, 0.15, 0.20   # inches
HGAP, VGAP = 0.06, 0.12
w = (WIDTH - LEFT - RIGHT - 4 * HGAP) / 5
data = [(letter, load(md), load(bd)) for letter, md, bd in ROWS]
heights = [w * mm.ly / mm.lx for _, (_, mm, _), _ in data]
H = TOP + sum(heights) + VGAP * len(ROWS) + BOTTOM
fig = plt.figure(figsize=(WIDTH, H))
fig.patch.set_facecolor("white")
handles = {}
y = H - TOP
for row, (letter, (dm, mm, fm), (db, mb, fb)) in enumerate(data):
    h = heights[row]
    y -= h
    a = [fig.add_axes([(LEFT + c * (w + HGAP)) / WIDTH, y / H, w / WIDTH, h / H]) for c in range(5)]
    y -= VGAP
    plot_selection(mm, _default_selection(mm, list(dm["loops"]), list(dm["curves"])), ax=a[0])
    plot_material(mm, dm["xbar"], ax=a[1], labels=("aluminium", "epoxy"))
    plot_mode(mm, dm["modes"][:, 0], ax=a[2])
    plot_material(mb, db["xbar"], ax=a[3], labels=("aluminium", "hole"))
    mode_im = plot_mode(mb, db["modes"][:, 0], ax=a[4], solid=db["xbar"])
    # A run in a larger void-filled domain: show only the plate's footprint.
    mx, my = (mb.lx - mm.lx) / 2, (mb.ly - mm.ly) / 2
    for ax in a:
        ax.set_aspect("auto")
    for ax in (a[3], a[4]):
        ax.set_xlim(mx, mx + mm.lx)
        ax.set_ylim(my, my + mm.ly)
    # Clamped corner squares, a tenth of the short side, on every panel.
    side = 0.1 * min(mm.lx, mm.ly)
    for c, ax in enumerate(a):
        ox, oy = (mx, my) if c >= 3 else (0.0, 0.0)
        for cx in (ox, ox + mm.lx - side):
            for cy in (oy, oy + mm.ly - side):
                # Outline only, inside the clamped square and under the nodal lines.
                lw = 0.6
                inset = 0.5 * lw / 72 * mm.lx / w  # half the line width, in metres
                ax.add_patch(Rectangle((cx + inset, cy + inset), side - 2 * inset, side - 2 * inset,
                                       facecolor="none", edgecolor="#222222", linewidth=lw, zorder=1.5))
    if row == 0:
        for c in (0, 1, 3):
            leg = a[c].get_legend()
            for hd, t in zip(leg.legend_handles, leg.get_texts()):
                handles.setdefault(t.get_text(), hd)
    for c, ax in enumerate(a):
        if ax.get_legend():
            ax.get_legend().remove()
        ax.set_title(COLUMNS[c] if row == 0 else "", fontsize=8, color="black", pad=3)
    a[2].set_xlabel(f"{fm:.0f} Hz", labelpad=1, color="black")
    a[4].set_xlabel(f"{fb:.0f} Hz", labelpad=1, color="black")
    a[0].set_ylabel(letter, rotation=0, labelpad=6, va="center", color="black")

# One legend row under the figure.
# Math labels last: matplotlib measures their LaTeX source, wider than the typeset text.
names = {"aluminium": "aluminium", "epoxy": "epoxy (MD), hole (BD)",
         "shape area $L$": r"band \$L\$" if LATEX_TEXT else "band $L$",
         r"surrounding $\tilde{L}$": r"surround \$\tilde{L}\$" if LATEX_TEXT else r"surround $\tilde{L}$"}
handles["clamp"] = Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#222222", linewidth=0.6)
names = {k: names[k] for k in ("aluminium", "epoxy")} | {"clamp": "clamp"} | {
    k: v for k, v in names.items() if k not in ("aluminium", "epoxy")}
order = [k for k in names if k in handles]
# Legend centred under the panels; the shared amplitude bar to the right of the last column.
x_mid = (LEFT + (5 * w + 4 * HGAP) / 2) / WIDTH
fig.legend([handles[k] for k in order], [names[k] for k in order], loc="center",
           bbox_to_anchor=(x_mid, 0.07 / H), ncols=len(order), frameon=False,
           handletextpad=0.3, columnspacing=1.2, markerscale=0.8)
x_bar = LEFT + 5 * w + 4 * HGAP + 0.07
cax = fig.add_axes([x_bar / WIDTH, (BOTTOM + VGAP) / H, 0.07 / WIDTH, (sum(heights) + VGAP * (len(ROWS) - 1)) / H])
cbar = fig.colorbar(mode_im, cax=cax, orientation="vertical", ticks=[-1, 0, 1])
cbar.ax.tick_params(labelsize=8, length=2, pad=1, colors="black")
cbar.outline.set_linewidth(0.4)
cbar.set_label("normalised displacement", fontsize=8, labelpad=2, color="black")
out = OUT
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor="white", dpi=300)
print(out, fig.get_size_inches())
