"""Convergence of the paper's four boundary designs (full width, LaTeX text).

Usage: python tools/paper_figures/make_convergence.py [OUT.svg|OUT.png]  (SVG: text set by LaTeX; PNG: by matplotlib).
Reads the runs under results/; writes results/paper_figures/ by default.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[2]   # the repository
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/paper_figures/convergence.svg"
LATEX = OUT.suffix == ".svg"
plt.rcParams.update({"svg.fonttype": "none", "font.family": "serif",
                     "font.serif": ["Nimbus Roman", "Liberation Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.unicode_minus": False,
                     "axes.linewidth": 0.5, "lines.linewidth": 1.0})
if not LATEX:
    plt.rcParams["mathtext.fontset"] = "stix"
m = (lambda t: "\\$" + t + "\\$") if LATEX else (lambda t: "$" + t + "$")

R = ROOT / "results"
RUNS = [("D", R / "paper_full/levelset_D"), ("T", R / "rahma_t_repro/t_mode7"),
        ("U", R / "paper_runs/u_paper_levelset"), ("S", R / "paper_full/levelset_S")]
C = {"obj": "#222222", "r": "#7b2cbf", "p": "#e6a100", "c": "#1f77b4", "eta": "#1b9e77"}

fig, axes = plt.subplots(3, 4, figsize=(516 / 72.27, 3.6), sharex="col", layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.04)
for col, (letter, run) in enumerate(RUNS):
    rec = json.load(open(run / "history.json"))["records"]
    it = np.arange(1, len(rec) + 1)
    d = lambda k: np.array([x["diagnostics"][k] for x in rec])
    top, bot, frq = axes[0, col], axes[1, col], axes[2, col]
    top.semilogy(it, [x["objective"] for x in rec], color=C["obj"], label=m(r"\mathcal{L}"))
    top.semilogy(it, d("band_ratio"), color=C["r"], label=m("r/r_0"))
    if "perimeter_ratio" in rec[0]["diagnostics"]:   # the T ran without the penalty
        top.semilogy(it, d("perimeter_ratio"), color=C["p"], label=m("p/p_0"))
    bot.plot(it, d("sign_agreement"), color=C["c"], label=m("c"))
    bot.plot(it, d("zone_energy_ratio"), color=C["eta"], label=m(r"\eta/\eta_0"))
    bot.axhline(0.95, color=C["c"], lw=0.6, ls="--")
    bot.axhline(0.5, color=C["eta"], lw=0.6, ls="--")
    # Decade labels written out, so LaTeX gets a plain hyphen in the exponent.
    top.yaxis.set_major_locator(LogLocator(base=10))
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f"10^{{{int(round(np.log10(v)))}}}")))
    top.set_title(letter)
    # Mode tracking: every computed mode's frequency, the tracked target highlighted.
    freqs = np.array([x["frequencies"] for x in rec])
    frq.plot(it, freqs, color="#bbbbbb", lw=0.5)
    frq.plot(it, [x["target_frequencies"][0] for x in rec], color="#d62728", lw=1.2,
             label="tracked mode" if col == 0 else None)
    target = np.array([x["target_frequencies"][0] for x in rec])
    lo, hi = target.min(), target.max()
    frq.set_ylim(max(0, lo - 0.35 * (hi - lo) - 60), hi + 0.35 * (hi - lo) + 60)
    frq.set_xlabel("iteration")
    bot.set_ylim(0, max(1.15, 1.08 * max(d("zone_energy_ratio"))))
    for ax in (top, bot, frq):
        ax.grid(True, lw=0.3, color="#dddddd")
        ax.set_xlim(1, len(rec))
axes[2, 0].set_ylabel("frequency (Hz)")
# One legend row below the panels.
h0, l0 = axes[0, 0].get_legend_handles_labels()
h1, l1 = axes[1, 0].get_legend_handles_labels()
h2, l2 = axes[2, 0].get_legend_handles_labels()
h1, l1 = h1 + h2, l1 + l2
order = [1, 2, 3, 4, 5, 0]   # the calligraphic L last: its LaTeX source is measured wide
H, Lb = h0 + h1, l0 + l1
fig.legend([H[i] for i in order], [Lb[i] for i in order], loc="outside lower center", ncols=6, frameon=False,
           handlelength=1.6, columnspacing=1.0, handletextpad=0.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white", dpi=300)
print(OUT)
