"""Paper figure: output per volt against output per unit stress, 3D with patches.

Every value is read from the 3D results (tools/field6/usm_3d.py), relative to
the plain plate solved the same way:

* results/usm_3d_nz2_pzt_all.json: plain plate, parametric slits, density-based;
* results/usm_3d_trim_notch_nz2_pzt.json: hand notches re-tuned in 3D (depth 0.36);
* results/usm_3d_trim_ours_nz2_pzt.json: level set re-trimmed in 3D (xc 0.3, b 0.02).

Filled markers: frequency match kept in 3D (|split| <= 0.5 %); hollow: lost.

    python tools/field6/usm_tradeoff_figure.py out.pdf
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ACCENT, OTHER = "#2a78d6", "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def rel(o, plain):
    return o["score"] / plain["score"], o["stress_score"] / plain["stress_score"], o["split_percent"]


def points():
    allr = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())
    plain = allr["plain"]
    pts = [("plain plate", *rel(plain, plain), OTHER),
           ("parametric slits", *rel(allr["usm_param_baseline"], plain), OTHER),
           ("density-based", *rel(allr["usm_simp_full"], plain), OTHER)]
    notch = json.loads((ROOT / "results/usm_3d_trim_notch_nz2_pzt.json").read_text())
    r = next(r for r in notch["rows"] if abs(r["params"]["b"] - 0.36) < 1e-9)
    pts.append(("hand notches", r["area_rel"], r["stress_rel"], r["split_percent"], OTHER))
    ours = json.loads((ROOT / "results/usm_3d_trim_ours_nz2_pzt.json").read_text())
    r = next(r for r in ours["rows"] if r["params"] == {"xc": 0.3, "hw": 0.08, "b": 0.02})
    pts.append(("level set (ours)", r["area_rel"], r["stress_rel"], r["split_percent"], ACCENT))
    return pts


def main(out):
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(3.4, 2.35), constrained_layout=True)
    offsets = {"plain plate": (6, -9), "parametric slits": (6, 12), "hand notches": (7, -7),
               "density-based": (-6, 7), "level set (ours)": (7, 2)}
    for name, volt, stress, split, color in points():
        matched = abs(split) <= 0.5
        # white ring under each marker keeps overlapping points apart
        ax.plot(volt, stress, "o", ms=9.0, mew=0, mfc="white", zorder=3)
        ax.plot(volt, stress, "o", ms=6.5, mew=1.6, mec=color,
                mfc=color if matched else "white", zorder=4 if not matched else 3.5)
        dx, dy = offsets[name]
        txt = f"{split:+.2f}" if abs(split) < 1 else f"{split:+.1f}"
        ax.annotate(f"{name}\nsplit {txt}%", (volt, stress), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.3, color=INK,
                    ha="right" if dx < 0 else "left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 40)
    ax.set_ylim(0.3, 1.12)
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("output per volt (relative to plain plate)")
    ax.set_ylabel("output per unit stress\n(relative to plain plate)")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    h1 = ax.plot([], [], "o", ms=5, mew=1.4, mec=OTHER, mfc=OTHER, label="match kept in 3D")[0]
    h2 = ax.plot([], [], "o", ms=5, mew=1.4, mec=OTHER, mfc="white", label="match lost in 3D")[0]
    ax.legend(handles=[h1, h2], loc="lower right", frameon=False, fontsize=6.3, handletextpad=0.2)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "usm_tradeoff.pdf")
