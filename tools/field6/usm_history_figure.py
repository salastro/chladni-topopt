"""Column-width convergence figure of a stator run (paper Fig. 6).

    python tools/field6/usm_history_figure.py RUN_DIR out.pdf [--target-hz F] [--scale 200]

Three panels share the iteration axis: the mean frequency with the band of
the frequency constraint, the signed split with its 0.5 % tolerance shaded, and the tip
motion per volt of each mode with the ellipse area.  Frequencies are shown
at the paper's 12 x 10 x 1 mm size, the 2.4 m model's frequencies times
``--scale``.  Outputs are relative to the plain plate when the run's
summary.json holds ``P_plain`` and ``P_start`` (absolute P_A, P_B in the
run's own model), and to the starting design otherwise.  Each mode keeps the
colour it has in Fig. 1: push A blue, drag B red.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, RED = "#1f4e9c", "#b3202a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("out")
    ap.add_argument("--target-hz", type=float, default=None, help="frequency target f* of the run, model Hz")
    ap.add_argument("--tol", type=float, default=0.02, help="relative band of the frequency constraint")
    ap.add_argument("--scale", type=float, default=200.0, help="model-to-paper frequency factor")
    a = ap.parse_args()

    rec = json.loads((a.run / "history.json").read_text())["records"]
    summ = json.loads((a.run / "summary.json").read_text())
    it = np.arange(len(rec))
    keys = ("perf", "perf_A", "perf_B", "mean_freq_hz", "freq_split")
    d = {k: np.array([r["diagnostics"][k] for r in rec]) for k in keys}
    norm, ref = np.ones(2), "start"
    if "P_plain" in summ and "P_start" in summ:
        norm = np.abs(np.array(summ["P_start"])) / np.abs(np.array(summ["P_plain"]))
        ref = "plain plate"
    k = a.scale / 1e3

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.5})
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(3.4, 3.4), sharex=True, constrained_layout=True,
                                     gridspec_kw={"height_ratios": [1, 1, 1.4]})
    if a.target_hz:
        lo, hi = (a.target_hz * k * np.sqrt((1 - a.tol) / (1 + a.tol)),
                  a.target_hz * k * np.sqrt((1 + a.tol) / (1 - a.tol)))
        a1.axhspan(lo, hi, color="0.88", lw=0)
        a1.axhline(a.target_hz * k, color="0.55", lw=0.6, ls="--")
    a1.plot(it, d["mean_freq_hz"] * k, color="k", lw=0.8)
    a1.set_ylabel("mean freq.\n(kHz)")

    a2.axhspan(-0.5, 0.5, color="0.88", lw=0)
    a2.plot(it, 100 * d["freq_split"], color="k", lw=0.6)
    a2.set_ylim(-2.5, 2.5)
    a2.set_yticks([-2, 0, 2])
    a2.set_ylabel("split (%)")

    a3.plot(it, d["perf"] * norm[0] * norm[1], color="k", lw=1.0, label=r"ellipse area $P_AP_B$")
    a3.plot(it, d["perf_B"] * norm[1], color=RED, lw=0.9, label=r"drag $P_B$")
    a3.plot(it, d["perf_A"] * norm[0], color=BLUE, lw=0.9, label=r"push $P_A$")
    a3.axhline(1.0, color="0.6", lw=0.5, ls=":")
    a3.set_ylabel(f"relative to\n{ref}")
    a3.set_xlabel("iteration")
    a3.legend(loc="upper left", frameon=False, handlelength=1.6)
    for ax in (a1, a2, a3):
        ax.tick_params(width=0.5, length=2.5)
        ax.set_xlim(0, len(rec) - 1)
    fig.align_ylabels((a1, a2, a3))
    fig.savefig(a.out)
    print("wrote", a.out, "normalised to", ref, norm)


if __name__ == "__main__":
    main()
