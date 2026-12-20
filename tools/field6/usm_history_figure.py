"""Column-width convergence figure of a stator run (paper Fig. 3).

    python tools/field6/usm_history_figure.py results/usm_perf2_full out.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

run, out = Path(sys.argv[1]), sys.argv[2]
rec = json.loads((run / "history.json").read_text())["records"]
it = np.arange(len(rec))
f = np.array([r["target_frequencies"] for r in rec]) if "target_frequencies" in rec[0] else None
d = {k: np.array([r["diagnostics"][k] for r in rec]) for k in ("perf", "perf_A", "perf_B", "mean_freq_hz", "freq_split")}
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True, constrained_layout=True)
freq_line, = a1.plot(it, d["mean_freq_hz"], color="k", lw=0.8, label="mean frequency (model)")
a1.set_ylabel("frequency (Hz)")
b1 = a1.twinx()
b1.semilogy(it, np.maximum(100 * np.abs(d["freq_split"]), 1e-3), color="tab:red", lw=0.6, alpha=0.8)
b1.axhline(0.5, color="tab:red", ls="--", lw=0.6)
b1.set_ylabel("split (%)", color="tab:red")
b1.tick_params(axis="y", colors="tab:red")
b1.legend(handles=[freq_line], loc="upper right", frameon=True, framealpha=1.0,
           edgecolor="none", facecolor="white")
for k, lab, c in (("perf", "ellipse area", "k"), ("perf_B", "drag $P_B$", "tab:orange"), ("perf_A", "push $P_A$", "tab:blue")):
    a2.plot(it, d[k], color=c, lw=0.9, label=lab)
a2.set_ylabel("relative to start")
a2.set_xlabel("iteration")
a2.legend(loc="upper left", frameon=False)
fig.savefig(out)
print("wrote", out)
