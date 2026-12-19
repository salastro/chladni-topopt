"""Tabulate stator runs: split, patterns, supports, patches, tip, holes, and split stability.

    python tools/field6/usm_table.py results/usm_abl_a_quick results/usm_support_quick ...
"""
import json
import sys

import numpy as np


def row(d):
    s = json.load(open(f"{d}/summary.json"))
    h = json.load(open(f"{d}/history.json"))["records"]
    f = np.array([r["target_frequencies"] for r in h])
    split = 100 * np.abs(f[:, 1] - f[:, 0]) / (0.5 * f.sum(axis=1))
    first = next((i for i, v in enumerate(split) if v <= 0.5), None)
    tail = split[-100:]
    fin, ini = s["final"], s["initial"]
    a, b = fin["mode_A"], fin["mode_B"]
    feas = all(v <= 1e-9 for v in s["constraints"].values())
    return dict(
        run=d.split("/")[-1], it=s["iterations"], split0=ini["split_percent"], split=fin["split_percent"],
        first_ok=first, tail_min=tail.min(), tail_max=tail.max(),
        trA=100 * a["traced"], trB=100 * b["traced"], gapA=a["mean_gap_mm"], gapB=b["mean_gap_mm"],
        supA0=ini["mode_A"]["support_amplitude"], supB0=ini["mode_B"]["support_amplitude"],
        supA=a["support_amplitude"], supB=b["support_amplitude"],
        uA=a["patch_uniformity"], uB=b["patch_uniformity"], tipA=a["tip_vs_initial"], tipB=b["tip_vs_initial"],
        cA=a["coupling_vs_initial"], cB=b["coupling_vs_initial"],
        fA=a["frequency_hz"], fB=b["frequency_hz"], holes=fin["holes"], solid=fin["solid_fraction"], feasible=feas,
    )


rows = [row(d.rstrip("/")) for d in sys.argv[1:]]
keys = list(rows[0])
print(" | ".join(keys))
for r in rows:
    print(" | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r.values()))
