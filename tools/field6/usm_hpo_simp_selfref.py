"""Diagnostic: score cut density-based designs with mode identification by
their OWN saved modes (phi_a, phi_b of the run) instead of the level-set
stator's modes, which usm_check_design.py uses.  Plate model only.

    python tools/field6/usm_hpo_simp_selfref.py <design.npz> ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as b  # noqa: E402
import usm_perf_trim as tp  # noqa: E402

import numpy as np  # noqa: E402

b._init()
plain = b.perf_eval(b.design("plain", 0, 0))
for p in sys.argv[1:]:
    d = np.load(p)
    x = (d["xbar"] >= 0.5).astype(float)
    b._ctx["refs"] = (d["phi_a"], d["phi_b"])  # this run's own push and drag modes
    try:
        r = b.perf_eval(x)
        print(f"{p}: pieces {tp.narrowest_link(x)['pieces']}  split {r['split_percent']:+.2f}%  "
              f"MAC {r['A']['mac']:.2f}/{r['B']['mac']:.2f}  pos {r['A']['position']}/{r['B']['position']}  "
              f"area x{r['score'] / plain['score']:.2f}  support {r['free_support']:.3f}  "
              f"u {r['A']['patch_u']:.2f}/{r['B']['patch_u']:.2f}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"{p}: failed {exc}")
