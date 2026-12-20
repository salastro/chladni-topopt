"""3D check of cut density-based designs with mode identification by the run's
own saved modes (diagnostic companion to usm_check_design.py, whose mode
references are the level-set stator's).  Same 3D model and trim rule: the
untrimmed cut design first, then six notch trims if its split exceeds 0.5 %.

    python tools/field6/usm_hpo_simp_3d_selfref.py <name> <design.npz> ...   (pairs)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_3d as t  # noqa: E402
import usm_perf_trim as tp  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
t.base._init()
plain3 = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())["plain"]
args = sys.argv[1:]
for name, path in zip(args[0::2], args[1::2]):
    d = np.load(path)
    x0 = (d["xbar"] >= 0.5).astype(float)
    link = tp.narrowest_link(x0)
    refs = [phi[0::3].reshape(2 * t.QX + 1, 2 * t.QY + 1)[:t.QX + 1, :t.QY + 1]
            for phi in (d["phi_a"], d["phi_b"])]
    if link["pieces"] > 1:
        res = {"name": name, "pieces": link["pieces"], "failed": "cut plate falls into pieces"}
    else:
        tried = []
        for c in [{}] + [dict(xc=xc, hw=0.08, b=b) for xc in (0.3, 0.7, 0.9) for b in (0.02, 0.04)]:
            x = x0 * t.base.design_params(c) if c else x0
            o = t.evaluate(str(c), x, 2, True, 0.05, refs)
            tried.append(dict(trim=c, split=o["split_percent"], area_rel=o["score"] / plain3["score"],
                              stress_rel=o["stress_score"] / plain3["stress_score"],
                              mac=[o["A"]["mac"], o["B"]["mac"]], f=[o["A"]["freq_hz"], o["B"]["freq_hz"]]))
            print(name, tried[-1], flush=True)
            if not c and abs(o["split_percent"]) <= 0.5:
                break
        ok = [r for r in tried if abs(r["split"]) <= 0.5]
        fin = max(ok, key=lambda r: r["area_rel"]) if ok else min(tried, key=lambda r: abs(r["split"]))
        res = {"name": name, "pieces": 1, "link": link, "solid_fraction": float(x0.mean()),
               "final": dict(fin, matched=bool(ok)), "tried": tried}
    out = ROOT / "results" / "hpo" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "check_selfref.json").write_text(json.dumps(res, indent=1, default=float))
    f = res.get("final")
    print(f"== {name}: " + (res.get("failed") or
          f"3D split {f['split']:+.2f}% matched {f['matched']} per volt x{f['area_rel']:.2f} "
          f"per stress x{f['stress_rel']:.2f} link {link.get('narrowest_link_elements')}"), flush=True)
