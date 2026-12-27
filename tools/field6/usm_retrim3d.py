"""Final 3D re-trim of the thickened designs, the same rule for each.

Starting from usm_simp_eval.py's 'thicken' design, predict every 2D trim's 3D
split as its 2D split plus the last 3D - 2D bias, solve the trim predicted
closest to zero, at most three times, and keep the smallest 3D split (the
starting trim included).  The choice looks at the split only, never the output.

    python tools/field6/usm_retrim3d.py ls_bare results/usm_perf2_full/design.npz
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import usm_simp_eval as e
import numpy as np

um, b = e.um, e.b


def main() -> None:
    name, path = sys.argv[1], e.ROOT / sys.argv[2]
    B = json.loads((e.OUT / "base.json").read_text())
    old = json.loads((e.OUT / f"simp_{name}.json").read_text())["variants"]["thicken"]["3d"]
    xc = np.load(e.OUT / f"simp_{name}_thicken.npz")["xbar"]
    b._init()
    refs3 = e.own_quarter_refs(np.load(path))
    stage = e.OUT / f"retrim_{name}_stage.npz"
    np.savez_compressed(stage, x=xc)
    grid = list(um.TRIM_GRID) + [{}]
    with Pool(6, initializer=e._winit, initargs=(str(path), str(stage), e.BARE)) as pool:
        rows = [r for r in pool.map(e._wjob, grid) if "error" not in r]
    stage.unlink()
    key = lambda p: json.dumps(p, sort_keys=True)  # noqa: E731
    ok = {key(r["params"]): r for r in rows if r["free_support"] <= b.SUPPORT_OK
          and all(r[s]["patch_u"] >= b.U_OK for s in "AB")}
    last = old["tried"][-1]
    bias = last["split_3d"] - last["split_2d"]
    best = {"trim": old["trim"], "raw": old["raw"]}
    done, tried = {key(old["trim"])}, []
    for _ in range(3):
        cand = min((r for k, r in ok.items() if k not in done), key=lambda r: abs(r["split_percent"] + bias), default=None)
        if cand is None:
            break
        done.add(key(cand["params"]))
        r3 = um.solve3d(xc * e.trim_mask(xc, cand["params"]), refs3)
        bias = r3["split_percent"] - cand["split_percent"]
        rel = um.relative(r3, B["raw"]["plain"], B["f_ref_hz"])
        tried.append({"trim": cand["params"], "split_2d": cand["split_percent"], "split_3d": r3["split_percent"],
                      "area_rel": rel["area_rel"], "mean_freq_hz": rel["mean_freq_hz"]})
        print(tried[-1], flush=True)
        if abs(r3["split_percent"]) < abs(best["raw"]["split_percent"]):
            best = {"trim": cand["params"], "raw": r3}
    k = key(best["trim"])
    out = {"name": name, "start": {"trim": old["trim"], "split_3d": old["raw"]["split_percent"]}, "tried": tried,
           "trim": best["trim"], "raw": best["raw"], "rel": um.relative(best["raw"], B["raw"]["plain"], B["f_ref_hz"]),
           "plate_model": {q: ok[k][q] for q in ("split_percent", "score")} if k in ok else None,
           "vs_notch": um.advantage(best["raw"], B["raw"]["notch"], B["f_ref_hz"])}
    (e.OUT / f"retrim_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    q = out["rel"]
    print("FINAL", name, best["trim"], "split %.3f area %.3f fref %.3f f %.2f" % (
        q["split_percent"], q["area_rel"], q["area_rel_at_fref"], q["mean_freq_hz"]), "PA %.2f PB %.2f" % (
        q["A"]["P_rel"], q["B"]["P_rel"]), "gap", q["A"]["nearest_gap_percent"], q["B"]["nearest_gap_percent"],
        "MAC", q["A"]["mac"], q["B"]["mac"], {a: round(c["product"], 3) for a, c in q["one_frequency"].items()},
        "plate", out["plate_model"], flush=True)


if __name__ == "__main__":
    main()
