"""Does the plate model with laminated patches predict the 3D stator?

Every crisp design already solved as a 3D solid with PZT patches
(``results/usm_3d_nz2_pzt_all.json`` and the two 3D trim sweeps) is solved
again in the plate model three ways: bare plate under the patches (the
paper's model), and with the PZT layer bonded on the patch footprints,
bent about the laminate's neutral surface or about the plate's mid-plane
(:class:`chladni_topopt.usm.PatchLaminate`).  Reported per design: f_A, f_B,
the split, and P_A, P_B and their product relative to the plain plate in the
same model.

    tools/field6/run_full.sh usm_patch_validate tools/field6/usm_patch_validate.py

Writes ``results/usm_patch_validation.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_patch_common as pc  # noqa: E402  (sets BLAS threads via usm_slot_baseline)
import usm_3d as t  # noqa: E402

import numpy as np  # noqa: E402

base = pc.base
ROOT = HERE.parents[1]
MODELS = ("off", "neutral", "plate")


def geometries():
    """(label, group, xbar, 3D result) for every design with a 3D-with-patches solve."""
    ds = t.designs()
    all3 = json.loads((ROOT / "results/usm_3d_nz2_pzt_all.json").read_text())
    out = [(k, "paper" if k != "usm_simp_full" else "other", ds[k] if k in ds else None, v)
           for k, v in all3.items()]
    simp = ROOT / "results/usm_simp_full/design.npz"
    out = [(k, g, (x if x is not None else (np.load(simp)["xbar"] >= 0.5).astype(float)), v)
           for k, g, x, v in out]
    tr = json.loads((ROOT / "results/usm_3d_trim_ours_nz2_pzt.json").read_text())
    for r in tr["rows"]:
        pr = r["params"]
        x = ds["ours_untrimmed"] * base.design_params(pr) if pr else ds["ours_untrimmed"]
        out.append((f"ours trim {pr}" if pr else "ours untrimmed", "trim", x, r))
    tn = json.loads((ROOT / "results/usm_3d_trim_notch_nz2_pzt.json").read_text())
    for r in tn["rows"]:
        out.append((f"notch b={r['params']['b']}", "trim", base.design_params(r["params"]), r))
    return out, all3["plain"]


def summary(r, plain):
    return dict(fA=r["A"]["freq_hz"], fB=r["B"]["freq_hz"], split=r["split_percent"],
                PA=r["A"]["P"] / plain["A"]["P"], PB=r["B"]["P"] / plain["B"]["P"],
                area=r["A"]["P"] * r["B"]["P"] / (plain["A"]["P"] * plain["B"]["P"]),
                macA=r["A"].get("mac"), macB=r["B"].get("mac"))


def main():
    geos, plain3 = geometries()
    rows = []
    plain2 = {}
    for model in MODELS:
        pc.use_laminate(model)
        plain2[model] = base.evaluate(base.design("plain", 0, 0))
    for label, group, x, r3 in geos:
        row = {"design": label, "group": group, "3d": summary(r3, plain3)}
        for model in MODELS:
            pc.use_laminate(model)
            row[model] = summary(base.evaluate(x), plain2[model])
        rows.append(row)
        s = f"{label:42s} 3D {row['3d']['split']:+6.2f}% x{row['3d']['area']:.2f}"
        for model in MODELS:
            m = row[model]
            s += f" | {model[:4]} {m['split']:+6.2f}% x{m['area']:.2f} f {0.5 * (m['fA'] + m['fB']):6.1f}"
        print(s, flush=True)

    # Errors against 3D, over the designs of the paper and the trim variants.
    stats = {}
    for model in MODELS:
        sel = [r for r in rows if r["group"] != "other" and r["design"] != "plain"]
        ds_ = np.array([r[model]["split"] - r["3d"]["split"] for r in sel])
        fr = np.array([0.5 * (r["3d"]["fA"] + r["3d"]["fB"]) / (0.5 * (r[model]["fA"] + r[model]["fB"]))
                       for r in sel])
        la = np.array([np.log(r[model]["area"] / r["3d"]["area"]) for r in sel])
        lpa = np.array([np.log(r[model]["PA"] / r["3d"]["PA"]) for r in sel])
        lpb = np.array([np.log(r[model]["PB"] / r["3d"]["PB"]) for r in sel])
        stats[model] = dict(
            n=len(sel),
            split_bias_pp=float(ds_.mean()), split_rms_pp=float(np.sqrt(np.mean(ds_**2))),
            split_maxabs_pp=float(np.abs(ds_).max()),
            freq_ratio_3d_over_model_mean=float(fr.mean()), freq_ratio_spread=float(fr.max() - fr.min()),
            area_ratio_geomean=float(np.exp(la.mean())), area_ratio_max=float(np.exp(np.abs(la).max())),
            PA_ratio_geomean=float(np.exp(lpa.mean())), PB_ratio_geomean=float(np.exp(lpb.mean())),
        )
        print(model, json.dumps(stats[model]), flush=True)
    out = {"rows": rows, "stats": stats,
           "plain": {"3d": summary(plain3, plain3) | {"fA": plain3["A"]["freq_hz"], "fB": plain3["B"]["freq_hz"]},
                     **{m: {"fA": plain2[m]["A"]["freq_hz"], "fB": plain2[m]["B"]["freq_hz"],
                            "split": plain2[m]["split_percent"]} for m in MODELS}}}
    (ROOT / "results/usm_patch_validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
