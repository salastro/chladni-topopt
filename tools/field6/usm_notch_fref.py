"""The notch designs that are strongest once rescaled to a common frequency.

usm_metrics.py top5 solves the five notch designs with the largest raw
output.  Output goes as f^-4, so a stiffer design can overtake them once all
are brought to one frequency.  Rank all feasible notch designs by plate-model
output times f^4, then re-tune the best five in 3D with patches as top5 does.

    python tools/field6/usm_notch_fref.py
"""

from __future__ import annotations

import json

import usm_metrics as um


def main() -> None:
    B = um._base()
    plain, ours, fref = B["raw"]["plain"], B["raw"]["ours"], B["f_ref_hz"]
    um.t.base._init()
    perf = json.loads((um.ROOT / "results/usm_slot_baseline/perf.json").read_text())
    at = lambda r: um.at_fref(r, fref)  # noqa: E731
    feas = sorted((r for r in perf["rows"] if um.t.base.perf_feasible(r)), key=at, reverse=True)
    out = []
    for r in feas[:5]:
        print("notch", r["params"], "plate at fref x%.3f" % (at(r) / at(perf["plain"])), flush=True)
        refs, _ = um.plate_model(um.t.base.design_params(r["params"]))
        tune = um.tune_depth(r["params"], refs, plain)
        o = tune["tuned"]
        rec = {"params": r["params"], "plate_at_fref_rel": at(r) / at(perf["plain"]), "best_b": tune["best_b"],
               "sweep": tune["sweep"], "tuned": um.relative(o, plain, fref), "ours_vs": um.advantage(ours, o, fref)}
        out.append(rec)
        um._write("notch_fref.json", out)
        q = rec["tuned"]
        print("  -> split %.2f f %.1f area %.3f at_fref %.3f | ours: raw %.2f at_fref %.2f" % (
            q["split_percent"], q["mean_freq_hz"], q["area_rel"], q["area_rel_at_fref"],
            rec["ours_vs"]["area"], rec["ours_vs"]["area_at_fref"]), flush=True)


if __name__ == "__main__":
    main()
