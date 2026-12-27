"""Collect the patched-model runs into one table.

    python tools/field6/usm_patch_summary.py [run dirs...]

For each run (``summary.json`` and ``check_patch.json``): the smooth
optimised design in its own model (split, mean frequency, P_A, P_B and their
product relative to the plain plate in the same model), the design cut at
xbar >= 0.5 in the same plate model, the cut design as a 3D solid with PZT
patches, and the final 3D design (trimmed if needed).  Writes
``results/usm_patch_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ["usm_patch_full", "usm_patch_start_4x3", "usm_patch_start_6x5", "usm_patch_start_8x6",
           "usm_abl_nodal_full", "usm_abl_nofreq_full", "usm_abl_linear_full"]


def row(run: Path) -> dict | None:
    if not (run / "summary.json").exists():
        return None
    s = json.loads((run / "summary.json").read_text())
    fin = s["final"]
    pp, pf = s["P_plain"], s["P_final"]
    out = {"run": run.name, "holes": s.get("args", {}).get("holes"),
           "iterations": s["iterations"],
           "model": {"split": fin["split_percent"],
                     "f": 0.5 * (fin["mode_A"]["frequency_hz"] + fin["mode_B"]["frequency_hz"]),
                     "PA": pf[0] / pp[0], "PB": pf[1] / pp[1], "area": pf[0] * pf[1] / (pp[0] * pp[1]),
                     "vs_start": pf[0] * pf[1] / (s["P_start"][0] * s["P_start"][1])}}
    if (run / "check_patch.json").exists():
        c = json.loads((run / "check_patch.json").read_text())
        cut = c["plate_model"]["cut"]
        out["cut"] = {"split": cut["split"], "f": 0.5 * (cut["fA"] + cut["fB"]), "PA": cut["PA_rel"],
                      "PB": cut["PB_rel"], "area": cut["area_rel"]}
        out["trim_2d"] = c["plate_model"]["trim"]
        a3, f3 = c["as_cut_3d"], c["final_3d"]
        out["as_cut_3d"] = {"split": a3["split"], "f": 0.5 * (a3["fA"] + a3["fB"]), "PA": a3["PA_rel"],
                            "PB": a3["PB_rel"], "area": a3["area_rel"]}
        out["final_3d"] = {"trim": f3["trim"], "split": f3["split"], "matched": f3["matched"],
                           "f": 0.5 * (f3["fA"] + f3["fB"]), "fA": f3["fA"], "fB": f3["fB"],
                           "PA": f3["PA_rel"], "PB": f3["PB_rel"], "area": f3["area_rel"],
                           "stress": f3["stress_rel"]}
        out["link"] = c["link"].get("narrowest_link_elements")
        out["solid_fraction"] = c["solid_fraction"]
    return out


def main():
    runs = [Path(p) for p in sys.argv[1:]] or [ROOT / "results" / n for n in DEFAULT]
    rows = [r for r in map(row, runs) if r]
    (ROOT / "results/usm_patch_summary.json").write_text(json.dumps(rows, indent=1))
    fmt = lambda d: (f"{d['split']:+.2f}% {d['f']:.1f}Hz x{d['area']:.2f} "  # noqa: E731
                     f"(A {d['PA']:.2f}, B {d['PB']:.2f})")
    for r in rows:
        print(f"{r['run']}: model {fmt(r['model'])}")
        if "cut" in r:
            print(f"    cut {fmt(r['cut'])} | 3D as cut {fmt(r['as_cut_3d'])}")
            f = r["final_3d"]
            print(f"    3D final {f['trim'] or 'untrimmed'}: {fmt(f)} "
                  f"{'matched' if f['matched'] else 'NOT matched'}  link {r['link']}")


if __name__ == "__main__":
    main()
