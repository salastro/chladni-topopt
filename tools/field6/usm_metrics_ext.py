"""More stator metrics, on top of tools/field6/usm_metrics.py.

    slits5            top five slit designs, each re-tuned in 3D by its own slit 1
    final RUN_DIR     full metrics of a run's final trimmed design (check_patch.json)
    cleanup RUN_DIR   minimum-feature cleanup, trimmed in the shear-lag laminate model
    spring [RUN_DIR]  split shift from a normal spring at the tip, plate model

3D commands only through tools/field6/run_full.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_metrics as um  # noqa: E402
import usm_patch_common as pc  # noqa: E402

import numpy as np  # noqa: E402

b = pc.base
ROOT, OUT = um.ROOT, um.OUT
LAG = 0.05
_plain_init = b._init


def _own_init():
    """Baseline context with the laminate and the run's own modes as MAC references."""
    _plain_init()
    pc.use_laminate("neutral", shear_lag=LAG)
    d = np.load(os.environ["USM_RUN"] + "/design.npz")
    b._ctx["refs"] = (d["phi_a"], d["phi_b"])


def _trim_init(path):
    b._init = _own_init
    um._LIMITS.append(__import__("threadpoolctl").threadpool_limits(2))
    import usm_perf_trim as pt
    pt._init(path)


def load_final(run: Path):
    d = np.load(run / "design.npz")
    trim = json.loads((run / "check_patch.json").read_text())["final_3d"]["trim"]
    x = (d["xbar"] >= 0.5).astype(float)
    return (x * b.design_params(trim) if trim else x), trim


def cmd_slits5(a):
    B = um._base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    b._init()
    recs = json.loads((OUT / "slit_records.json").read_text())["top"][:5]
    out = []
    for rank, r in enumerate(recs, 1):
        n0 = np.array(r["counts"])
        rows = {}
        refs, _ = um.plate_model(um.slit_design(n0))

        def ev(k):
            n = n0.copy()
            n[1] += k
            o = um.solve3d(um.slit_design(n), refs)
            rows[k] = o
            print(f"#{rank} slit1 {k:+d}: split {o['split_percent']:+.2f}% area "
                  f"x{o['score'] / plain['score']:.3f}", flush=True)
            return o["split_percent"]

        k, s = 0, ev(0)
        for _ in range(4):   # about 0.6 points per element
            if abs(s) <= 0.3:
                break
            nxt = k + (1 if s > 0 else -1) * max(1, round(abs(s) / 0.6))
            if nxt in rows:
                break
            k, s = nxt, ev(nxt)
        best = min(rows, key=lambda q: abs(rows[q]["split_percent"]))
        out.append({"rank": rank, "counts": n0.tolist(), "slit1_change": int(best),
                    "sweep": {str(q): [v["split_percent"], v["score"] / plain["score"]] for q, v in rows.items()},
                    "rel": um.relative(rows[best], plain, fref),
                    "ours_vs": um.advantage(B["raw"]["ours"], rows[best], fref)})
        um._write("slits5_retuned.json", out)
    for r in out:
        print(f"slits #{r['rank']} slit1 {r['slit1_change']:+d}: split {r['rel']['split_percent']:+.2f}% "
              f"area x{r['rel']['area_rel']:.3f} (@fref x{r['rel']['area_rel_at_fref']:.3f})")


def cmd_final(a):
    B = um._base()
    plain, fref = B["raw"]["plain"], B["f_ref_hz"]
    os.environ["USM_RUN"] = str(a.run)
    _own_init()
    x, trim = load_final(a.run)
    r = um.full_record(x)
    name = f"final_{a.run.name}"
    base2 = dict(B["raw"])
    rt = OUT / "slit_retune.json"
    if rt.exists():
        base2["slits"] = json.loads(rt.read_text())["final_raw"]
    res = {"run": str(a.run), "trim": trim, "raw": r, "rel": um.relative(r, plain, fref),
           "vs": {k: um.advantage(r, base2[k], fref) for k in ("notch", "slits", "ours")}}
    um._write(name + ".json", res)
    um.report_one(a.run.name[-10:], res["rel"], r)
    for k, v in res["vs"].items():
        print(f"  vs {k}: x{v['area']:.2f} @fref x{v['area_at_fref']:.2f} damping {v['damping']} "
              f"one-frequency {v['one_frequency']}")


def cmd_cleanup(a):
    os.environ["USM_RUN"] = str(a.run)
    b._init = _own_init
    um._trim_init = _trim_init
    um.cmd_cleanup(argparse.Namespace(path=a.run / "design.npz", name=a.run.name, workers=6))


def cmd_spring(a):
    """Spring k at the tip's normal DOF, k = r lambda_A / w_tip^2 (mode A's stiffness at the tip)."""
    import scipy.sparse as sp
    _plain_init()
    designs = {"notch": um.load_designs()["notch"], "slits": np.load(OUT / "slits_retuned.npz")["xbar"]}
    sets = {k: (v, b._ctx["refs"]) for k, v in designs.items()}
    if a.run:
        d = np.load(a.run / "design.npz")
        sets["level_set"] = (load_final(a.run)[0], (d["phi_a"], d["phi_b"]))
    pc.use_laminate("neutral", shear_lag=LAG)
    asm = b._ctx["asm"]
    free = b._ctx["dofs"].free
    i = int(np.flatnonzero(np.arange(b._ctx["mesh"].n_dof)[free] == b._ctx["form"]._tip_w)[0])

    class Sprung:
        k = 0.0

        def __getattr__(self, name):
            return getattr(asm, name)

        def stiffness(self, youngs):
            K = asm.stiffness(youngs)
            return (K + sp.csc_matrix(([self.k], ([i], [i])), shape=K.shape)).tocsc()

    sprung = b._ctx["asm"] = Sprung()
    out = {}
    for name, (x, refs) in sets.items():
        b._ctx["refs"] = refs
        sprung.k = 0.0
        r0 = b.evaluate(x)
        kA = (2 * np.pi * r0["A"]["freq_hz"]) ** 2 / r0["A"]["m"] ** 2
        rows = {}
        for r in (0.001, 0.003, 0.01, 0.03, 0.1):
            sprung.k = r * kA
            q = b.evaluate(x)
            abs_k = r * kA / 200.0   # stiffness scales with size; 12 mm stator, N/m
            rows[str(r)] = {"split_shift_pp": q["split_percent"] - r0["split_percent"], "k_N_per_m_12mm": abs_k}
        # the same absolute stiffness on every design
        same = {}
        for k12 in (1e4, 1e5, 1e6):
            sprung.k = k12 * 200.0
            same[f"{k12:.0e}"] = b.evaluate(x)["split_percent"] - r0["split_percent"]
        out[name] = {"modal_stiffness_N_per_m_12mm": kA / 200.0, "split_0": r0["split_percent"],
                     "fractions": rows, "same_stiffness_shift_pp": same}
        print(name, json.dumps(out[name]), flush=True)
    um._write("spring.json", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("slits5")
    for c in ("final", "cleanup"):
        sub.add_parser(c).add_argument("run", type=Path)
    sub.add_parser("spring").add_argument("run", type=Path, nargs="?")
    a = ap.parse_args()
    {"slits5": cmd_slits5, "final": cmd_final, "cleanup": cmd_cleanup, "spring": cmd_spring}[a.cmd](a)


if __name__ == "__main__":
    main()
