"""Why do the patches move the 3D stator's frequencies less than the laminate predicts?

On the plain plate, solve the 3D solid and the plate model with:

* ``bare``: no patches;
* ``patch``: PZT-5A under the three patch footprints (as in the paper's 3D check);
* ``patch_massless``: the same layer with zero density (its stiffness alone);
* ``full``: PZT-5A under the whole plate (a uniform laminate, where the
  laminated plate theory holds without edge effects);
* ``full_massless``.

The plate model is run with the laminate bent about its neutral surface and
about the plate mid-plane.  Writes ``results/usm_patch_diag3d.json``.

    tools/field6/run_full.sh usm_patch_diag3d tools/field6/usm_patch_diag3d.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_3d as t  # noqa: E402  (first: numpy keeps run_full.sh's threads)
import usm_patch_common as pc  # noqa: E402

import numpy as np  # noqa: E402

from chladni_topopt.usm import PatchLaminate, laminated_assembler, patch_elements  # noqa: E402

base = pc.base
ROOT = HERE.parents[1]
CASES = {
    "bare": None,
    "patch": ("patch", t.PZT),
    "patch_massless": ("patch", dict(t.PZT, rho=0.0)),
    "full": ("full", t.PZT),
    "full_massless": ("full", dict(t.PZT, rho=0.0)),
}


def run3d(x2d, refs, case):
    orig = t.build

    def build(mask, nz, patches, patch_t):
        layers = []
        if case is not None:
            where, mat = case
            pa, pb = t.patch_masks()
            foot = ((pa | (pb != 0)) & mask) if where == "patch" else mask
            layers.append((-patch_t, 0.0, foot, mat))
        for s in range(nz):
            layers.append((t.H * s / nz, t.H * (s + 1) / nz, mask, t.BRONZE))
        return t.Solid(layers)

    t.build = build
    try:
        return t.evaluate("diag", x2d, 2, case is not None, 0.05, refs)
    finally:
        t.build = orig


def run2d(x2d, case, reference):
    base._init() if not base._ctx else None
    ctx = base._ctx
    ctx.setdefault("asm_bare", ctx["asm"])
    if case is None:
        ctx["asm"] = ctx["asm_bare"]
    else:
        where, mat = case
        elems = (patch_elements(ctx["mesh"], ctx["geom"]) if where == "patch"
                 else np.arange(ctx["mesh"].n_elem))
        lam = PatchLaminate(e=mat["E"], poisson=mat["nu"], rho=mat["rho"], thickness=0.05,
                            reference=reference)
        ctx["asm"] = laminated_assembler(ctx["asm_bare"], elems, lam, base.E, base.RHO)
    return base.evaluate(x2d)


def main():
    pc.use_laminate("off")
    x = base.design("plain", 0, 0)
    refs, _ = t.refs_2d(x)
    out = {}
    for name, case in CASES.items():
        r3 = run3d(x, refs, case)
        row = {"3d": dict(fA=r3["A"]["freq_hz"], fB=r3["B"]["freq_hz"], QA=r3["A"]["Q"], QB=r3["B"]["Q"],
                          tipA=r3["A"]["tip"], tipB=r3["B"]["tip"], PA=r3["A"]["P"], PB=r3["B"]["P"],
                          mac=(r3["A"]["mac"], r3["B"]["mac"]))}
        for ref in ("neutral", "plate"):
            r2 = run2d(x, case, ref)
            row[ref] = dict(fA=r2["A"]["freq_hz"], fB=r2["B"]["freq_hz"], PA=r2["A"]["P"], PB=r2["B"]["P"])
        out[name] = row
        print(f"{name:15s} 3D fA {row['3d']['fA']:7.2f} fB {row['3d']['fB']:7.2f} | "
              f"neutral {row['neutral']['fA']:7.2f} {row['neutral']['fB']:7.2f} | "
              f"plate {row['plate']['fA']:7.2f} {row['plate']['fB']:7.2f}", flush=True)
    (ROOT / "results/usm_patch_diag3d.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
