"""Does a tracked stator mode veer with a neighbour of its own symmetry class?

    python tools/field6/usm_patch_veer.py 2d  RUN[:off] ...      # plate model
    tools/field6/run_full.sh NAME tools/field6/usm_patch_veer.py 3d RUN ...

2d: class spectra (A: even in x and y; B: even in x, odd in y) of the smooth
design (cubic stiffness), the cut one, and the cut one without detached
pieces, each mode with its MAC (on w) with the smooth design's tracked mode;
then the same along the path xbar(s) = (1-s) smooth + s cut.  3d: the cut
designs as solids with patches.  ``:off`` uses the bare plate, else the
shear-lag laminate (0.05).  Writes results/usm_patch_veer_{2d,3d}.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_3d as t  # noqa: E402
import usm_patch_common as pc  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse.linalg as sla  # noqa: E402
from scipy import ndimage  # noqa: E402

b = pc.base
ROOT = HERE.parents[1]


def drop_detached(x):
    m = x.reshape(b.NX, b.NY) >= 0.5
    lab, n = ndimage.label(m)  # face-connected
    sizes = np.bincount(lab.ravel())[1:]
    return (lab == 1 + int(np.argmax(sizes))).ravel().astype(float), sorted(map(int, sizes))[::-1]


def spectrum(x, refs, power=1.0, n=26):
    c = b._ctx
    K, M = c["asm"].stiffness(c["mat"].youngs(x**power)), c["asm"].mass(c["mat"].density(x))
    vals, vecs = sla.eigsh(K, n, M, sigma=-1.0e4, which="LM")
    full = np.zeros((c["mesh"].n_dof, n))
    full[c["dofs"].free] = vecs
    pw = [g.weights(c["mesh"]) for g in c["geom"].patch_groups()]
    tip = (c["form"]._tip_w, c["form"]._tip_tx)
    out, tracked = {"A": [], "B": []}, {}
    for k in np.argsort(vals):
        if vals[k] < 1e3:
            continue
        w = full[0::3, k].reshape(b.NX + 1, b.NY + 1)
        nw = (w * w).sum()
        ex, ey = (w * w[::-1]).sum() / nw, (w * w[:, ::-1]).sum() / nw
        if ex < 0.9 or abs(ey) < 0.9:
            continue
        s = "A" if ey > 0 else "B"
        i = "AB".index(s)
        Q = c["form"]._patch(pw[i], full[:, k])[1]
        out[s].append(dict(f=float(np.sqrt(vals[k]) / 2 / np.pi), mac=b.mac(full[0::3, k], refs[i][0::3]),
                           P=float(abs(Q * full[tip[i], k]) / vals[k])))
        if s not in tracked or out[s][-1]["mac"] > tracked[s][0]:
            tracked[s] = (out[s][-1]["mac"], full[:, k])
    return out, [tracked[s][1] for s in "AB"]


def line(tag, sp):
    print(f"  {tag:22s}", " | ".join(s + " " + "  ".join(
        f"{m['f']:.1f}({m['mac']:.2f},P{m['P'] * 1e7:.2f})" for m in sp[s] if m["f"] < 260) for s in "AB"), flush=True)


def main():
    res = {}
    mode, runs = sys.argv[1], sys.argv[2:]
    b._init()
    for spec in runs:
        run, _, off = spec.partition(":")
        pc.use_laminate("off") if off else pc.use_laminate("neutral", shear_lag=0.05)
        d = np.load(ROOT / run / "design.npz")
        xs = d["xbar"]
        xc = (xs >= 0.5).astype(float)
        xd, sizes = drop_detached(xc)
        refs = (d["phi_a"], d["phi_b"])
        r = res[run] = {"pieces_elements": sizes}
        print(f"{run} [{'bare' if off else 'laminate'}] pieces {sizes}", flush=True)
        if mode == "2d":
            for tag, x, p in (("smooth", xs, 3.0), ("cut", xc, 1.0), ("cut, main piece", xd, 1.0)):
                r[tag] = spectrum(x, refs, p)[0]
                line(tag, r[tag])
            r["path"] = []
            for s in np.linspace(0, 1, 11):
                # the cubic law at both ends: a cut design is 0/1, so the law is exact there
                sp = spectrum((1 - s) * xs + s * xc, refs, 3.0)[0]
                r["path"].append(dict(s=float(s), **sp))
                line(f"path s={s:.1f}", sp)
        else:
            own = [ph[0::3].reshape(b.NX + 1, b.NY + 1)[:t.QX + 1, :t.QY + 1] for ph in refs]
            for tag, x in (("cut", xc), ("cut, main piece", xd)):
                if tag != "cut" and len(sizes) == 1:
                    continue
                sol = t.build(t.quarter(x), 2, True, 0.05)
                K, M = sol.assemble()
                sp = {}
                for s, ref in zip("AB", own):
                    vals, modes = t.solve(sol, K, M, s, 14)
                    sp[s] = []
                    for q in range(len(vals)):
                        if vals[q] < 1e3:
                            continue
                        w, ok = t.midplane_w(sol, modes[:, q])
                        sp[s].append(dict(f=float(np.sqrt(vals[q]) / 2 / np.pi),
                                          mac=float((w[ok] @ ref[ok])**2 / ((w[ok] @ w[ok]) * (ref[ok] @ ref[ok]))), P=0.0))
                e = t.evaluate(tag, x, 2, True, 0.05, own)
                r[tag] = dict(sp, split=e["split_percent"], PA=e["A"]["P"], PB=e["B"]["P"])
                line("3D " + tag, sp)
                print(f"     split {e['split_percent']:+.2f}  PA {e['A']['P']/5.108295549e-12:.2f} PB {e['B']['P']/6.907524643e-12:.2f} of plain")
    out = ROOT / f"results/usm_patch_veer_{mode}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **res}, indent=1))


if __name__ == "__main__":
    main()
