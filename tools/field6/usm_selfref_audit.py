"""Audit: 3D scores with each design's own mode references and several stress peaks.

The shared checker (usm_check_design.py) picks modes A and B by MAC against
the paper's level-set stator.  For designs far from it, that can pick the wrong
modes.  This re-solves each design as a 3D solid with PZT patches, picks A and
B by MAC against the design's OWN saved plate-model modes (phi_a, phi_b in its
design.npz), and reports the output per unit stress for four definitions of
the peak stress, since a percentile can skip thin links that hold fewer
samples than the percentile drops:

    max      the largest von Mises sample (centres and faces of plate elements)
    p99.9    99.9th percentile
    p99.5    99.5th percentile (the paper's measure)
    top20    mean of the 20 largest samples

It also reports the MAC each mode would get against the paper design's modes,
to show where the shared checker's references were off.

    python tools/field6/usm_selfref_audit.py   # writes results/hpo/selfref_audit.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_3d as t  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PEAKS = ("max", "p99.9", "p99.5", "top20")


def quarter_w(phi):
    return phi[0::3].reshape(2 * t.QX + 1, 2 * t.QY + 1)[:t.QX + 1, :t.QY + 1]


def peak_values(vm):
    s = np.sort(vm)
    return {"max": float(s[-1]), "p99.9": float(np.percentile(vm, 99.9)),
            "p99.5": float(np.percentile(vm, 99.5)), "top20": float(s[-20:].mean())}


def solve3d(x2d, refs, alt_refs):
    solid = t.build(t.quarter(x2d), 2, True, 0.05)
    K, M = solid.assemble()
    pa, pb = t.patch_masks()
    plate_layers = [i for i, l in enumerate(solid.layers) if l[3] is t.BRONZE]
    out = {}
    for cls, ref, alt in zip("AB", refs, alt_refs):
        vals, modes = t.solve(solid, K, M, cls)

        def macs_for(r):
            m = []
            for q in range(modes.shape[1]):
                w, ok = t.midplane_w(solid, modes[:, q])
                rr = r[ok]
                m.append(float((w[ok] @ rr) ** 2 / ((w[ok] @ w[ok]) * (rr @ rr) + 1e-300))
                         if vals[q] > 1.0 else 0.0)
            return m
        own, other = macs_for(ref), macs_for(alt)
        q = int(np.argmax(own))
        phi, lam = modes[:, q], vals[q]
        eps, conn = t.element_fields(solid, phi, 0, (0.0, 0.0, 0.0))
        ex = np.min(conn % solid.nxn, axis=1) // 2
        ey = np.min((conn // solid.nxn) % solid.nyn, axis=1) // 2
        pol = (pa[ex, ey] * 1.0) if cls == "A" else pb[ex, ey]
        Q = float(pol @ (eps[:, 0] + eps[:, 1])) * t.DX * t.DX
        it, jt = 2 * t.QX, 2 * t.QY
        if cls == "A":
            m = float(t.node_uz(solid, phi, it, jt, t.H / 2))
        else:
            d = t.DX / 2
            m = float(-(8 * t.node_uz(solid, phi, it, jt - 1, t.H / 2)
                        - t.node_uz(solid, phi, it, jt - 2, t.H / 2)) / (6 * d))
        vm = np.concatenate([t.von_mises(t.element_fields(solid, phi, L, (0.0, 0.0, s))[0], t.BRONZE)
                             for L in plate_layers for s in (-1.0, 0.0, 1.0)])
        out[cls] = dict(freq=float(np.sqrt(lam) / 2 / np.pi), mac_own=own[q],
                        mac_paper_refs_best=max(other), picked_by_paper_refs=int(np.argmax(other)) == q,
                        P=abs(Q * m) / lam, tip=abs(m), peaks=peak_values(vm), n_samples=int(vm.size))
    fa, fb = out["A"]["freq"], out["B"]["freq"]
    out["split"] = 100 * (fb - fa) / (0.5 * (fa + fb))
    return out


def main():
    t.base._init()
    paper = np.load(ROOT / "results/usm_perf2_full/design.npz")
    paper_refs = [quarter_w(paper["phi_a"]), quarter_w(paper["phi_b"])]
    ls_checks = {c["k"]: c["check"] for c in json.loads((ROOT / "results/hpo/levelset_summary.json").read_text())["checks"]}
    designs = [("ours (paper)", ROOT / "results/usm_perf2_full/design.npz", {"xc": 0.3, "hw": 0.08, "b": 0.02})]
    for k in range(5):
        trim = (ls_checks.get(k) or {}).get("final", {}).get("trim") or {}
        designs.append((f"ls_{k}", ROOT / f"results/hpo_ls_full{k}/design.npz", trim))
    designs.append(("density (paper)", ROOT / "results/usm_simp_full/design.npz", {}))
    for k in (1, 2, 3):
        designs.append((f"sd_{k}", ROOT / f"results/hpo/simp_full/sd_{k}/design.npz", {}))

    plain_x = t.base.design("plain", 0, 0)
    plain_refs = t.refs_2d(plain_x)[0]
    plain = solve3d(plain_x, plain_refs, plain_refs)
    rows = []
    for name, path, trim in designs:
        d = np.load(path)
        if "phi_a" not in d:
            print(f"{name}: no saved modes, skipped", flush=True)
            continue
        x = (d["xbar"] >= 0.5).astype(float)
        if trim:
            x = x * t.base.design_params(trim)
        refs = [quarter_w(d["phi_a"]), quarter_w(d["phi_b"])]
        r = solve3d(x, refs, paper_refs)
        area = r["A"]["P"] * r["B"]["P"] / (plain["A"]["P"] * plain["B"]["P"])
        stress = {p: (r["A"]["tip"] / r["A"]["peaks"][p]) * (r["B"]["tip"] / r["B"]["peaks"][p])
                  / ((plain["A"]["tip"] / plain["A"]["peaks"][p]) * (plain["B"]["tip"] / plain["B"]["peaks"][p]))
                  for p in PEAKS}
        row = dict(name=name, trim=trim, split=r["split"], area_rel=area, stress_rel=stress,
                   mac_own=[r["A"]["mac_own"], r["B"]["mac_own"]],
                   paper_refs_pick_same=[r["A"]["picked_by_paper_refs"], r["B"]["picked_by_paper_refs"]],
                   freq=[r["A"]["freq"], r["B"]["freq"]])
        rows.append(row)
        print(f"{name:16s} split {r['split']:+6.2f}%  per volt x{area:7.2f}  "
              + "  ".join(f"{p} x{stress[p]:.2f}" for p in PEAKS)
              + f"  MAC own {row['mac_own'][0]:.2f}/{row['mac_own'][1]:.2f}"
              + f"  paper-refs pick same mode: {row['paper_refs_pick_same']}", flush=True)
    (ROOT / "results/hpo/selfref_audit.json").write_text(json.dumps({"plain": plain, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
