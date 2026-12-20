"""Paper figure: where the stress goes, per unit of tip motion, in 3D with patches.

For the hand-tuned notches (depth re-tuned to 0.36 m), the density-based
stator and the level-set stator (re-trimmed in 3D), each mode is solved as a
3D solid with PZT patches exactly as in tools/field6/usm_3d.py.  Each plate
element gets its largest von Mises stress over its lower face, centre and
upper face, divided by the mode's tip motion (normal motion for push, tilt
for drag), and that is divided by the same measure's 99.5th percentile on the
plain plate.  A value of 1 is therefore as stressed, per unit tip motion, as
the plain plate at its peak.  The quarter model is mirrored to the full plate.

    python tools/field6/usm_stress_figure.py out.pdf
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_3d as t  # noqa: E402  (sets the BLAS threads)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NZ, PATCH_T = 2, 0.05


def stress_field(x2d, refs):
    """Per-element (quarter) stress per unit tip motion for modes A and B."""
    solid = t.build(t.quarter(x2d), NZ, True, PATCH_T)
    K, M = solid.assemble()
    plate_layers = [i for i, l in enumerate(solid.layers) if l[3] is t.BRONZE]
    out = {}
    for cls, ref in zip("AB", refs):
        vals, modes = t.solve(solid, K, M, cls)
        macs = []
        for q in range(modes.shape[1]):
            w, ok = t.midplane_w(solid, modes[:, q])
            r = ref[ok]
            macs.append(float((w[ok] @ r) ** 2 / ((w[ok] @ w[ok]) * (r @ r) + 1e-300))
                        if vals[q] > 1.0 else 0.0)
        phi = modes[:, int(np.argmax(macs))]
        it, jt = 2 * t.QX, 2 * t.QY
        if cls == "A":
            m = float(t.node_uz(solid, phi, it, jt, t.H / 2))
        else:
            d = t.DX / 2
            f1 = t.node_uz(solid, phi, it, jt - 1, t.H / 2)
            f2 = t.node_uz(solid, phi, it, jt - 2, t.H / 2)
            m = float(-(8 * f1 - f2) / (6 * d))
        field = np.full((t.QX, t.QY), np.nan)
        allvm = []
        for L in plate_layers:
            for s in (-1.0, 0.0, 1.0):
                eps, conn = t.element_fields(solid, phi, L, (0.0, 0.0, s))
                vm = t.von_mises(eps, t.BRONZE) / abs(m)
                allvm.append(vm)
                ex = np.min(conn % solid.nxn, axis=1) // 2
                ey = np.min((conn // solid.nxn) % solid.nyn, axis=1) // 2
                cur = field[ex, ey]
                field[ex, ey] = np.where(np.isnan(cur), vm, np.maximum(cur, vm))
        out[cls] = (field, float(np.percentile(np.concatenate(allvm), 99.5)))
    return out


def mirror(q):
    """Quarter (60, 50) -> full plate (120, 100)."""
    top = np.concatenate([q, q[::-1]], axis=0)
    return np.concatenate([top, top[:, ::-1]], axis=1)


def main(out):
    ds = t.designs()
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]["params"]
    notch = t.base.design_params(dict(perf, b=0.36))
    ours = ds["ours_untrimmed"] * t.base.design_params({"xc": 0.3, "hw": 0.08, "b": 0.02})
    simp = (np.load(ROOT / "results/usm_simp_full/design.npz")["xbar"] >= 0.5).astype(float)
    plain = stress_field(ds["plain"], t.refs_2d(ds["plain"])[0])
    slits = (np.load(ROOT / "results/usm_param_baseline/best.npz")["xbar"] >= 0.5).astype(float)
    designs = [("hand notches", notch), ("parametric slits", slits),
               ("density-based", simp), ("level set (ours)", ours)]
    fields = [(name, stress_field(x, t.refs_2d(x)[0])) for name, x in designs]

    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#fcfcfb", "#cfe0f6", "#86b2ea", "#2a78d6", "#14438a", "#0b0b0b"])
    cmap.set_bad("#cfcec9")  # holes
    vmax = 3.0
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.05), constrained_layout=True)
    for col, (name, f) in enumerate(fields):
        for row, (cls, label) in enumerate((("A", "push A"), ("B", "drag B"))):
            q, pooled = f[cls]
            ref = plain[cls][1]
            img = mirror(q / ref).T
            ax = axes[row, col]
            im = ax.imshow(img, origin="lower", extent=(0, 2.4, 0, 2.0), cmap=cmap,
                           vmin=0, vmax=vmax, interpolation="nearest")
            # same statistic as the stress-limited output in Table I
            peak = pooled / ref
            ax.set_title(f"{name}\n{label}: peak {peak:.1f}" if row == 0
                         else f"{label}: peak {peak:.1f}")
            ax.set_xticks([0, 1.2, 2.4])
            ax.set_yticks([0, 1, 2])
            ax.plot(1.2, 1.0, "*", color="#eb6834", ms=6, mec="k", mew=0.4)
    cb = fig.colorbar(im, ax=axes, shrink=0.9, extend="max")
    cb.set_label("von Mises stress per unit tip motion\n(1 = plain plate's peak)")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "usm_stress.pdf")
