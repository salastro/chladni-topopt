"""3D solid check of stator designs, with or without piezo patches.

The plate model (Mindlin) assumes features wide compared with the thickness;
the optimised stator's narrowest links are 0.06 m wide on a 0.2 m plate.
This solves the cut designs as 3D elastic solids:

* 27-node quadratic hexahedra on the design's 0.02 m voxel grid, ``nz``
  layers through the 0.2 m thickness (quadratic in z, so bending does not
  lock); hole voxels are removed, so the geometry is the cut plate;
* a quarter model, x in [0, 1.2], y in [0, 1.0], with mirror conditions on
  x = 1.2 and y = 1.0: push A is even in x and y (u_x = 0 on x = 1.2, u_y = 0
  on y = 1.0), drag B is even in x and odd in y (u_x = u_z = 0 on y = 1.0);
* optionally piezo patches: a PZT layer of thickness ``patch_t`` bonded under
  the plate on the three patch footprints (PZT-5A, short circuit:
  E = 61 GPa, nu = 0.35, rho = 7750 kg/m^3).

For each design and symmetry class it finds the mode with the largest MAC
against the 2D model's mode (mid-plane w) and reports:

* f_A, f_B and the split (f_B - f_A) / mean f;
* P_A = Q_A w_tip / lambda_A and P_B = Q_B theta_tip / lambda_B for the
  mass-normalised mode, with Q the patch charge, taken as the integral of
  eps_xx + eps_yy over the bonded face under the patch group with its
  polarity (patch layer mid-plane when patches are modelled), w_tip the
  mid-plane deflection at the tip and theta_tip = d w / d y there;
* peak von Mises stress over the plate (element centroids; max and 99.5th
  percentile), and the stress-limited tip motion |m| / sigma_peak.

Everything is relative to the plain plate solved the same way.

    python tools/field6/usm_3d.py [--nz 1] [--patches] [--designs plain notch ours]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usm_slot_baseline as base  # noqa: E402

from chladni_topopt.linalg import default_factorizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BRONZE = dict(E=110e9, nu=0.3, rho=8800.0)
PZT = dict(E=61e9, nu=0.35, rho=7750.0)
H = 0.2           # plate thickness, model scale
DX = 0.02         # voxel size in plane
QX, QY = 60, 50   # quarter: elements in x and y

# -- quadratic hexahedron ----------------------------------------------------

_g, _w = np.polynomial.legendre.leggauss(3)


def _n1(s):
    return np.array([0.5 * s * (s - 1), 1 - s * s, 0.5 * s * (s + 1)])


def _d1(s):
    return np.array([s - 0.5, -2 * s, s + 0.5])


def _shape(xi, eta, zeta):
    """27 shape functions and their natural derivatives; node a = i + 3 j + 9 k."""
    nx, ny, nz = _n1(xi), _n1(eta), _n1(zeta)
    dx, dy, dz = _d1(xi), _d1(eta), _d1(zeta)
    N = np.einsum("i,j,k->kji", nx, ny, nz).ravel()
    dN = np.stack([
        np.einsum("i,j,k->kji", dx, ny, nz).ravel(),
        np.einsum("i,j,k->kji", nx, dy, nz).ravel(),
        np.einsum("i,j,k->kji", nx, ny, dz).ravel(),
    ])
    return N, dN


def _bmat(dN, a, b, c):
    """6 x 81 strain-displacement matrix for a box of half-sizes a, b, c."""
    gx, gy, gz = dN[0] / a, dN[1] / b, dN[2] / c
    B = np.zeros((6, 81))
    B[0, 0::3], B[1, 1::3], B[2, 2::3] = gx, gy, gz
    B[3, 1::3], B[3, 2::3] = gz, gy
    B[4, 0::3], B[4, 2::3] = gz, gx
    B[5, 0::3], B[5, 1::3] = gy, gx
    return B


def _dmat(nu):
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 0.5 / (1 + nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    return D


def element_matrices(dx, dy, dz, nu):
    """Unit-modulus stiffness and unit-density mass of a dx x dy x dz box."""
    a, b, c = dx / 2, dy / 2, dz / 2
    D = _dmat(nu)
    k = np.zeros((81, 81))
    m = np.zeros((81, 81))
    for i, wi in zip(_g, _w):
        for j, wj in zip(_g, _w):
            for l, wl in zip(_g, _w):
                N, dN = _shape(i, j, l)
                B = _bmat(dN, a, b, c)
                wt = wi * wj * wl * a * b * c
                k += wt * B.T @ D @ B
                Nm = np.zeros((3, 81))
                for d in range(3):
                    Nm[d, d::3] = N
                m += wt * Nm.T @ Nm
    return k, m


# -- mesh --------------------------------------------------------------------


class Solid:
    """Voxel solid on a structured grid of quadratic hexahedra.

    ``layers`` lists (z0, z1, mask, material): a layer of elements from z0 to
    z1 present where the (QX, QY) mask is true.  Layers must be contiguous
    in z; each is one element thick (``nz`` sublayers for the plate).
    """

    def __init__(self, layers):
        self.layers = layers
        zs = sorted({z for l in layers for z in l[:2]})
        self.zn = np.array(sorted(set(np.concatenate(
            [np.linspace(z0, z1, 3) for z0, z1, *_ in layers]))))
        self.nxn, self.nyn, self.nzn = 2 * QX + 1, 2 * QY + 1, len(self.zn)
        conn, kE, kn, mr, nus = [], [], [], [], []
        cache = {}
        for z0, z1, mask, mat in layers:
            k0 = int(np.argmin(abs(self.zn - z0)))
            ex, ey = np.nonzero(mask)
            ii, jj, kk = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij")
            # local node a = i + 3 j + 9 k  ->  ordering (k, j, i)
            li = ii.transpose(2, 1, 0).ravel()
            lj = jj.transpose(2, 1, 0).ravel()
            lk = kk.transpose(2, 1, 0).ravel()
            I = 2 * ex[:, None] + li[None]
            J = 2 * ey[:, None] + lj[None]
            K = k0 + lk[None] + 0 * ex[:, None]
            conn.append(I + self.nxn * (J + self.nyn * K))
            key = (round(z1 - z0, 9), mat["nu"])
            if key not in cache:
                cache[key] = element_matrices(DX, DX, z1 - z0, mat["nu"])
            kE.append((cache[key], mat, len(ex)))
        self.conn = np.vstack(conn)
        self.blocks = kE
        used = np.unique(self.conn)
        self.node_map = -np.ones(self.nxn * self.nyn * self.nzn, int)
        self.node_map[used] = np.arange(len(used))
        self.nodes = used
        self.n = 3 * len(used)

    def coords(self):
        k, r = np.divmod(self.nodes, self.nxn * self.nyn)
        j, i = np.divmod(r, self.nxn)
        return np.stack([i * DX / 2, j * DX / 2, self.zn[k]], axis=1)

    def assemble(self):
        rows, cols, kv, mv = [], [], [], []
        start = 0
        for (k0, m0), mat, ne in self.blocks:
            c = self.node_map[self.conn[start:start + ne]]
            dof = (3 * c[:, :, None] + np.arange(3)[None, None]).reshape(ne, 81)
            rows.append(np.repeat(dof, 81, axis=1).ravel())
            cols.append(np.tile(dof, (1, 81)).ravel())
            kv.append(np.tile((mat["E"] * k0).ravel(), ne))
            mv.append(np.tile((mat["rho"] * m0).ravel(), ne))
            start += ne
        r, c = np.concatenate(rows), np.concatenate(cols)
        K = sp.csr_matrix((np.concatenate(kv), (r, c)), shape=(self.n, self.n))
        M = sp.csr_matrix((np.concatenate(mv), (r, c)), shape=(self.n, self.n))
        return K, M


# -- analysis ----------------------------------------------------------------


def quarter(x2d):
    """Full-plate (120, 100) element map -> quarter (60, 50) mask."""
    return x2d.reshape(2 * QX, 2 * QY)[:QX, :QY] >= 0.5


def patch_masks():
    g = base._ctx["geom"]
    c = (np.stack(np.meshgrid(np.arange(QX), np.arange(QY), indexing="ij"), -1) + 0.5) * DX
    def m(r):
        x0, y0, x1, y1 = r
        return (c[..., 0] >= x0) & (c[..., 0] <= x1) & (c[..., 1] >= y0) & (c[..., 1] <= y1)
    # polarity: patch_b[0] is above the drag line (+), patch_b[1] below (-)
    return m(g.patch_a), m(g.patch_b[0]) * 1.0 - m(g.patch_b[1]) * 1.0


def build(mask, nz, patches, patch_t):
    layers = []
    if patches:
        pa, pb = patch_masks()
        foot = (pa | (pb != 0)) & mask
        layers.append((-patch_t, 0.0, foot, PZT))
    for s in range(nz):
        layers.append((H * s / nz, H * (s + 1) / nz, mask, BRONZE))
    return Solid(layers)


def solve(solid, K, M, cls, n_modes=10):
    xyz = solid.coords()
    fix = []
    on_x = np.isclose(xyz[:, 0], QX * DX)
    on_y = np.isclose(xyz[:, 1], QY * DX)
    fix += list(3 * np.flatnonzero(on_x))                      # u_x = 0 on x = 1.2
    if cls == "A":
        fix += list(3 * np.flatnonzero(on_y) + 1)              # u_y = 0 on y = 1.0
    else:
        fix += list(3 * np.flatnonzero(on_y)) + list(3 * np.flatnonzero(on_y) + 2)
    fixed = np.zeros(solid.n, bool)
    fixed[np.array(fix, int)] = True
    free = np.flatnonzero(~fixed)
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    sigma = -1.0e4
    fact = default_factorizer().factorize((Kf - sigma * Mf).tocsc(), definite=True)
    from scipy.sparse.linalg import LinearOperator, eigsh
    op = LinearOperator(Kf.shape, matvec=lambda v: fact.solve(v), dtype=float)
    vals, vecs = eigsh(Kf, n_modes, Mf, sigma=sigma, which="LM", OPinv=op)
    order = np.argsort(vals)
    full = np.zeros((solid.n, n_modes))
    full[free] = vecs[:, order]
    return vals[order], full


def midplane_w(solid, phi):
    """uz on the mid-plane at the 2D model's quarter nodes (0.02 m lattice)."""
    kz = int(np.argmin(abs(solid.zn - H / 2)))
    I, J = np.meshgrid(np.arange(0, 2 * QX + 1, 2), np.arange(0, 2 * QY + 1, 2), indexing="ij")
    g = I + solid.nxn * (J + solid.nyn * kz)
    idx = solid.node_map[g.ravel()]
    w = np.where(idx >= 0, phi[3 * np.maximum(idx, 0) + 2], 0.0)
    return w.reshape(I.shape), idx.reshape(I.shape) >= 0


def node_uz(solid, phi, i, j, z):
    kz = int(np.argmin(abs(solid.zn - z)))
    idx = solid.node_map[i + solid.nxn * (j + solid.nyn * kz)]
    return phi[3 * idx + 2]


def element_fields(solid, phi, layer, point):
    """Strain at a natural point of each element of one layer."""
    start = sum(b[2] for b in solid.blocks[:layer])
    ne = solid.blocks[layer][2]
    c = solid.node_map[solid.conn[start:start + ne]]
    dof = (3 * c[:, :, None] + np.arange(3)[None, None]).reshape(ne, 81)
    z0, z1 = solid.layers[layer][:2]
    _, dN = _shape(*point)
    B = _bmat(dN, DX / 2, DX / 2, (z1 - z0) / 2)
    return (phi[dof] @ B.T), solid.conn[start:start + ne]


def von_mises(eps, mat):
    D = mat["E"] * _dmat(mat["nu"])
    s = eps @ D.T
    sx, sy, sz, tyz, txz, txy = s.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                   + 3 * (tyz ** 2 + txz ** 2 + txy ** 2))


def evaluate(name, x2d, nz, patches, patch_t, refs2d):
    t0 = time.time()
    mask = quarter(x2d)
    solid = build(mask, nz, patches, patch_t)
    K, M = solid.assemble()
    pa, pb = patch_masks()
    out = {"name": name, "dofs": solid.n}
    plate_layers = [i for i, l in enumerate(solid.layers) if l[3] is BRONZE]
    for cls, ref in zip("AB", refs2d):
        vals, modes = solve(solid, K, M, cls)
        macs = []
        for q in range(modes.shape[1]):
            w, ok = midplane_w(solid, modes[:, q])
            r = ref[ok]
            macs.append(float((w[ok] @ r) ** 2 / ((w[ok] @ w[ok]) * (r @ r) + 1e-300)) if vals[q] > 1.0 else 0.0)
        q = int(np.argmax(macs))
        phi, lam = modes[:, q], vals[q]
        # patch charge: eps_xx + eps_yy on the bonded face (or patch layer mid-plane)
        if patches:
            eps, conn = element_fields(solid, phi, 0, (0.0, 0.0, 0.0))
            ex = (np.min(conn % solid.nxn, axis=1)) // 2
            ey = (np.min((conn // solid.nxn) % solid.nyn, axis=1)) // 2
        else:
            eps, conn = element_fields(solid, phi, plate_layers[0], (0.0, 0.0, -1.0))
            ex = (np.min(conn % solid.nxn, axis=1)) // 2
            ey = (np.min((conn // solid.nxn) % solid.nyn, axis=1)) // 2
        trace = eps[:, 0] + eps[:, 1]
        pol = (pa[ex, ey] * 1.0) if cls == "A" else pb[ex, ey]
        Q = float(pol @ trace) * DX * DX
        # tip motion
        it, jt = 2 * QX, 2 * QY
        if cls == "A":
            m = float(node_uz(solid, phi, it, jt, H / 2))
        else:
            d = DX / 2
            f1 = node_uz(solid, phi, it, jt - 1, H / 2)
            f2 = node_uz(solid, phi, it, jt - 2, H / 2)
            m = float(-(8 * f1 - f2) / (6 * d))
        # stress in the plate, element centroids
        vm = np.concatenate([von_mises(element_fields(solid, phi, L, (0.0, 0.0, s))[0], BRONZE)
                             for L in plate_layers for s in (-1.0, 0.0, 1.0)])
        out[cls] = dict(freq_hz=float(np.sqrt(lam) / (2 * np.pi)), mac=macs[q], position=q,
                        Q=Q, tip=m, P=abs(Q * m) / lam,
                        vm_max=float(vm.max()), vm_995=float(np.percentile(vm, 99.5)))
        out[cls]["tip_per_stress"] = abs(m) / out[cls]["vm_995"]
    fa, fb = out["A"]["freq_hz"], out["B"]["freq_hz"]
    out["split_percent"] = 100 * (fb - fa) / (0.5 * (fa + fb))
    out["score"] = out["A"]["P"] * out["B"]["P"]
    out["stress_score"] = out["A"]["tip_per_stress"] * out["B"]["tip_per_stress"]
    out["seconds"] = time.time() - t0
    return out


def designs(extra=()):
    base._init()
    plain = base.design("plain", 0, 0)
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]
    notch = base.design_params(perf["params"])
    trim = json.loads((ROOT / "results/usm_perf2_full/trim.json").read_text())["best"]["params"]
    d = np.load(ROOT / "results/usm_perf2_full/design.npz")
    ours = (d["xbar"] >= 0.5).astype(float) * base.design_params(trim)
    out = {"plain": plain, "notch": notch, "ours": ours, "ours_untrimmed": (d["xbar"] >= 0.5).astype(float)}
    for path in [ROOT / "results/usm_param_baseline/best.npz", *map(Path, extra)]:
        if path.exists():
            out[path.parent.name] = (np.load(path)["xbar"] >= 0.5).astype(float)
    return out


def trim_sweep(a):
    """Re-tune a design's split in 3D: sweep a notch family on top of it.

    ``ours``: the trim notch pair (xc, hw, b) on the untrimmed cut design.
    ``notch``: the baseline's own notch depth b, other dimensions fixed.
    """
    ds = designs()
    perf = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]["params"]
    if a.trim == "ours":
        x0 = ds["ours_untrimmed"]
        grid = [dict(xc=xc, hw=0.08, b=b) for xc in (0.3, 0.7, 0.9) for b in (0.02, 0.04, 0.06)]
        make = lambda pr: x0 * base.design_params(pr)  # noqa: E731
    else:
        grid = [dict(perf, b=b) for b in (0.30, 0.32, 0.34, 0.36, 0.38, 0.40)]
        make = base.design_params
    refs, _ = refs_2d(ds["ours" if a.trim == "ours" else "notch"])
    plain = evaluate("plain", ds["plain"], a.nz, a.patches, a.patch_t, refs_2d(ds["plain"])[0])
    rows = []
    for pr in ([{}] if a.trim == "ours" else []) + grid:
        x = make(pr) if pr else x0
        o = evaluate(str(pr), x, a.nz, a.patches, a.patch_t, refs)
        o["params"] = pr
        o["area_rel"] = o["score"] / plain["score"]
        o["stress_rel"] = o["stress_score"] / plain["stress_score"]
        rows.append(o)
        print(f"{a.trim} {pr}: split {o['split_percent']:+.2f}%  f {o['A']['freq_hz']:.1f}/{o['B']['freq_hz']:.1f}  "
              f"area x{o['area_rel']:.2f}  stress-limited x{o['stress_rel']:.2f}", flush=True)
    tag = f"trim_{a.trim}_nz{a.nz}{'_pzt' if a.patches else ''}"
    (ROOT / "results" / f"usm_3d_{tag}.json").write_text(json.dumps({"plain": plain, "rows": rows}, indent=1))


def refs_2d(x):
    """2D push and drag modes (mid-plane w) on the quarter's node lattice."""
    r, modes = base.evaluate(x, return_modes=True)
    out = []
    for phi in modes:
        w = phi[0::3].reshape(2 * QX + 1, 2 * QY + 1)[:QX + 1, :QY + 1]
        out.append(w)
    return out, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nz", type=int, default=1)
    ap.add_argument("--patches", action="store_true")
    ap.add_argument("--patch-t", type=float, default=0.05, help="patch thickness, model scale (m)")
    ap.add_argument("--designs", nargs="*", default=["plain", "notch", "ours"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--trim", choices=["ours", "notch"], default=None,
                    help="re-tune the split in 3D by sweeping a notch trim")
    ap.add_argument("--extra", nargs="*", default=[], help="more design.npz files (key xbar)")
    a = ap.parse_args()
    if a.trim:
        trim_sweep(a)
        return
    ds = designs(a.extra)
    res = {}
    for name in a.designs:
        refs, r2 = refs_2d(ds[name])
        res[name] = evaluate(name, ds[name], a.nz, a.patches, a.patch_t, refs)
        res[name]["plate_model"] = {"split_percent": r2["split_percent"],
                                    "fA": r2["A"]["freq_hz"], "fB": r2["B"]["freq_hz"]}
        o = res[name]
        print(f"{name:6s} dofs {o['dofs']:7d}  fA {o['A']['freq_hz']:7.2f} fB {o['B']['freq_hz']:7.2f} Hz  "
              f"split {o['split_percent']:+.2f}% (plate model {r2['split_percent']:+.2f}%)  "
              f"MAC {o['A']['mac']:.2f}/{o['B']['mac']:.2f}  {o['seconds']:.0f}s", flush=True)
    if "plain" in res:
        p = res["plain"]
        for name, o in res.items():
            print(f"{name:6s} P_A x{o['A']['P'] / p['A']['P']:.2f}  P_B x{o['B']['P'] / p['B']['P']:.2f}  "
                  f"area x{o['score'] / p['score']:.2f}   tip/stress A x{o['A']['tip_per_stress'] / p['A']['tip_per_stress']:.2f} "
                  f"B x{o['B']['tip_per_stress'] / p['B']['tip_per_stress']:.2f}  "
                  f"stress-limited area x{o['stress_score'] / p['stress_score']:.2f}")
    tag = f"nz{a.nz}{'_pzt' if a.patches else ''}{a.tag}"
    (ROOT / "results" / f"usm_3d_{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
