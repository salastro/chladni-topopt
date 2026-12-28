"""Peak stress of the cut stators on body-fitted 3D meshes with smooth edges.

Rules: results/stress/RULES.md.  A quarter plate is meshed with triangles whose
edges follow the smooth cut outline, extruded into quadratic wedges (layers of
bronze over the PZT patches), and solved for modes A and B with mirror
conditions.  Stress is recovered at the nodes for the same tip motion.

    GMSH=/path/to/gmsh python tools/field6/usm_stress.py <design> [--r 0.019] [--h 0.01] [--rounds 2] [--nz 2]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import usm_metrics as um
import usm_param_baseline as pb
import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree
from skimage.measure import find_contours

t, b = um.t, um.t.base
ROOT, OUT = t.ROOT, t.ROOT / "results" / "stress"
GMSH = os.environ.get("GMSH", "gmsh")
EL, H, LX2, LY2 = 0.02, 0.2, 1.2, 1.0
PATCH_T = 0.05
PA = (0.9, 0.9, 1.2, 1.0)            # quarter footprints on the voxel grid
PBQ = (0.94, 0.6, 1.2, 0.86)
SLITS = [12, 16, 10, 2, 15, 0, 1, 22]
G = 0.002                            # raster for the geometry operations
X = np.arange(-0.1, 1.3 + G / 2, G)
Y = np.arange(-0.1, 1.1 + G / 2, G)
XX, YY = np.meshgrid(X, Y, indexing="ij")
FX, FY = np.minimum(XX, 2.4 - XX), np.minimum(YY, 2.0 - YY)   # folded by symmetry

# -- geometry ------------------------------------------------------------------


def contours(F, level=0.0):
    F = F.copy()
    F[:3] = F[-3:] = abs(F).max()
    F[:, :3] = F[:, -3:] = abs(F).max()
    out = []
    for c in find_contours(F, level):
        p = np.stack([X[0] + G * c[:, 0], Y[0] + G * c[:, 1]], 1)
        if len(p) > 8 and np.allclose(p[0], p[-1]):
            out.append(p[:-1])
    return out


def resample(p, ds, periodic=True):
    q = np.vstack([p, p[:1]]) if periodic else p
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = max(8, int(np.ceil(s[-1] / ds)))
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(u, s, q[:, k]) for k in (0, 1)], 1)


def signed(F, level=0.0):
    """Signed distance to {F = level}, positive where F > level."""
    pts = np.vstack([resample(c, 2e-4) for c in contours(F, level)] or [np.array([[9.0, 9.0]])])
    d = cKDTree(pts).query(np.stack([XX.ravel(), YY.ravel()], 1), workers=8)[0].reshape(XX.shape)
    return np.where(F > level, d, -d)


def rect_sdf(x0, y0, x1, y1):
    """Distance outside a void rectangle (positive outside), on folded coordinates."""
    dx, dy = np.maximum(x0 - FX, FX - x1), np.maximum(y0 - FY, FY - y1)
    return np.where((dx < 0) & (dy < 0), np.maximum(dx, dy), np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)))


def trim_rect(tr, F):
    """Trim pair cut ``b`` deep from the outermost metal along the long side."""
    x0, x1 = 1.2 - tr["xc"] - tr["hw"], 1.2 - tr["xc"] + tr["hw"]
    band = (X > x0) & (X < x1)
    top = 0.0
    j0 = int(np.argmin(abs(Y)))
    if (F[band][:, j0 + 2] < 0).all():         # the edge is already open there
        first = [Y[j0 + np.argmax(col[j0:] > 0)] for col in F[band]]
        top = float(np.median(first))
    return x0, -1.0, x1, top + tr["b"]


def from_voxels(x):
    m = np.asarray(x).reshape(120, 100) >= 0.5
    I = np.clip((FX / EL).astype(int), 0, 119)
    J = np.clip((FY / EL).astype(int), 0, 99)
    return ndimage.gaussian_filter(m[I, J].astype(float), EL / G) - 0.5


def geometry(name, r):
    """Metal signed distance of one design, voids rounded with cutter radius r."""
    b._init()
    big = np.full(XX.shape, 1.0)
    F, rects, trim = big, [], None
    if name.startswith("notch"):
        p = json.loads((ROOT / "results/usm_slot_baseline/perf.json").read_text())["best"]["params"]
        rects = [(1.2 - p["xc"] - p["hw"], -1, 1.2 - p["xc"] + p["hw"], um.NOTCH_B), (-1, 1 - p["h"], p["L"], 1.0)]
        rects[1] = (-1, 1 - p["h"], p["L"], 1.1)
    elif name == "slits":
        for xs, n in zip(pb.XS_L, SLITS[:len(pb.XS_L)]):
            if n:
                rects.append((xs - pb.HALF_W, -1, xs + pb.HALF_W, n * EL))
        for ys, n in zip(pb.YS_S, SLITS[len(pb.XS_L):]):
            if n:
                rects.append((-1, ys - pb.HALF_W, n * EL, ys + pb.HALF_W))
    elif name == "ls":
        phi = np.load(ROOT / "results/usm_perf2_full/design.npz")["phi"].reshape(121, 101)
        sx, sy = np.arange(121) * EL, np.arange(101) * EL
        F = RectBivariateSpline(sx, sy, phi, s=0).ev(np.clip(FX, 0, 2.4), np.clip(FY, 0, 2.0))
        trim = um.TRIM_OURS
    elif name in ("ls_thick", "simp_thick", "ls7x6_thick"):
        f, tr = {"ls_thick": ("simp_ls_bare", dict(xc=0.7, hw=0.08, b=0.06)),
                 "simp_thick": ("simp_simp_fixed_bare_f160", dict(xc=0.3, hw=0.04, b=0.04)),
                 "ls7x6_thick": ("simp_next_ls_free_7x6", dict(xc=0.9, hw=0.08, b=0.08))}[name]
        F, trim = from_voxels(np.load(um.OUT / f"{f}_thicken.npz")["xbar"]), tr
    elif name not in ("plain", "slits_round"):
        raise SystemExit(name)
    if name == "plain":
        return big
    if F is not big:
        F = signed(F)
    if trim:
        rects = [trim_rect(trim, F)]
    def capsule(ax, c, end, rad):              # a slot from an edge with a fully round end
        return np.hypot(np.maximum((FX if ax else FY) - (end - rad), 0), (FY if ax else FX) - c) - rad

    if name.startswith("notch_round"):         # fully round ends; notch_roundN: N elements deeper
        deeper = float(name[11:] or 0) * EL
        F = np.minimum(capsule(0, 1.2 - p["xc"], um.NOTCH_B + deeper, p["hw"]), capsule(1, 1.0, p["L"], p["h"]))
        rects = []
    if name == "slits_round":                  # as evaluated: the slit at 0.45 m is one element wide; use --r 0.009
        for k, (c, n) in enumerate(zip([*pb.XS_L, *pb.YS_S], SLITS)):
            if n:
                F = np.minimum(F, capsule(int(k >= len(pb.XS_L)), c, n * EL, EL / 2 if c == 0.45 else EL))
    for q in rects:
        F = np.minimum(F, rect_sdf(*q))
    F = signed(F)
    F = signed(F, -r) - r                      # opening of the voids by a disk of radius r
    inside = (XX > -1e-6) & (YY > -1e-6) & (XX < LX2 + 1e-6) & (YY < LY2 + 1e-6)
    lab, n = ndimage.label((F > 0) & inside)
    tip = lab[int(np.argmin(abs(X - LX2))), int(np.argmin(abs(Y - LY2)))]
    loose = (lab > 0) & (lab != tip)
    if loose.any():
        print("detached metal dropped, area share %.4f" % (loose.sum() / inside.sum()), flush=True)
        F = signed(np.where(ndimage.binary_dilation(loose, iterations=2) & (F > -G), -G, F))
    return F


# -- mesh ----------------------------------------------------------------------


def size_at(p, dist, h, hot, grow=0.25, hmax=0.05):
    s = np.minimum(hmax, h + grow * np.maximum(dist, 0))
    for (x, y, rad, hh) in hot:
        d = np.maximum(np.hypot(p[..., 0] - x, p[..., 1] - y) - rad, 0)
        s = np.minimum(s, hh + grow * d)
    return s


def mesh(F, h, hot, work: Path):
    loops = [ndimage.gaussian_filter1d(resample(c, 0.001), 2.0, axis=0, mode="wrap") for c in contours(F)]
    dense = []
    for c in loops:                             # dense, smooth outline for projection
        u = np.linspace(0, len(c), 20 * len(c), endpoint=False)
        dense.append(np.stack([ndimage.map_coordinates(c[:, k], [u], order=3, mode="grid-wrap") for k in (0, 1)], 1))
    lines, np_, nl, holes = ['SetFactory("OpenCASCADE");'], 100, 100, []
    lines.append(f"Rectangle(1) = {{0,0,0,{LX2},{LY2}}};")
    for q, d in enumerate(dense):
        if (d[:, 0].min() > LX2) or (d[:, 1].min() > LY2) or d[:, 0].max() < 0 or d[:, 1].max() < 0:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]
        w = np.r_[0, np.cumsum(np.diff(s) / size_at(d[1:], 0 * d[1:, 0], h, hot))]
        n = max(8, int(np.ceil(w[-1])))
        k = np.unique(np.searchsorted(w, np.linspace(0, w[-1], n, endpoint=False)))
        p = d[k]
        for i, (x, y) in enumerate(p):
            lines.append(f"Point({np_ + i}) = {{{x:.9f},{y:.9f},0}};")
        for i in range(len(p)):
            lines.append(f"Line({nl + i}) = {{{np_ + i},{np_ + (i + 1) % len(p)}}};")
        lines.append(f"Curve Loop({nl}) = {{{nl}:{nl + len(p) - 1}}}; Plane Surface({nl}) = {{{nl}}};")
        holes.append(nl)
        np_ += len(p)
        nl += len(p)
    if holes:
        lines.append(f"plate() = BooleanDifference{{ Surface{{1}}; Delete; }}{{ Surface{{{','.join(map(str, holes))}}}; Delete; }};")
    else:
        lines.append("plate() = {1};")
    for k, (x0, y0, x1, y1) in enumerate((PA, PBQ)):
        lines.append(f"pp{k} = newreg; Rectangle(pp{k}) = {{{x0},{y0},0,{x1 - x0},{y1 - y0}}};")
    lines.append("f() = BooleanFragments{ Surface{plate()}; Delete; }{ Surface{pp0,pp1}; Delete; };")
    gx, gy = X[(X > -0.03) & (X < 1.23)], Y[(Y > -0.03) & (Y < 1.03)]
    P = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1)
    D = F[np.ix_((X > -0.03) & (X < 1.23), (Y > -0.03) & (Y < 1.03))]
    S = size_at(P, D, h, hot)
    (work / "size.dat").write_text(f"{gx[0]} {gy[0]} -1\n{G} {G} 2\n{len(gx)} {len(gy)} 2\n"
                                   + "\n".join(" ".join(f"{v:.6g} {v:.6g}" for v in row) for row in S) + "\n")
    lines += ["Field[1] = Structured;", f'Field[1].FileName = "{work / "size.dat"}";', "Field[1].TextFormat = 1;",
              "Background Field = 1;", "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.MeshSizeFromPoints = 0;",
              "Mesh.MeshSizeFromCurvature = 0;", "Mesh.MshFileVersion = 2.2;", "Mesh.Algorithm = 6;",
              "Mesh.SaveAll = 1;"]
    (work / "m.geo").write_text("\n".join(lines))
    run = subprocess.run([GMSH, "-2", "-nopopup", str(work / "m.geo"), "-o", str(work / "m.msh")],
                         capture_output=True, text=True)
    if run.returncode or not (work / "m.msh").exists():
        raise RuntimeError(run.stdout[-1500:] + run.stderr[-1500:])
    L = (work / "m.msh").read_text().split("\n")
    i = L.index("$Nodes")
    n = int(L[i + 1])
    N = np.array([l.split() for l in L[i + 2:i + 2 + n]], float)
    ids = np.zeros(int(N[:, 0].max()) + 1, int)
    ids[N[:, 0].astype(int)] = np.arange(n)
    i = L.index("$Elements")
    T = np.array([l.split()[-3:] for l in L[i + 2:i + 2 + int(L[i + 1])] if l.split()[1] == "2"], int)
    T = ids[T]
    used, inv = np.unique(T, return_inverse=True)
    p, T = N[used, 1:3], inv.reshape(-1, 3)
    # merge coincident nodes, orient, second order
    key = np.round(p / 1e-8).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p, T = p[first], inv.ravel()[T]
    a = np.cross(np.c_[p[T[:, 1]] - p[T[:, 0]], np.zeros(len(T))], np.c_[p[T[:, 2]] - p[T[:, 0]], np.zeros(len(T))])[:, 2]
    T[a < 0] = T[a < 0][:, [0, 2, 1]]
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    ue, einv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    einv = einv.ravel()
    mid = 0.5 * (p[ue[:, 0]] + p[ue[:, 1]])
    side = lambda q: (abs(q[:, 0]) < 1e-9) | (abs(q[:, 1]) < 1e-9) | (abs(q[:, 0] - LX2) < 1e-9) | (abs(q[:, 1] - LY2) < 1e-9)  # noqa: E731
    cutedge = (cnt == 1) & ~side(mid)
    wall = np.zeros(len(p) + len(ue), bool)
    if dense and cutedge.any():
        tree = cKDTree(np.vstack(dense))
        vert = np.unique(ue[cutedge])
        free = vert[~side(p[vert])]
        p[free] = tree.data[tree.query(p[free])[1]]
        mid = 0.5 * (p[ue[:, 0]] + p[ue[:, 1]])
        mid[cutedge] = tree.data[tree.query(mid[cutedge])[1]]
        wall[vert] = True
        wall[len(p) + np.flatnonzero(cutedge)] = True
    ne = len(T)
    T6 = np.c_[T, len(p) + einv[:ne], len(p) + einv[ne:2 * ne], len(p) + einv[2 * ne:]]
    P2 = np.vstack([p, mid])
    for _ in range(4):                          # straighten the few curved edges that fold an element
        bad = np.zeros(ne, bool)
        for xi, eta in [q[:2] for q in QP] + [(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)]:
            bad |= grads(P2, T6, xi, eta)[2] <= 0
        if not bad.any():
            break
        k = np.unique(T6[bad][:, 3:]) - len(p)
        P2[len(p) + k] = 0.5 * (p[ue[k, 0]] + p[ue[k, 1]])
        print(f"straightened the edges of {bad.sum()} folded elements", flush=True)
    return P2, T6, wall


# -- finite elements -------------------------------------------------------------


def tri6(xi, eta):
    l0 = 1 - xi - eta
    N = np.array([l0 * (2 * l0 - 1), xi * (2 * xi - 1), eta * (2 * eta - 1), 4 * l0 * xi, 4 * xi * eta, 4 * eta * l0])
    dx = np.array([1 - 4 * l0, 4 * xi - 1, 0, 4 * (l0 - xi), 4 * eta, -4 * eta])
    dy = np.array([1 - 4 * l0, 0, 4 * eta - 1, -4 * xi, 4 * xi, 4 * (l0 - eta)])
    return N, np.stack([dx, dy])


def grads(p, T, xi, eta):
    N, dN = tri6(xi, eta)
    J = np.einsum("da,eak->edk", dN, p[T])
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    inv = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], -1), np.stack([-J[:, 1, 0], J[:, 0, 0]], -1)], 1) / det[:, None, None]
    return N, np.einsum("edk,ka->eda", inv, dN), det


QP = [(1 / 3, 1 / 3, 0.225)] + [(a, c, w) for q, w in ((0.059715871789770, 0.132394152788506), (0.797426985353087, 0.125939180544827))
      for a, c in ((q, (1 - q) / 2), ((1 - q) / 2, q), ((1 - q) / 2, (1 - q) / 2))]


def mats2d(p, T, n):
    m = {k: np.zeros((len(T), 6, 6)) for k in ("00", "xx", "yy", "xy", "x0", "y0")}
    for xi, eta, w in QP:
        N, g, det = grads(p, T, xi, eta)
        if det.min() <= 0:
            raise RuntimeError(f"{(det <= 0).sum()} inverted elements")
        wt = (0.5 * w * det)[:, None, None]
        m["00"] += wt * np.outer(N, N)[None]
        for k, i, j in (("xx", 0, 0), ("yy", 1, 1), ("xy", 0, 1)):
            m[k] += wt * g[:, i, :, None] * g[:, j, None, :]
        for k, i in (("x0", 0), ("y0", 1)):
            m[k] += wt * g[:, i, :, None] * N[None, None, :]
    r, c = np.repeat(T, 6, 1).ravel(), np.tile(T, (1, 6)).ravel()
    return {k: sp.csr_matrix((v.ravel(), (r, c)), shape=(n, n)) for k, v in m.items()}


def mats1d(zs, lays, nz):
    g, w = np.polynomial.legendre.leggauss(3)
    M, S, D = np.zeros((nz, nz)), np.zeros((nz, nz)), np.zeros((nz, nz))   # NN, N'N', N'N
    for k in lays:
        h = zs[2 * k + 2] - zs[2 * k]
        i = np.ix_(range(2 * k, 2 * k + 3), range(2 * k, 2 * k + 3))
        for s, ws in zip(g, w):
            N, dN = t._n1(s), t._d1(s) * 2 / h
            M[i] += ws * h / 2 * np.outer(N, N)
            S[i] += ws * h / 2 * np.outer(dN, dN)
            D[i] += ws * h / 2 * np.outer(dN, N)
    return M, S, D


def region(m2, m1, mat):
    lam = mat["E"] * mat["nu"] / ((1 + mat["nu"]) * (1 - 2 * mat["nu"]))
    mu = mat["E"] / (2 * (1 + mat["nu"]))
    M, S, D = m1
    k = lambda a, c: sp.kron(a, c, format="csr")  # noqa: E731
    zz = k(m2["00"], S)
    xx, yy, xy = k(m2["xx"], M), k(m2["yy"], M), k(m2["xy"], M)
    lap = xx + yy + zz
    # P[a][b] = int d_a N_i d_b N_j
    xz, yz = k(m2["x0"], D.T), k(m2["y0"], D.T)
    P = [[xx, xy, xz], [xy.T, yy, yz], [xz.T, yz.T, zz]]
    B = [[lam * P[i][j] + mu * P[j][i] + (mu * lap if i == j else 0) for j in range(3)] for i in range(3)]
    mm = mat["rho"] * k(m2["00"], M)
    return sp.bmat(B, format="csr"), sp.block_diag([mm] * 3, format="csr")


def solve(p, T, nzp, near_hz):
    from scipy.sparse.linalg import LinearOperator, eigsh
    c = p[T[:, :3]].mean(1)
    inr = lambda q: (c[:, 0] > q[0]) & (c[:, 1] > q[1]) & (c[:, 0] < q[2]) & (c[:, 1] < q[3])  # noqa: E731
    ta, tb = inr(PA), inr(PBQ)
    zs = np.r_[np.linspace(-PATCH_T, 0, 3)[:2], np.linspace(0, H, 2 * nzp + 1)]
    nz, n = len(zs), len(p)
    K1, M1 = region(mats2d(p, T, n), mats1d(zs, range(1, nzp + 1), nz), t.BRONZE)
    K2, M2 = region(mats2d(p, T[ta | tb], n), mats1d(zs, [0], nz), t.PZT)
    K, M = K1 + K2, M1 + M2
    del K1, K2, M1, M2
    nn = n * nz
    x, y = np.repeat(p[:, 0], nz), np.repeat(p[:, 1], nz)
    live = K.diagonal() > 0
    out = {}
    for cls in "AB":
        fix = ~live
        fix[:nn] |= abs(x - LX2) < 1e-9
        if cls == "A":
            fix[nn:2 * nn] |= abs(y - LY2) < 1e-9
        else:
            fix[:nn] |= abs(y - LY2) < 1e-9
            fix[2 * nn:] |= abs(y - LY2) < 1e-9
        fr = np.flatnonzero(~fix)
        # interleave the dofs by node: better fill for the factorisation is left to METIS
        Kf, Mf = K[fr][:, fr].tocsc(), M[fr][:, fr].tocsc()
        sig = (2 * np.pi * 60.0) ** 2 * -1
        fac = t.default_factorizer().factorize((Kf - sig * Mf).tocsc(), definite=True)
        op = LinearOperator(Kf.shape, matvec=lambda v: fac.solve(v), dtype=float)
        val, vec = eigsh(Kf, 10, Mf, sigma=sig, which="LM", OPinv=op)
        o = np.argsort(val)
        u = np.zeros((3 * nn, len(o)))
        u[fr] = vec[:, o]
        out[cls] = val[o], u
        del fac, Kf, Mf
    return out, zs, ta, tb


def mode_pick(name, p, T, zs, vals, U, ref):
    """Mode with the largest MAC against the voxel design's plate-model mode."""
    nz, nn = len(zs), len(p) * len(zs)
    km = 2 + (nz - 3) // 2                     # mid-plane level
    spl = RectBivariateSpline(np.arange(61) * EL, np.arange(51) * EL, ref, kx=1, ky=1)
    r = spl.ev(p[:, 0], p[:, 1])
    area = np.zeros(len(p))
    d = 0.5 * abs(np.cross(np.c_[p[T[:, 1]] - p[T[:, 0]], 0 * T[:, 0]], np.c_[p[T[:, 2]] - p[T[:, 0]], 0 * T[:, 0]])[:, 2])
    np.add.at(area, T[:, 3:].ravel(), np.repeat(d / 3, 3))
    macs = []
    for q in range(U.shape[1]):
        w = U[2 * nn + km::nz, q][:len(p)]
        macs.append((area * w @ r) ** 2 / ((area * w @ w) * (area * r @ r)) if vals[q] > 1 else 0)
    return int(np.argmax(macs)), max(macs), km


def stress_field(p, T, zs, u, nzp):
    """Von Mises stress at every plate node, averaged over elements, and the largest unaveraged jump."""
    nz, n = len(zs), len(p)
    W = u.reshape(3, n, nz)
    lam = t.BRONZE["E"] * 0.3 / (1.3 * 0.4)
    mu = t.BRONZE["E"] / 2.6
    loc = [(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)]
    acc, cnt = np.zeros((6, n, nz)), np.zeros((n, nz))
    hi = np.zeros((n, nz))
    dz = np.zeros((3, n, nz))
    dc = np.zeros(nz)
    for k in range(1, nzp + 1):
        h = zs[2 * k + 2] - zs[2 * k]
        for a, s in enumerate((-1, 0, 1)):
            dz[:, :, 2 * k + a] += np.einsum("cni,i->cn", W[:, :, 2 * k:2 * k + 3], t._d1(s) * 2 / h)
            dc[2 * k + a] += 1
    dz[:, :, 2:] /= dc[2:]
    for a, (xi, eta) in enumerate(loc):
        _, g, _ = grads(p, T, xi, eta)
        gu = np.einsum("eda,ceaz->cdez", g, W[:, T][:, :, :, 2:])      # d u_c / d x_d
        gz = dz[:, T[:, a], 2:]
        ex, ey, ez = gu[0, 0], gu[1, 1], gz[2]
        tr = lam * (ex + ey + ez)
        S = np.stack([tr + 2 * mu * ex, tr + 2 * mu * ey, tr + 2 * mu * ez,
                      mu * (gz[1] + gu[2, 1]), mu * (gz[0] + gu[2, 0]), mu * (gu[0, 1] + gu[1, 0])])
        np.maximum.at(hi, (T[:, a], slice(2, None)), vm(S))
        for c in range(6):
            np.add.at(acc[c], (T[:, a], slice(2, None)), S[c])
        np.add.at(cnt, (T[:, a], slice(2, None)), 1)
    acc /= np.maximum(cnt, 1)
    return acc, vm(acc), hi


def vm(S):
    sx, sy, sz, a, c, d = S
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (a * a + c * c + d * d))


def away_from_bonds(p, zs, dist=0.04):
    """Nodes to count: all but those within 0.2 mm of a patch edge on the bonded face."""
    ok = np.ones((len(p), len(zs)), bool)
    for x0, y0, x1, y1 in (PA, PBQ):
        dx, dy = np.maximum(x0 - p[:, 0], p[:, 0] - x1), np.maximum(y0 - p[:, 1], p[:, 1] - y1)
        out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        # sides on the mirror lines are not patch edges
        ins = np.minimum(p[:, 0] - x0, p[:, 1] - y0)
        if y1 < LY2:
            ins = np.minimum(ins, y1 - p[:, 1])
        d = np.where(out > 0, out, np.maximum(ins, 0))
        ok &= ~((d[:, None] < dist) & (zs[None] < dist))
    ok[:, :2] = False
    return ok


def analyse(name, r=0.019, h=0.01, rounds=2, nzp=2):
    t0 = time.time()
    F = geometry(name, r)
    work = OUT / "mesh" / f"{name}_{r}_{h}_{nzp}"
    work.mkdir(parents=True, exist_ok=True)
    refs, _ = t.refs_2d(voxel_design(name))
    hot, rows = [], []
    for rd in range(rounds + 1):
        p, T, wall = mesh(F, h, hot, work)
        sol, zs, ta, tb = solve(p, T, nzp, 160)
        row = {"round": rd, "nodes2d": len(p), "dofs": 3 * len(p) * len(zs), "metal": None}
        nz, nn = len(zs), len(p) * len(zs)
        tip = int(np.argmin(np.hypot(p[:, 0] - LX2, p[:, 1] - LY2)))
        newhot, fields = [], {}
        ok = away_from_bonds(p, zs)
        for cls, ref in zip("AB", refs):
            vals, U = sol[cls]
            q, mac, km = mode_pick(name, p, T, zs, vals, U, ref)
            u, lam = U[:, q], vals[q]
            W = u.reshape(3, len(p), nz)
            tri = T[ta] if cls == "A" else T[tb]
            Q = 0.0
            for xi, eta, w in QP:
                _, g, det = grads(p, tri, xi, eta)
                Q += float(np.sum(0.5 * w * det * (np.einsum("ea,ea->e", g[:, 0], W[0][tri][:, :, 1])
                                                   + np.einsum("ea,ea->e", g[:, 1], W[1][tri][:, :, 1]))))
            if cls == "A":
                m = W[2, tip, km]
            else:
                e, a = np.argwhere(T == tip)[0]
                _, g, _ = grads(p, T[e:e + 1], *[(0, 0), (1, 0), (0, 1)][a])
                m = float(g[0, 1] @ W[2][T[e]][:, km])
            S, s, hi = stress_field(p, T, zs, u / m, nzp)
            fields[cls] = S
            row[cls] = {"freq_hz": float(np.sqrt(lam) / 2 / np.pi), "mac": float(mac), "P": abs(Q * m) / lam}
            for lab, sel in (("all", ok), ("wall", ok & wall[:, None])):
                sm = np.where(sel, s, 0)
                i, k = np.unravel_index(np.argmax(sm), sm.shape)
                row[cls][lab] = {"peak": float(sm[i, k]), "unaveraged": float(np.where(sel, hi, 0)[i, k]),
                                 "at": [round(float(p[i, 0]), 4), round(float(p[i, 1]), 4), round(float(zs[k]), 3)]}
            # refine around the five highest separate peaks
            top = np.where(ok, s, 0).max(1)
            for i in np.argsort(-top)[:4000]:
                if sum(1 for q_ in newhot if q_[4] == cls) >= 5:
                    break
                if all(np.hypot(*(p[i] - np.array(q_[:2]))) > 0.04 for q_ in newhot):
                    newhot.append((p[i, 0], p[i, 1], 0.012, h / 2 ** (rd + 1), cls))
        fa, fb = row["A"]["freq_hz"], row["B"]["freq_hz"]
        row["split_percent"] = 200 * (fb - fa) / (fa + fb)
        row["seconds"] = time.time() - t0
        rows.append(row)
        for q_ in newhot:
            hot = [z for z in hot if np.hypot(z[0] - q_[0], z[1] - q_[1]) > 0.004] + [q_[:4]]
        print(f"{name} r{r} h{h} nz{nzp} round {rd}: dofs {row['dofs']} split {row['split_percent']:+.2f} " + "  ".join(
            f"{c}: f {row[c]['freq_hz']:.1f} mac {row[c]['mac']:.2f} P {row[c]['P']:.3e} peak {row[c]['all']['peak']:.4e}"
            f" ({row[c]['all']['unaveraged'] / row[c]['all']['peak']:.2f}) at {row[c]['all']['at']}"
            for c in "AB") + f"  {row['seconds']:.0f}s", flush=True)
    np.savez_compressed(work / "last.npz", p=p, T=T, wall=wall, zs=zs, ok=ok,
                        SA=np.where(ok, vm(fields["A"]), 0).max(1), SB=np.where(ok, vm(fields["B"]), 0).max(1))
    out = {"name": name, "r": r, "h": h, "nz_plate": nzp, "rounds": rows}
    (OUT / f"{name}_r{r}_h{h}_nz{nzp}_rd{rounds}.json").write_text(json.dumps(out, indent=1))
    return out


def voxel_design(name):
    ds = um.load_designs()
    if name == "plain" or name.startswith("notch"):
        return ds[name.split("_")[0]]
    if name == "ls":
        return ds["ours"]
    if name.startswith("slits"):
        return um.slit_design(SLITS)
    f = {"ls_thick": "simp_ls_bare", "simp_thick": "simp_simp_fixed_bare_f160", "ls7x6_thick": "simp_next_ls_free_7x6"}[name]
    return np.load(um.OUT / f"{f}_thicken.npz")["xbar"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="+")
    a.add_argument("--r", type=float, default=0.019)
    a.add_argument("--h", type=float, default=0.01)
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--nz", type=int, default=2)
    a = a.parse_args()
    for n in a.names:
        analyse(n, a.r, a.h, a.rounds, a.nz)
