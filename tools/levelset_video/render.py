"""Render a recorded run as a video: Phi in 3-D (left) and the plate bent by its mode (right).

    LETTER=d python tools/levelset_video/render.py         # after record.py

Each iteration lasts SUB / FPS seconds, blended between iterations, so the
reinitialisation of Phi every five steps morphs instead of jumping. Writes
results/levelset_video/{d,s,u}_levelset.mp4 (needs ffmpeg).
"""
import sys, subprocess
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import contourpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
ROOT = Path(__file__).resolve().parents[2]   # the repository
HERE = ROOT / "results/levelset_video"   # where record.py wrote its data
import os
LETTER = os.environ.get("LETTER", "d")
TAG = "" if LETTER == "d" else "_" + LETTER
NAME = {"d": "D", "s_norm": "S", "u_paper": "U"}[LETTER]
sys.path.insert(0, str(ROOT))
from chladni_topopt.io import load_design

F = dict(np.load(HERE / f"frames{TAG}.npz"))  # into memory: workers must not share the zip handle
D = load_design(HERE / f"run{TAG}/design.npz")
lx, ly, nx, ny = float(D["lx"]), float(D["ly"]), int(D["nx"]), int(D["ny"])
loops = list(D["loops"])
curves = list(D["curves"])
X, Y = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1), indexing="ij")
n = len(F["phi"])
# A mode and its negative are the same mode: keep the sign consistent from frame to frame.
for k in range(1, n):
    if F["w"][k] @ F["w"][k - 1] < 0:
        F["w"][k] = -F["w"][k]
# Each iteration lasts SUB / FPS = 0.2 s: SUB frames blended linearly towards the
# next iteration, played at FPS. Reinitialisation (every 5 iterations) reshapes
# Phi at once, and the blend turns that into a morph instead of a jump.
FPS, SUB = 20, 4
idx = [(i, t / SUB) for i in range(n - 1) for t in range(SUB)]
idx += [(n - 1, 0.0)] * (2 * FPS)                    # hold the end for 2 s
PHI_LIM = float(np.percentile(np.abs(F["phi"]), 99))
CMAP_PHI = colors.LinearSegmentedColormap.from_list("phi", ["#1b9e77", "#ffffff", "#e6a100"])
CMAP_W = plt.get_cmap("RdBu_r")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "font.size": 11})

def zero_lines(f):
    """Zero contour of a nodal field as a list of (n, 2) point arrays (NaN = masked)."""
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(f), line_type="Separate")
    return [ln for ln in gen.lines(0.0) if len(ln) > 1]


def blend(key, i, t):
    """Field ``key`` a fraction ``t`` of the way from iteration ``i`` to ``i + 1``."""
    a = F[key][i]
    return a if t == 0 else (1 - t) * a + t * F[key][i + 1]


def frame(args):
    k, (i, t) = args
    phi = blend("phi", i, t).reshape(nx + 1, ny + 1)
    xbar = blend("xbar", i, t).reshape(nx, ny)
    w = blend("w", i, t).reshape(nx + 1, ny + 1)
    # Scale by the largest displacement on the plate, not inside a hole.
    node_solid = np.zeros((nx + 1, ny + 1)); cnt = np.zeros_like(node_solid)
    for di in (0, 1):
        for dj in (0, 1):
            node_solid[di:di + nx, dj:dj + ny] += xbar; cnt[di:di + nx, dj:dj + ny] += 1
    node_solid = node_solid / cnt > 0.5
    w = w / np.abs(w[node_solid]).max()
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("white")

    # Left: the level-set function, with the zero plane and its zero contour (the plate's edge).
    a = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    # Normalised like the mode: Phi / max|Phi| in each frame (the zero contour is unchanged).
    lim = 1.1
    z = phi / np.abs(phi).max()
    a.plot_surface(X, Y, np.zeros_like(z), color="#444444", alpha=0.15, linewidth=0)
    a.plot_surface(X, Y, z, facecolors=CMAP_PHI((z / lim + 1) / 2), rstride=1, cstride=1,
                   linewidth=0, antialiased=False, shade=False, alpha=0.95)
    a.set_zticks([-1, 0, 1])
    for ln in zero_lines(phi):
        a.plot(ln[:, 0], ln[:, 1], 0.0, color="k", lw=1.6, zorder=20)
    a.set_zlim(-lim, lim)
    a.set_title(r"level-set function $\Phi$ (material where $\Phi>0$)")
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_zlabel(r"normalised $\Phi$")
    a.view_init(elev=32, azim=-58)
    a.set_box_aspect((lx, ly, 1.3))

    # Right: the plate (holes removed), bent by its target mode and coloured by it.
    b = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    solid = xbar > 0.5
    fc = CMAP_W((w[:-1, :-1] + w[1:, 1:]) / 4 + 0.5)
    fc[~solid, 3] = 0.0
    b.plot_surface(X, Y, 0.3 * w, facecolors=fc, rstride=1, cstride=1, linewidth=0,
                   antialiased=False, shade=False)
    # The nodal line is where w = 0, so it lies on the bent plate at height 0.
    for ln in zero_lines(np.where(node_solid, w, np.nan)):
        b.plot(ln[:, 0], ln[:, 1], 0.0, color="k", lw=1.8, zorder=20)
    for lp in [np.vstack([c, c[:1]]) for c in loops] + [np.asarray(c) for c in curves]:
        b.plot(lp[:, 0], lp[:, 1], 0.0, color="#7b2cbf", lw=1.4, ls="--", zorder=10)
    b.set_zlim(-0.35, 0.35)
    b.set_title(f"plate (holes removed) bent by its mode, {F['freq'][i]:.0f} Hz\nnodal line black, target dashed")
    b.set_xlabel("x (m)"); b.set_ylabel("y (m)"); b.set_zticks([])
    b.view_init(elev=32, azim=-58)
    b.set_box_aspect((lx, ly, 1.2))

    fig.suptitle(f"Boundary design of the {NAME} (quick mesh)   iteration {i + 1} / {n}   objective {F['obj'][i]:.3f}")
    fig.savefig(HERE / f"frames{TAG}/f{k:04d}.png", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    (HERE / f"frames{TAG}").mkdir(exist_ok=True)
    with Pool(10) as p:
        p.map(frame, list(enumerate(idx)), chunksize=4)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(HERE / f"frames{TAG}/f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(HERE / f"{NAME.lower()}_levelset.mp4")], check=True)
    print("frames", len(idx), "->", HERE / f"{NAME.lower()}_levelset.mp4")
