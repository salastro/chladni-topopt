from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(skel: np.ndarray) -> list[np.ndarray]:
    pts = {tuple(p) for p in np.argwhere(skel)}

    def nbrs(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in NEIGHBOURS if (p[0] + dy, p[1] + dx) in pts]

    degree = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p, d in degree.items() if d != 2}
    seen_edges: set[frozenset] = set()
    lines = []
    for start in sorted(nodes):
        for first in nbrs(start):
            if frozenset((start, first)) in seen_edges:
                continue
            path = [start, first]
            seen_edges.add(frozenset((start, first)))
            prev, cur = start, first
            while cur not in nodes:
                nxt = [q for q in nbrs(cur) if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                seen_edges.add(frozenset((prev, cur)))
                path.append(cur)
            lines.append(np.array(path, dtype=float))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=float, default=1.5, help="metres spanned by the strokes' bounding box in x")
    ap.add_argument("--center", type=float, nargs=2, default=[1.2, 1.0], help="plate coordinates of the box centre")
    ap.add_argument("--min-area", type=int, default=60, help="drop dark specks smaller than this many pixels")
    ap.add_argument("--min-length", type=float, default=6.0, help="drop skeleton branches shorter than this many pixels")
    ap.add_argument("--tol", type=float, default=1.5, help="polyline simplification tolerance, pixels")
    ap.add_argument("--debug", type=Path, default=None)
    a = ap.parse_args()

    grey = np.asarray(Image.open(a.image).convert("L"), dtype=float)
    ink = grey < threshold_otsu(grey)
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    area = ndi.sum(ink, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(area >= a.min_area))
    skel = skeletonize(keep)
    lines = [ln for ln in trace_skeleton(skel) if np.sum(np.linalg.norm(np.diff(ln, axis=0), axis=1)) >= a.min_length]
    lines = [approximate_polygon(ln, a.tol) for ln in lines]

    ys, xs = np.nonzero(keep)
    scale = a.width / (xs.max() - xs.min())
    cx, cy = 0.5 * (xs.max() + xs.min()), 0.5 * (ys.max() + ys.min())
    curves = [
        np.column_stack([a.center[0] + (ln[:, 1] - cx) * scale, a.center[1] - (ln[:, 0] - cy) * scale]).tolist()
        for ln in lines
    ]
    a.out.write_text(json.dumps({"curves": curves, "scale_m_per_px": scale, "image": str(a.image)}))
    print(f"{len(curves)} curves, {sum(len(c) for c in curves)} points; scale {scale * 1000:.2f} mm/px; "
          f"box {(xs.max() - xs.min()) * scale:.2f} x {(ys.max() - ys.min()) * scale:.2f} m")

    if a.debug:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].imshow(grey, cmap="gray"); ax[0].imshow(np.ma.masked_where(~skel, skel), cmap="autumn", alpha=1.0)
        ax[0].set_title("photo + skeleton (red)"); ax[0].axis("off")
        for c in curves:
            c = np.array(c); ax[1].plot(c[:, 0], c[:, 1], "-o", ms=2)
        ax[1].set_aspect("equal"); ax[1].set_xlim(0, 2.4); ax[1].set_ylim(0, 2.0); ax[1].set_title("target curves on the 2.4 x 2.0 m plate")
        fig.tight_layout(); fig.savefig(a.debug, dpi=110)


if __name__ == "__main__":
    main()
