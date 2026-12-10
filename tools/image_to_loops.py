from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import approximate_polygon, find_contours


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=float, default=1.9, help="metres spanned by the ink's bounding box in x")
    ap.add_argument("--center", type=float, nargs=2, default=[1.2, 1.0])
    ap.add_argument("--min-area", type=int, default=60, help="drop dark specks smaller than this many pixels")
    ap.add_argument("--smooth", type=float, default=1.0, help="Gaussian sigma (pixels) before contouring")
    ap.add_argument("--tol", type=float, default=0.8, help="polyline simplification tolerance, pixels")
    ap.add_argument("--debug", type=Path, default=None)
    a = ap.parse_args()

    grey = np.asarray(Image.open(a.image).convert("L"), dtype=float)
    ink = grey < threshold_otsu(grey)
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    area = ndi.sum(ink, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(area >= a.min_area))
    field = gaussian(keep.astype(float), a.smooth)
    contours = [c for c in find_contours(field, 0.5) if np.allclose(c[0], c[-1]) and len(c) > 8]
    contours = [approximate_polygon(c, a.tol) for c in contours]

    ys, xs = np.nonzero(keep)
    scale = a.width / (xs.max() - xs.min())
    cx, cy = 0.5 * (xs.max() + xs.min()), 0.5 * (ys.max() + ys.min())
    loops = [
        np.column_stack([a.center[0] + (c[:, 1] - cx) * scale, a.center[1] - (c[:, 0] - cy) * scale]).tolist()
        for c in contours
    ]
    a.out.write_text(json.dumps({"loops": loops, "scale_m_per_px": scale, "image": str(a.image)}))
    print(f"{len(loops)} loops, {sum(len(c) for c in loops)} points; scale {scale * 1000:.2f} mm/px; "
          f"box {(xs.max() - xs.min()) * scale:.2f} x {(ys.max() - ys.min()) * scale:.2f} m")

    if a.debug:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        for c in loops:
            c = np.array(c); ax.plot(c[:, 0], c[:, 1], "-", lw=1.5)
        ax.set_aspect("equal"); ax.set_xlim(0, 2.4); ax.set_ylim(0, 2.0)
        ax.set_title(f"{len(loops)} target loops on the 2.4 x 2.0 m plate")
        fig.tight_layout(); fig.savefig(a.debug, dpi=110)


if __name__ == "__main__":
    main()
