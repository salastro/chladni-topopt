"""Figure of harvester designs as cut: the crisp plate (``xbar >= 0.5``) and its fundamental.

Each row: the design as optimised (grey band included), the crisp cut plate,
and the crisp plate's fundamental with the patch outlined.  Values are the
crisp plate's, against a solid panel on the same mesh.

    python tools/field6/harvester_figure.py out.png run_dir [run_dir ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse.linalg as sla  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvester_baseline import NU, PATCH, RHO, E  # noqa: E402

from chladni_topopt.assembly import Assembler  # noqa: E402
from chladni_topopt.bc import ClampedEdges, DofSet  # noqa: E402
from chladni_topopt.elements import MindlinQ4  # noqa: E402
from chladni_topopt.field6 import HarvesterFormulation  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402
from chladni_topopt.mesh import StructuredQuadMesh  # noqa: E402
from chladni_topopt.usm import PatchGroup  # noqa: E402


def fundamental(mesh, x):
    dofs = DofSet.from_mesh(mesh, ClampedEdges())
    asm = Assembler(mesh, MindlinQ4(thickness=0.2, poisson=NU), dofs)
    mat = SolidVoidErsatz(e=E, rho=RHO)
    vals, vecs = sla.eigsh(asm.stiffness(mat.youngs(x)), 1, asm.mass(mat.density(x)), sigma=0.0)
    phi = np.zeros(mesh.n_dof)
    phi[dofs.free] = vecs[:, 0]
    f = HarvesterFormulation(mesh=mesh, patch=PatchGroup("H", (PATCH,), (1.0,)))
    Q = f.charge(phi)[0]
    return np.sqrt(vals[0]) / (2 * np.pi), Q * Q / vals[0], phi


def main():
    out, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    fig, axes = plt.subplots(len(runs), 3, figsize=(12, 3.4 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        xbar = np.load(run / "design.npz")["xbar"]
        nx, ny = (60, 50) if len(xbar) == 3000 else (120, 100)
        mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=nx, ny=ny)
        _, c_solid, _ = fundamental(mesh, np.ones(mesh.n_elem))
        crisp = (xbar >= 0.5).astype(float)
        f, c, phi = fundamental(mesh, crisp)
        ext = (0, 2.4, 0, 2.0)
        row[0].imshow(xbar.reshape(nx, ny).T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
        row[0].set_title(f"{run.name}: as optimised", fontsize=9)
        row[1].imshow(crisp.reshape(nx, ny).T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1)
        row[1].set_title("as cut (xbar >= 0.5)", fontsize=9)
        w = phi[0::3].reshape(nx + 1, ny + 1).T
        lim = np.abs(w).max()
        row[2].imshow(crisp.reshape(nx, ny).T, origin="lower", extent=ext, cmap="Greys", vmin=-1, vmax=1.4)
        row[2].contourf(np.linspace(0, 2.4, nx + 1), np.linspace(0, 2.0, ny + 1), w * (crisp.max() > 0),
                        21, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.65)
        row[2].set_title(f"cut plate: f1 {f:.1f} Hz, k^2 / k^2_solid {c / c_solid:.2f}", fontsize=9)
        for ax in row:
            x0, y0, x1, y1 = PATCH
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="tab:orange", lw=1.4))
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        print(f"{run.name}: crisp f1 {f:.1f} Hz, c/c_solid {c / c_solid:.3f}")
    fig.tight_layout()
    fig.savefig(out, dpi=140)


if __name__ == "__main__":
    main()
