"""Anchor placement for a MEMS plate resonator, by its release holes.

A flexural MEMS resonator is a free plate held to the substrate by a few
anchors (tethers or posts).  Energy leaks through them as elastic waves, and
this *anchor loss* often caps the quality factor.  It grows with the motion
the mode imposes at the anchors: the transverse displacement, which pushes on
the anchor, and the rotation, which bends it.  So an anchor should sit where
the mode is still in both, ideally at a crossing of nodal lines, where
``w = 0`` and ``grad w = 0``.

The plate's release holes, the etch holes every suspended MEMS plate has, are
the design here.  The plate is modelled free (:class:`~chladni_topopt.bc.FreeEdges`):
an anchor should not change the mode, so it is represented by asking the free
mode to be still there, not by pinning it.

:class:`AnchorFormulation` is the loss::

    min  a / a0                                   (anchor motion)
    s.t. t_e / t_e0 >= electrode_min              (the electrode region moves)
         ln(|d| / freq_tol) <= 0,   d = (lam - lam0) / (lam + lam0)

with

    a   = mean over anchor nodes of (w^2 + l^2 (theta_x^2 + theta_y^2)) / mean_i w_i^2
    t_e = mean over electrode nodes of w^2 / mean_i w_i^2

``l`` is a lever arm that weighs rotation against displacement (the plate
thickness by default).  ``a`` alone could be met by a mode that hides in a
corner flap far from every anchor; the electrode term rules that out, and it
is also what a capacitive drive and sense need.  ``d`` keeps the frequency
within ``freq_tol`` of the initial design's, as a resonator is designed for a
frequency.  The constraint is logarithmic for the reason given in
:mod:`chladni_topopt.usm`.  Every term is unchanged by scaling or flipping
the mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .mesh import StructuredQuadMesh
from .state import DesignState, Responses, TargetMode

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class ResonatorLayout:
    """Anchor points and electrode of a rectangular plate resonator.

    ``anchors="midsides"`` puts one anchor at the middle of each edge (the
    usual four tethers); ``"corners"`` puts them at the corners.  ``pad`` is
    the half-size of the solid pad kept round each anchor and the radius
    within which nodes count as the anchor.
    """

    lx: float = 2.0
    ly: float = 2.0
    anchors: str = "midsides"
    pad: float = 0.06
    #: Centre electrode, as a fraction of the plate on each side.
    electrode_fraction: float = 0.3

    @property
    def anchor_points(self) -> np.ndarray:
        lx, ly = self.lx, self.ly
        if self.anchors == "midsides":
            return np.array([[0.5 * lx, 0.0], [lx, 0.5 * ly], [0.5 * lx, ly], [0.0, 0.5 * ly]])
        if self.anchors == "corners":
            return np.array([[0.0, 0.0], [lx, 0.0], [lx, ly], [0.0, ly]])
        raise ValueError(f"unknown anchor layout {self.anchors!r}")

    @property
    def electrode(self) -> Rect:
        hx, hy = 0.5 * self.electrode_fraction * self.lx, 0.5 * self.electrode_fraction * self.ly
        cx, cy = 0.5 * self.lx, 0.5 * self.ly
        return (cx - hx, cy - hy, cx + hx, cy + hy)

    def electrode_loop(self) -> np.ndarray:
        x0, y0, x1, y1 = self.electrode
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    def solid_regions(self) -> tuple[Rect, ...]:
        p = self.pad
        pads = tuple((x - p, y - p, x + p, y + p) for x, y in self.anchor_points)
        return pads + (self.electrode,)


@dataclass
class AnchorFormulation:
    """Anchor motion of one mode, with an electrode guard and a frequency band."""

    mesh: StructuredQuadMesh
    layout: ResonatorLayout
    lever: float = 0.2
    electrode_min: float = 0.5
    freq_tol: float = 0.02
    freq_floor: float = 1e-4
    vstar: None = None
    anchor_ref: float | None = None
    electrode_ref: float | None = None
    lam_ref: float | None = None
    constraint_names: tuple[str, ...] = ("electrode", "frequency")
    _anchor_nodes: np.ndarray = field(init=False, repr=False)
    _electrode_nodes: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        xy = self.mesh.node_coords()
        r = self.layout.pad
        near = [np.flatnonzero(np.linalg.norm(xy - p, axis=1) <= r) for p in self.layout.anchor_points]
        self._anchor_groups = near
        self._anchor_nodes = np.unique(np.concatenate(near))
        x0, y0, x1, y1 = self.layout.electrode
        inside = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        self._electrode_nodes = np.flatnonzero(inside)

    def anchor_motion(self, phi: np.ndarray) -> tuple[float, np.ndarray, dict[str, float]]:
        """``a`` and ``da/dphi``, plus its displacement and rotation parts."""
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        msq = float(w @ w) / len(w)
        n = self._anchor_nodes
        ww, tx, ty = phi[n * nd], phi[n * nd + 1], phi[n * nd + 2]
        num_w = float(ww @ ww) / len(n)
        num_t = self.lever**2 * float(tx @ tx + ty @ ty) / len(n)
        a = (num_w + num_t) / msq
        g = np.zeros_like(phi)
        g[0::nd] = -a / msq * 2.0 * w / len(w)
        g[n * nd] += 2.0 * ww / len(n) / msq
        g[n * nd + 1] += 2.0 * self.lever**2 * tx / len(n) / msq
        g[n * nd + 2] += 2.0 * self.lever**2 * ty / len(n) / msq
        return a, g, {"anchor_w": num_w / msq, "anchor_rotation": num_t / msq}

    def electrode_motion(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        msq = float(w @ w) / len(w)
        n = self._electrode_nodes
        we = phi[n * nd]
        t = float(we @ we) / len(n) / msq
        g = np.zeros_like(phi)
        g[0::nd] = -t / msq * 2.0 * w / len(w)
        g[n * nd] += 2.0 * we / len(n) / msq
        return t, g

    def per_anchor(self, phi: np.ndarray) -> np.ndarray:
        """Largest ``|w|`` at each anchor over the plate's RMS ``|w|``."""
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        rms = np.sqrt(float(w @ w) / len(w))
        return np.array([np.abs(w[g]).max() / rms for g in self._anchor_groups])

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 1:
            raise ValueError("the anchor formulation shapes exactly one mode")
        mode = modes[0]
        phi, lam = mode.phi_full, mode.value
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 1, len(phi)))
        dlam = np.zeros((n_resp, 1))
        dxbar = np.zeros((n_resp, len(design.xbar)))

        a, ga, parts = self.anchor_motion(phi)
        t, gt = self.electrode_motion(phi)
        if self.anchor_ref is None:
            self.anchor_ref, self.electrode_ref, self.lam_ref = a, t, lam
        values[0] = a / self.anchor_ref
        dphi[0, 0] = ga / self.anchor_ref
        values[1] = self.electrode_min - t / self.electrode_ref
        dphi[1, 0] = -gt / self.electrode_ref

        lam0 = self.lam_ref
        d = (lam - lam0) / (lam + lam0)
        sq = d**2 + self.freq_floor**2
        values[2] = 0.5 * np.log(sq) - np.log(self.freq_tol)
        dlam[2, 0] = d / sq * 2.0 * lam0 / (lam + lam0) ** 2

        diagnostics = {
            "obj": float(values[0]),
            "anchor_ratio": a / self.anchor_ref,
            "anchor_w": parts["anchor_w"],
            "anchor_rotation": parts["anchor_rotation"],
            "electrode_ratio": t / self.electrode_ref,
            "freq_shift": float(np.sqrt(lam / lam0) - 1.0),
            "worst_anchor": float(self.per_anchor(phi).max()),
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values, dphi=dphi, dlam=dlam, dxbar=dxbar, diagnostics=diagnostics,
        )
