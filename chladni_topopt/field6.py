"""Losses for vehicle and robot applications of boundary design.

Each class here is a formulation in the sense of :mod:`chladni_topopt.formulations`:
``responses(modes, design)`` returns the objective, constraints ``g <= 0`` and
their partials with respect to the mode, its eigenvalue and the physical
density.  The adjoint in :mod:`chladni_topopt.sensitivity` does the rest.

* :class:`InPhaseFormulation` asks a mode to move one way over a region.
  Over the whole radiating face of a baffled plate, ``u`` below is the
  on-axis far-field pressure squared relative to a piston of the same area
  and RMS velocity, at any frequency, because the Rayleigh integral on the
  axis weighs every surface element with the same phase.  That is the
  flexural projector (sonar, airborne ultrasound).  Over the touch area of a
  panel it asks for no nodal line there, which is what ultrasonic surface
  haptics need: friction modulation vanishes on a nodal line.
* :class:`HarvesterFormulation` asks a mode at a set frequency to strain a
  piezo patch with one sign and as much as possible, the electromechanical
  coupling of a vibration energy harvester.

Every term but the coupling is unchanged by scaling or flipping the mode; the
coupling uses the mass-normalised mode, which the adjoint's bordering
accounts for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .mesh import StructuredQuadMesh
from .state import DesignState, Responses, TargetMode
from .usm import PatchGroup, trace_curvature_operator

Rect = tuple[float, float, float, float]


def element_average_operator(mesh: StructuredQuadMesh) -> sp.csr_matrix:
    """``(n_elem, n_dof)`` map from a mode to the mean ``w`` of each element's four nodes."""
    conn = mesh.connectivity()
    nd = mesh.ndof_per_node
    rows = np.repeat(np.arange(mesh.n_elem), 4)
    cols = (conn * nd).ravel()
    return sp.csr_matrix((np.full(rows.size, 0.25), (rows, cols)), shape=(mesh.n_elem, mesh.n_dof))


def rect_mask(points: np.ndarray, rect: Rect) -> np.ndarray:
    x0, y0, x1, y1 = rect
    return (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)


def log_band(lam: float, lam0: float, tol: float, floor: float = 1e-4):
    """``ln(|d| / tol)`` with ``d = (lam - lam0) / (lam + lam0)``, and its ``d/dlam``.

    ``d`` is the relative frequency error to first order.  The logarithm keeps
    the constraint O(1) on both sides of the tolerance (see :mod:`.usm`).
    """
    d = (lam - lam0) / (lam + lam0)
    sq = d**2 + floor**2
    return 0.5 * np.log(sq) - np.log(tol), d / sq * 2.0 * lam0 / (lam + lam0) ** 2, d


def point_ratio(mesh: StructuredQuadMesh, phi: np.ndarray, nodes: np.ndarray):
    """``mean_n w_n^2 / mean_i w_i^2`` over ``nodes``, and its gradient."""
    nd = mesh.ndof_per_node
    w = phi[0::nd]
    msq = float(w @ w) / len(w)
    wn = phi[nodes * nd]
    t = float(wn @ wn) / len(nodes) / msq
    g = np.zeros_like(phi)
    g[0::nd] = -t / msq * 2.0 * w / len(w)
    g[nodes * nd] += 2.0 * wn / len(nodes) / msq
    return t, g


def node_solidity_operator(mesh: StructuredQuadMesh) -> sp.csr_matrix:
    """``(n_node, n_elem)`` map from element density to the mean over each node's elements."""
    conn = mesh.connectivity()
    rows = conn.ravel()
    cols = np.repeat(np.arange(mesh.n_elem), 4)
    b = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(mesh.n_node, mesh.n_elem))
    count = np.asarray(b.sum(axis=1)).ravel()
    return sp.diags(1.0 / count) @ b


class SolidMeasures:
    """Mode measures that only count the plate, not the ersatz material in holes.

    With nodal solidity ``s = B xbar`` (the mean density of a node's elements):

    * ``msq = sum s w^2 / sum s``, the plate's mean square ``w``.  Dividing a
      local amplitude by the RMS over *all* nodes lets a design hide the
      motion in a hole, where the soft filler moves and nothing is there.
    * ``ipr = (sum s w^2)^2 / (sum s * sum s w^4)``, the inverse participation
      ratio: the fraction of the plate that takes part in the mode.  A guard
      on it stops the optimiser trading the mode for a local one, a tongue
      left in a hole that rings while the rest of the plate is still.

    Each method returns the value with its gradients in ``phi`` and ``xbar``.
    """

    def __init__(self, mesh: StructuredQuadMesh):
        self.mesh = mesh
        self.B = node_solidity_operator(mesh)

    def msq(self, phi, xbar):
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        s = self.B @ xbar
        S, W = float(s.sum()), float(s @ (w * w))
        m = W / S
        g = np.zeros_like(phi)
        g[0::nd] = 2.0 * s * w / S
        dx = self.B.T @ (w * w / S - W / S**2)
        return m, g, dx

    def ipr(self, phi, xbar):
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        s = self.B @ xbar
        w2 = w * w
        S, A, F = float(s.sum()), float(s @ w2), float(s @ (w2 * w2))
        p = A * A / (S * F)
        g = np.zeros_like(phi)
        g[0::nd] = 2.0 * A / (S * F) * 2.0 * s * w - A * A / (S * F * F) * 4.0 * s * w2 * w
        ds = 2.0 * A / (S * F) * w2 - A * A / (S * S * F) - A * A / (S * F * F) * w2 * w2
        return p, g, self.B.T @ ds


@dataclass
class NodalMountFormulation:
    """A panel mode at a set frequency, still at the feet of a mounted box.

    ::

        min  a / a0,   a = mean_feet (w^2 + l^2 |theta|^2) / msq      (feet motion)
        s.t. ln(|d| / freq_tol) <= 0                                    (frequency band)
             ipr_min - ipr / ipr0 <= 0                                 (stays a panel mode)

    ``msq`` and ``ipr`` are the plate-only measures of :class:`SolidMeasures`.
    This is :class:`.anchors.AnchorFormulation` with the RMS taken over the
    plate and the electrode guard replaced by the participation guard.
    """

    mesh: StructuredQuadMesh
    feet: np.ndarray
    pad: float = 0.06
    lever: float = 0.2
    freq_hz: float | None = None
    freq_tol: float = 0.02
    ipr_min: float = 0.7
    vstar: None = None
    constraint_names: tuple[str, ...] = ("frequency", "participation")
    lam_ref: float | None = None
    a_ref: float | None = None
    ipr_ref: float | None = None

    def __post_init__(self) -> None:
        xy = self.mesh.node_coords()
        self._groups = [np.flatnonzero(np.linalg.norm(xy - p, axis=1) <= self.pad) for p in self.feet]
        self._nodes = np.unique(np.concatenate(self._groups))
        self._solid = SolidMeasures(self.mesh)

    def feet_motion(self, phi, xbar):
        nd = self.mesh.ndof_per_node
        n = self._nodes
        ww, tx, ty = phi[n * nd], phi[n * nd + 1], phi[n * nd + 2]
        num = (float(ww @ ww) + self.lever**2 * float(tx @ tx + ty @ ty)) / len(n)
        m, gm, dm = self._solid.msq(phi, xbar)
        a = num / m
        g = -a / m * gm
        g[n * nd] += 2.0 * ww / len(n) / m
        g[n * nd + 1] += 2.0 * self.lever**2 * tx / len(n) / m
        g[n * nd + 2] += 2.0 * self.lever**2 * ty / len(n) / m
        parts = {"feet_w": float(ww @ ww) / len(n) / m,
                 "feet_rotation": self.lever**2 * float(tx @ tx + ty @ ty) / len(n) / m}
        return a, g, -a / m * dm, parts

    def per_foot(self, phi, xbar) -> np.ndarray:
        """Largest ``|w|`` at each foot over the plate's RMS ``w``."""
        w = phi[0::self.mesh.ndof_per_node]
        rms = np.sqrt(self._solid.msq(phi, xbar)[0])
        return np.array([np.abs(w[g]).max() / rms for g in self._groups])

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 1:
            raise ValueError("the mount formulation shapes exactly one mode")
        mode = modes[0]
        phi, lam, xbar = mode.phi_full, mode.value, design.xbar
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 1, len(phi)))
        dlam = np.zeros((n_resp, 1))
        dxbar = np.zeros((n_resp, len(xbar)))

        a, ga, dxa, parts = self.feet_motion(phi, xbar)
        p, gp, dxp = self._solid.ipr(phi, xbar)
        if self.lam_ref is None:
            self.lam_ref = lam if self.freq_hz is None else (2.0 * np.pi * self.freq_hz) ** 2
            self.a_ref, self.ipr_ref = a, p
        values[0], dphi[0, 0], dxbar[0] = a / self.a_ref, ga / self.a_ref, dxa / self.a_ref
        values[1], dlam[1, 0], _ = log_band(lam, self.lam_ref, self.freq_tol)
        values[2], dphi[2, 0], dxbar[2] = (
            self.ipr_min - p / self.ipr_ref, -gp / self.ipr_ref, -dxp / self.ipr_ref)
        diagnostics = {
            "obj": float(values[0]),
            "feet_ratio": a / self.a_ref,
            **parts,
            "participation": p,
            "participation_vs_initial": p / self.ipr_ref,
            "freq_error": float(np.sqrt(lam / self.lam_ref) - 1.0),
            "worst_foot": float(self.per_foot(phi, xbar).max()),
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values, dphi=dphi, dlam=dlam, dxbar=dxbar, diagnostics=diagnostics,
        )


@dataclass
class InPhaseFormulation:
    """One mode, in phase over a region.

    ::

        min  1 - u,       u = (sum_e v_e a_e)^2 / ((sum_e v_e) (sum_e v_e a_e^2))
        s.t. ln(|d| / freq_tol) <= 0                      (frequency band)
             share_min - s / s0 <= 0                      (the region keeps moving)
             drive_min - t / t0 <= 0                      (the driver keeps moving)

    ``a_e`` is the mean ``w`` of element ``e`` and ``v_e`` its weight: the
    element area inside ``region`` (``None``: the whole plate), times the
    physical density when ``weight_by_solid``, so holes do not count.  ``u``
    is 1 when ``w`` is uniform over the region and 0 when its positive and
    negative parts cancel.  ``s`` is the region's mean ``w^2`` over the
    plate's; without it a still region would satisfy ``u`` (cf. the paper's
    pattern loss).  ``t`` is the same ratio at the driver nodes.  ``freq_hz``
    sets the target frequency; ``None`` holds the initial one.
    """

    mesh: StructuredQuadMesh
    region: Rect | None = None
    weight_by_solid: bool = True
    drive: Rect | None = None
    freq_hz: float | None = None
    freq_tol: float = 0.02
    share_min: float = 0.5
    drive_min: float = 0.5
    #: Participation guard of :class:`SolidMeasures`; 0 switches it off.
    ipr_min: float = 0.0
    vstar: None = None
    constraint_names: tuple[str, ...] = ("frequency", "share", "drive", "participation")
    lam_ref: float | None = None
    share_ref: float | None = None
    drive_ref: float | None = None
    u_ref: float | None = None
    ipr_ref: float | None = None

    def __post_init__(self) -> None:
        self._avg = element_average_operator(self.mesh)
        c = self.mesh.elem_centroids()
        inside = np.ones(self.mesh.n_elem, bool) if self.region is None else rect_mask(c, self.region)
        self._area = inside * (self.mesh.dx * self.mesh.dy)
        xy = self.mesh.node_coords()
        if self.region is None:
            self._region_nodes = np.arange(len(xy))
        else:
            self._region_nodes = np.flatnonzero(rect_mask(xy, self.region))
        self._drive_nodes = (
            np.flatnonzero(rect_mask(xy, self.drive)) if self.drive is not None else None
        )
        self._solid = SolidMeasures(self.mesh)

    def in_phase(self, phi: np.ndarray, xbar: np.ndarray):
        """``u`` with its partials with respect to the mode and to ``xbar``."""
        a = self._avg @ phi
        v = self._area * (xbar if self.weight_by_solid else 1.0)
        S, N, E = float(v @ a), float(v.sum()), float(v @ (a * a))
        u = S * S / (N * E)
        du_da = 2.0 * S * v / (N * E) - 2.0 * S * S * v * a / (N * E * E)
        du_dv = 2.0 * S * a / (N * E) - S * S / (N * N * E) - S * S * a * a / (N * E * E)
        du_dx = du_dv * self._area if self.weight_by_solid else np.zeros_like(xbar)
        return u, self._avg.T @ du_da, du_dx

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 1:
            raise ValueError("the in-phase formulation shapes exactly one mode")
        mode = modes[0]
        phi, lam = mode.phi_full, mode.value
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 1, len(phi)))
        dlam = np.zeros((n_resp, 1))
        dxbar = np.zeros((n_resp, len(design.xbar)))

        u, du_dphi, du_dx = self.in_phase(phi, design.xbar)
        s, ds = point_ratio(self.mesh, phi, self._region_nodes)
        if self._drive_nodes is not None:
            t, dt = point_ratio(self.mesh, phi, self._drive_nodes)
        else:
            t, dt = 1.0, np.zeros_like(phi)
        p, gp, dxp = self._solid.ipr(phi, design.xbar)
        if self.lam_ref is None:
            self.lam_ref = (
                lam if self.freq_hz is None else (2.0 * np.pi * self.freq_hz) ** 2
            )
            self.share_ref, self.drive_ref, self.u_ref, self.ipr_ref = s, t, u, p

        values[0], dphi[0, 0], dxbar[0] = 1.0 - u, -du_dphi, -du_dx
        values[1], dlam[1, 0], d = log_band(lam, self.lam_ref, self.freq_tol)
        values[2], dphi[2, 0] = self.share_min - s / self.share_ref, -ds / self.share_ref
        values[3], dphi[3, 0] = self.drive_min - t / self.drive_ref, -dt / self.drive_ref
        if self.ipr_min > 0.0:
            values[4], dphi[4, 0], dxbar[4] = (
                self.ipr_min - p / self.ipr_ref, -gp / self.ipr_ref, -dxp / self.ipr_ref)
        else:
            values[4] = -1.0

        diagnostics = {
            "obj": float(values[0]),
            "in_phase": u,
            "in_phase_vs_initial": u / self.u_ref,
            "freq_error": float(np.sqrt(lam / self.lam_ref) - 1.0),
            "share_ratio": s / self.share_ref,
            "drive_ratio": t / self.drive_ref,
            "participation_vs_initial": p / self.ipr_ref,
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values, dphi=dphi, dlam=dlam, dxbar=dxbar, diagnostics=diagnostics,
        )


@dataclass
class HarvesterFormulation:
    """One mode at a set frequency, coupled as strongly as possible to a patch.

    ::

        min  c0 / c,      c = Q^2 / lambda,   Q = sum_{e in patch} s_e A_e q_e
        s.t. ln(|d| / freq_tol) <= 0          (tuned to the excitation)
             1 - u - kappa_patch <= 0         (one strain sign under the patch)

    ``q = T phi`` is the curvature trace per element (:func:`.usm.trace_curvature_operator`)
    and ``A_e`` the element area.  With ``phi`` mass-normalised,
    ``lambda = phi^T K phi`` is twice the modal strain energy, so
    ``Q^2 / lambda`` is, up to the patch's material constants, the
    electromechanical coupling factor ``k^2``: the share of the mode's strain
    energy the patch converts.  It equals the scale-free ``Q^2 / phi^T K phi``
    on the normalised mode; the adjoint's normalisation row accounts for that.
    ``u`` is the strain-sign uniformity of :class:`.usm.StatorFormulation`.
    """

    mesh: StructuredQuadMesh
    patch: PatchGroup
    freq_hz: float | None = None
    freq_tol: float = 0.01
    kappa_patch: float = 0.05
    delta: float = 1e-12
    vstar: None = None
    constraint_names: tuple[str, ...] = ("frequency", "patch_sign")
    lam_ref: float | None = None
    coupling_ref: float | None = None
    _trace: sp.csr_matrix = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._trace = trace_curvature_operator(self.mesh)
        # Polarity times element area: Q is then the integral of the
        # curvature trace over the patch, the same on every mesh.
        self._s = self.patch.weights(self.mesh) * self.mesh.dx * self.mesh.dy

    def charge(self, phi: np.ndarray):
        """Patch charge ``Q`` (curvature trace integrated over the patch), sign
        uniformity ``u`` and their ``d/dphi``."""
        s = self._s
        q = self._trace @ phi
        on = s != 0
        mag = np.sqrt(q[on] ** 2 + self.delta**2)
        area = np.abs(s[on])
        # u = Q^2 / A^2 with A = sum |s_e| |q_e|: 1 when every element has the
        # sign its polarity expects, whatever the weights.
        Q, A = float(s[on] @ q[on]), float(area @ mag)
        u = Q * Q / (A * A)
        du_dq = np.zeros(self.mesh.n_elem)
        du_dq[on] = 2.0 * Q / A**2 * s[on] - 2.0 * Q**2 / A**3 * area * q[on] / mag
        return Q, self._trace.T @ s, u, self._trace.T @ du_dq

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 1:
            raise ValueError("the harvester formulation shapes exactly one mode")
        mode = modes[0]
        phi, lam = mode.phi_full, mode.value
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 1, len(phi)))
        dlam = np.zeros((n_resp, 1))
        dxbar = np.zeros((n_resp, len(design.xbar)))

        Q, dQ, u, du = self.charge(phi)
        c = Q * Q / lam
        if self.lam_ref is None:
            self.lam_ref = lam if self.freq_hz is None else (2.0 * np.pi * self.freq_hz) ** 2
            self.coupling_ref = c
        # c0 / c, with c = Q^2 / lam.
        values[0] = self.coupling_ref / c
        dphi[0, 0] = -self.coupling_ref / c**2 * (2.0 * Q / lam) * dQ
        dlam[0, 0] = self.coupling_ref / c**2 * (Q * Q / lam**2)
        values[1], dlam[1, 0], d = log_band(lam, self.lam_ref, self.freq_tol)
        values[2], dphi[2, 0] = 1.0 - u - self.kappa_patch, -du

        diagnostics = {
            "obj": float(values[0]),
            "coupling_vs_initial": c / self.coupling_ref,
            "patch_uniformity": u,
            "freq_error": float(np.sqrt(lam / self.lam_ref) - 1.0),
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values, dphi=dphi, dlam=dlam, dxbar=dxbar, diagnostics=diagnostics,
        )
