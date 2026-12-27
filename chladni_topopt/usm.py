"""A two-mode ultrasonic-motor (USM) stator designed by its boundary geometry.

A standing-wave piezoelectric motor drives a metal plate in two modes at the
same frequency, a quarter period apart.  A driving tip on the plate then
traces an ellipse and pushes a slider by friction:

* the **push** mode ``A`` moves the tip normal to the plate, so the tip must
  sit at an antinode of ``A``;
* the **drag** mode ``B`` tilts the plate under the tip, so the tip must sit
  on a nodal line of ``B``: there ``w = 0`` and the rotation, which moves the
  tip's top tangentially, is largest;
* the plate is held at points where **both** modes are still, the crossings
  of their nodal lines, so the mount neither damps nor detunes them;
* each piezo patch must see one sign of strain in the mode it drives, or its
  charge cancels;
* the two frequencies must match, or one drive signal cannot excite both.

On a free rectangular plate the push mode is the beam-like mode with two
nodal lines across the plate (target ``=``), and the drag mode has one nodal
line through the centre and two across it (target ``#``).  The supports are
the four points where the ``=`` crosses the ``#``.  The design is mirror
symmetric about both centre lines, which keeps ``A`` (even in both) and ``B``
(odd about the drag line) in different symmetry classes: they can be tuned to
the same frequency without mixing.

:class:`StatorGeometry` turns this layout into targets, solid regions and
patches; :class:`StatorFormulation` is the loss: the paper's signed pattern
loss for each mode, plus frequency matching, patch strain-sign uniformity and
the tip motion.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .assembly import Assembler
from .formulations import SignedPatternFormulation
from .mesh import StructuredQuadMesh
from .state import DesignState, Responses, TargetMode

Rect = tuple[float, float, float, float]


def curvature_operators(mesh: StructuredQuadMesh) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """``(n_elem, n_dof)`` maps from a mode to ``kappa_xx`` and to ``kappa_yy`` at element centres."""
    conn = mesh.connectivity()
    nd = mesh.ndof_per_node
    ddx = np.array([-1.0, 1.0, 1.0, -1.0]) / (2.0 * mesh.dx)
    ddy = np.array([-1.0, -1.0, 1.0, 1.0]) / (2.0 * mesh.dy)
    rows = np.repeat(np.arange(mesh.n_elem), 4)
    shape = (mesh.n_elem, mesh.n_dof)
    kxx = sp.csr_matrix((np.tile(-ddx, mesh.n_elem), (rows, (conn * nd + 2).ravel())), shape=shape)
    kyy = sp.csr_matrix((np.tile(ddy, mesh.n_elem), (rows, (conn * nd + 1).ravel())), shape=shape)
    return kxx, kyy


def trace_curvature_operator(mesh: StructuredQuadMesh) -> sp.csr_matrix:
    """``(n_elem, n_dof)`` map from a mode to ``kappa_xx + kappa_yy`` at element centres.

    With ``u = -z theta_y`` and ``v = z theta_x`` (see
    :mod:`~chladni_topopt.elements.mindlin_q4`), the in-plane strain at height
    ``z`` sums to ``z (kappa_xx + kappa_yy)`` with ``kappa_xx = -theta_y,x``
    and ``kappa_yy = theta_x,y``.  A thin isotropic piezo patch bonded to the
    face collects charge in proportion to the integral of that sum, so this
    trace is what a patch "sees".  Derivatives are the bilinear element's at
    its centre.
    """
    conn = mesh.connectivity()  # lower-left, lower-right, upper-right, upper-left
    nd = mesh.ndof_per_node
    ddx = np.array([-1.0, 1.0, 1.0, -1.0]) / (2.0 * mesh.dx)
    ddy = np.array([-1.0, -1.0, 1.0, 1.0]) / (2.0 * mesh.dy)
    rows = np.repeat(np.arange(mesh.n_elem), 8)
    cols = np.concatenate(
        [conn * nd + 2, conn * nd + 1], axis=1
    ).ravel()  # theta_y of the four nodes, then theta_x
    vals = np.tile(np.concatenate([-ddx, ddy]), mesh.n_elem)
    return sp.csr_matrix((vals, (rows, cols)), shape=(mesh.n_elem, mesh.n_dof))


def _in_rect(points: np.ndarray, rect: Rect) -> np.ndarray:
    x0, y0, x1, y1 = rect
    return (
        (points[:, 0] >= x0) & (points[:, 0] <= x1)
        & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    )


@dataclass(frozen=True)
class PatchGroup:
    """Piezo patches wired together to drive one mode.

    Each rectangle carries a polarity, ``+1`` or ``-1``: patches either side
    of a nodal line of the drag mode see opposite strain and are poled (or
    wired) the opposite way, so their charges add.
    """

    name: str
    rects: tuple[Rect, ...]
    polarity: tuple[float, ...]

    def weights(self, mesh: StructuredQuadMesh) -> np.ndarray:
        """Per-element polarity: ``+-1`` inside a patch, 0 elsewhere."""
        c = mesh.elem_centroids()
        s = np.zeros(mesh.n_elem)
        for rect, sign in zip(self.rects, self.polarity):
            s[_in_rect(c, rect)] = sign
        return s


@dataclass(frozen=True)
class StatorGeometry:
    """The stator's layout on a ``lx x ly`` plate.

    ``support`` is the distance of the support points from the left and the
    bottom edge; the four supports sit symmetrically.  The push target is the
    two lines ``y = sy`` and ``y = ly - sy``; the drag target is the line
    ``y = ly / 2`` through the tip and the lines ``x = sx`` and
    ``x = lx - sx``.  The slider moves along ``y``.
    """

    lx: float = 2.4
    ly: float = 2.0
    support: tuple[float, float] = (0.55, 0.45)
    #: Half-size of the solid pads kept under the tip and at the supports.
    pad: float = 0.06
    #: Push-mode patch: a strip across the centre, on the drag line, where the
    #: drag mode's strain is odd and cancels.
    patch_a: Rect = (0.90, 0.90, 1.50, 1.10)
    #: Drag-mode patches, above and below the drag line, poled oppositely.
    patch_b: tuple[Rect, Rect] = ((0.95, 1.15, 1.45, 1.40), (0.95, 0.60, 1.45, 0.85))

    @property
    def tip(self) -> np.ndarray:
        return np.array([0.5 * self.lx, 0.5 * self.ly])

    @property
    def supports(self) -> np.ndarray:
        sx, sy = self.support
        return np.array([
            [sx, sy], [self.lx - sx, sy], [sx, self.ly - sy], [self.lx - sx, self.ly - sy]
        ])

    def _line(self, a, b, n: int = 200) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n)[:, None]
        return (1.0 - t) * np.asarray(a, float) + t * np.asarray(b, float)

    def push_curves(self) -> list[np.ndarray]:
        sy = self.support[1]
        return [
            self._line((0.0, sy), (self.lx, sy)),
            self._line((0.0, self.ly - sy), (self.lx, self.ly - sy)),
        ]

    def drag_curves(self) -> list[np.ndarray]:
        sx = self.support[0]
        return [
            self._line((0.0, 0.5 * self.ly), (self.lx, 0.5 * self.ly)),
            self._line((sx, 0.0), (sx, self.ly)),
            self._line((self.lx - sx, 0.0), (self.lx - sx, self.ly)),
        ]

    def solid_regions(self) -> tuple[Rect, ...]:
        """Tip pad, support pads and patches: the parts that must stay on the plate."""
        p = self.pad
        pads = [
            (x - p, y - p, x + p, y + p)
            for x, y in np.vstack([self.tip[None], self.supports])
        ]
        return tuple(pads) + (self.patch_a,) + tuple(self.patch_b)

    def patch_groups(self) -> tuple[PatchGroup, PatchGroup]:
        return (
            PatchGroup("A", (self.patch_a,), (1.0,)),
            PatchGroup("B", self.patch_b, (1.0, -1.0)),
        )


def _nearest_node(mesh: StructuredQuadMesh, point) -> int:
    return int(np.argmin(np.linalg.norm(mesh.node_coords() - np.asarray(point), axis=1)))


@dataclass
class StatorFormulation:
    """The stator's loss.  ``modes[0]`` is the push mode, ``modes[1]`` the drag mode.

    ::

        min  r_A / r_A0 + r_B / r_B0                    (band ratios, as in the paper)
        s.t. 1 - c_A <= kappa,   eta_A / eta_A0 >= eta_min   (push pattern)
             1 - c_B <= kappa,   eta_B / eta_B0 >= eta_min   (drag pattern)
             ln(|d| / split) <= 0,   d = (lam_B - lam_A) / (lam_B + lam_A)
             1 - u_A <= kappa_patch,  1 - u_B <= kappa_patch    (patch strain sign)
             t_A / t_A0 >= tip_min,   t_B / t_B0 >= tip_min      (tip motion)

    * ``d`` is the relative frequency split, ``(f_B^2 - f_A^2)/(f_B^2 + f_A^2)``,
      which is ``(f_B - f_A)/f`` to first order; ``split`` is the tolerance.
      The constraint is logarithmic so that it is O(1) on both sides of the
      tolerance: a linear ``|d| - split`` is large while the split closes
      and tiny once it has, so the augmented-Lagrangian multiplier it
      builds up early decays only at ``rho * split`` per dual step and keeps
      pulling the design long after the frequencies match.  ``|d|`` is
      floored at ``split_floor`` so the logarithm stays finite.
    * ``u_g = Q_g^2 / (sum_e |s_e q_e|)^2`` for patch group ``g``, with
      ``q = T phi`` the curvature trace per element, ``s_e`` the patch
      polarity, and ``Q_g = sum_e s_e q_e`` the patch charge up to a constant.
      ``u = 1`` when every element of every patch is strained with the sign
      its polarity expects; it is the paper's sign agreement, applied to
      strain under the patches instead of displacement around the target.
    * ``t_A = w_tip^2 / mean_i w_i^2`` (push at the tip) and
      ``t_B = theta_x,tip^2 / mean_i w_i^2`` (tilt at the tip, i.e. drag along
      ``y``), each against the initial design.  They stop the tip drifting
      off the antinode of ``A`` or onto a crossing of ``B``'s lines.

    Every term is unchanged by scaling or flipping a mode.
    """

    mesh: StructuredQuadMesh
    geometry: StatorGeometry
    kappa: float = 0.05
    eta_min: float = 0.5
    split: float = 0.005
    #: Target of ``d``: 0 asks for equal frequencies in the model.  A defect
    #: correction sets it to minus the model-to-cut bias of the split, so the
    #: *cut* plate lands on equal frequencies (see ``examples/usm_stator.py``).
    split_target: float = 0.0
    split_floor: float = 1e-4
    kappa_patch: float = 0.05
    tip_min: float = 0.5
    delta: float = 1e-12
    vstar: None = None
    patterns: tuple[SignedPatternFormulation, SignedPatternFormulation] = field(
        default_factory=lambda: (SignedPatternFormulation(), SignedPatternFormulation())
    )
    tip_ref: list[float] | None = None
    coupling_ref: list[float] | None = None
    #: Weight of the support motion of each mode, ``a_s / a_s0``, added to the
    #: objective; 0 leaves the paper's loss unchanged.  ``a_s`` is the anchor
    #: motion of :class:`.anchors.AnchorFormulation` over the support pads:
    #: mean ``w^2 + lever^2 |theta|^2`` there over the plate's mean ``w^2``.
    support_weight: float = 0.0
    lever: float = 0.2
    support_ref: list[float] | None = None
    #: Per-element ``(eta_x, eta_y)``: the share of the plate's ``kappa_xx`` and
    #: ``kappa_yy`` a patch's piezo layer takes up (:meth:`PatchLaminate.efficiencies`).
    #: ``None`` counts the full trace, as for a patch with no edge losses.
    charge_efficiency: tuple[np.ndarray, np.ndarray] | None = None

    constraint_names: tuple[str, ...] = (
        "sign_A", "zone_A", "sign_B", "zone_B", "freq_split",
        "patch_A", "patch_B", "tip_A", "tip_B",
    )

    def __post_init__(self) -> None:
        for p in self.patterns:
            p.kappa, p.eta_min = self.kappa, self.eta_min
        if self.charge_efficiency is None:
            self._trace = trace_curvature_operator(self.mesh)
        else:
            kxx, kyy = curvature_operators(self.mesh)
            ex, ey = self.charge_efficiency
            self._trace = (sp.diags(np.asarray(ex, float)) @ kxx
                           + sp.diags(np.asarray(ey, float)) @ kyy).tocsr()
        self._patch_w = [g.weights(self.mesh) for g in self.geometry.patch_groups()]
        nd = self.mesh.ndof_per_node
        tip = _nearest_node(self.mesh, self.geometry.tip)
        self._tip_w, self._tip_tx = tip * nd, tip * nd + 1
        self._support_w = np.array(
            [_nearest_node(self.mesh, p) * nd for p in self.geometry.supports]
        )
        xy = self.mesh.node_coords()
        p = self.geometry.pad
        self._support_nodes = np.flatnonzero(np.any(
            [(np.abs(xy[:, 0] - sx) <= p) & (np.abs(xy[:, 1] - sy) <= p)
             for sx, sy in self.geometry.supports], axis=0))

    # -- pieces --------------------------------------------------------

    def _patch(self, s: np.ndarray, phi: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Strain-sign uniformity ``u``, charge ``Q`` and ``du/dphi`` of one patch group."""
        q = self._trace @ phi
        on = s != 0
        mag = np.sqrt(q[on] ** 2 + self.delta**2)
        Q, A = float(s[on] @ q[on]), float(mag.sum())
        u = Q**2 / A**2
        du_dq = np.zeros(self.mesh.n_elem)
        du_dq[on] = 2.0 * Q / A**2 * s[on] - 2.0 * Q**2 / A**3 * q[on] / mag
        return u, Q, self._trace.T @ du_dq

    def _tip(self, phi: np.ndarray, dof: int) -> tuple[float, np.ndarray]:
        """``phi[dof]^2 / mean(w^2)`` and its gradient."""
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        msq = float(w @ w) / len(w)
        t = phi[dof] ** 2 / msq
        g = np.zeros_like(phi)
        g[0::nd] = -t / msq * 2.0 * w / len(w)
        g[dof] += 2.0 * phi[dof] / msq
        return t, g

    def _support(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        """Support motion ``a_s`` and its gradient."""
        nd = self.mesh.ndof_per_node
        w = phi[0::nd]
        msq = float(w @ w) / len(w)
        n = self._support_nodes
        ww, tx, ty = phi[n * nd], phi[n * nd + 1], phi[n * nd + 2]
        num = (float(ww @ ww) + self.lever**2 * float(tx @ tx + ty @ ty)) / len(n)
        a = num / msq
        g = np.zeros_like(phi)
        g[0::nd] = -a / msq * 2.0 * w / len(w)
        g[n * nd] += 2.0 * ww / len(n) / msq
        g[n * nd + 1] += 2.0 * self.lever**2 * tx / len(n) / msq
        g[n * nd + 2] += 2.0 * self.lever**2 * ty / len(n) / msq
        return a, g

    # -- the formulation -----------------------------------------------

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 2:
            raise ValueError("the stator needs exactly two target modes: push, then drag")
        n_dof = len(modes[0].phi_full)
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 2, n_dof))
        dlam = np.zeros((n_resp, 2))
        dxbar = np.zeros((n_resp, len(design.xbar)))
        diag: dict[str, float] = {}

        # Pattern of each mode: the paper's signed loss, one mode at a time.
        for s, (mode, pattern, tag) in enumerate(zip(modes, self.patterns, "AB")):
            r = pattern.responses([mode], design)
            values[0] += r.values[0]
            dphi[0, s] = r.dphi[0, 0]
            values[1 + 2 * s] = r.values[1]
            dphi[1 + 2 * s, s] = r.dphi[1, 0]
            values[2 + 2 * s] = r.values[2]
            dphi[2 + 2 * s, s] = r.dphi[2, 0]
            diag[f"band_ratio_{tag}"] = r.diagnostics["band_ratio"]
            diag[f"sign_agreement_{tag}"] = r.diagnostics["sign_agreement"]
            diag[f"zone_energy_{tag}"] = r.diagnostics["zone_energy_ratio"]

        # Frequency split.
        la, lb = modes[0].value, modes[1].value
        d = (lb - la) / (lb + la) - self.split_target
        sq = d**2 + self.split_floor**2
        values[5] = 0.5 * np.log(sq) - np.log(self.split)
        dd = np.array([-2.0 * lb, 2.0 * la]) / (la + lb) ** 2
        dlam[5] = d / sq * dd
        diag["freq_split"] = float(d)

        # Patch strain-sign uniformity, and the modal coupling Q^2 / lambda.
        first = self.coupling_ref is None
        if first:
            self.coupling_ref, self.tip_ref = [], []
        for s, (mode, w_patch, tag) in enumerate(zip(modes, self._patch_w, "AB")):
            u, Q, du = self._patch(w_patch, mode.phi_full)
            values[6 + s] = 1.0 - u - self.kappa_patch
            dphi[6 + s, s] = -du
            coupling = Q**2 / mode.value
            if first:
                self.coupling_ref.append(coupling)
            diag[f"patch_uniformity_{tag}"] = u
            diag[f"coupling_{tag}"] = coupling / self.coupling_ref[s]
        # Cross-talk: charge the push patch collects from the drag mode, and
        # vice versa, relative to its own mode's.  Zero by symmetry.
        qa = self._trace @ modes[0].phi_full
        qb = self._trace @ modes[1].phi_full
        own = [abs(self._patch_w[0] @ qa), abs(self._patch_w[1] @ qb)]
        diag["crosstalk_A"] = abs(self._patch_w[0] @ qb) / max(own[0], 1e-300)
        diag["crosstalk_B"] = abs(self._patch_w[1] @ qa) / max(own[1], 1e-300)

        # Tip motion: push normal in A, tilt (drag along y) in B.
        for s, (mode, dof, tag) in enumerate(
            zip(modes, (self._tip_w, self._tip_tx), "AB")
        ):
            t, g = self._tip(mode.phi_full, dof)
            if first:
                self.tip_ref.append(t)
            values[8 + s] = self.tip_min - t / self.tip_ref[s]
            dphi[8 + s, s] = -g / self.tip_ref[s]
            diag[f"tip_{tag}"] = t / self.tip_ref[s]

        # Support stillness in the objective.
        if self.support_weight > 0.0:
            if self.support_ref is None:
                self.support_ref = [self._support(m.phi_full)[0] for m in modes]
            for s, (mode, tag) in enumerate(zip(modes, "AB")):
                a, g = self._support(mode.phi_full)
                values[0] += self.support_weight * a / self.support_ref[s]
                dphi[0, s] += self.support_weight * g / self.support_ref[s]
                diag[f"support_motion_{tag}"] = a / self.support_ref[s]

        # Support motion: |w| at the four support points over the plate's RMS.
        nd = self.mesh.ndof_per_node
        for mode, tag in zip(modes, "AB"):
            w = mode.phi_full[0::nd]
            rms = np.sqrt(float(w @ w) / len(w))
            diag[f"support_{tag}"] = float(np.abs(mode.phi_full[self._support_w]).max() / rms)

        diag["obj"] = float(values[0])
        diag["volume_fraction"] = design.volume_fraction
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values,
            dphi=dphi,
            dlam=dlam,
            dxbar=dxbar,
            diagnostics=diag,
        )


@dataclass
class StatorPerformanceFormulation:
    """The stator posed by what the motor does, not by where its nodal lines lie.

    ``modes[0]`` is the push mode, ``modes[1]`` the drag mode, both
    mass-normalised.  A patch group drives its mode with a modal force
    proportional to its charge coefficient ``Q_s`` (see :meth:`StatorFormulation._patch`);
    with a constant modal damping ratio the resonant tip motion is
    ``Q_s m_s / lambda_s`` per volt, with ``m_A = w`` at the tip (push, normal
    to the plate) and ``m_B = theta_x`` at the tip (tilt, which drags the
    slider).  The tip ellipse's area is proportional to their product::

        min  -ln|P_A / P_A0| - ln|P_B / P_B0|,      P_s = Q_s m_s / lambda_s
        s.t. ln(|d - d*| / split) <= 0                    (frequency match)
             1 - u_s - kappa_patch <= 0,  s in {A, B}     (one strain sign per patch)
             ln(S / support_max) <= 0                     (somewhere still in both)

    ``S`` is a soft minimum, over solid nodes of one quadrant (the design is
    mirror-symmetric) outside the tip pad and the patches, of
    ``w_A^2 / msq_A + w_B^2 / msq_B``, with ``msq`` the plate's mean ``w^2``:
    the stator can be held at that node and its mirror images.  The support
    point is not prescribed; it goes wherever both modes are still.  The
    nodal-line targets only name the modes for MAC tracking.
    """

    mesh: StructuredQuadMesh
    geometry: StatorGeometry
    split: float = 0.005
    split_target: float = 0.0
    split_floor: float = 1e-4
    kappa_patch: float = 0.05
    #: Bound on ``S``; 0.05^2 keeps each mode's |w| at the support under 5 %
    #: of its plate RMS.
    support_max: float = 0.0025
    #: Sharpness of the soft minimum, in units of 1 / ``S``.
    support_beta: float = 4000.0
    #: Operating frequency: the mean of lambda_A and lambda_B is held within
    #: ``freq_tol`` of ``(2 pi freq_hz)^2``.  Without it the loss lowers both
    #: frequencies, since a softer plate moves more per volt; a motor is
    #: designed for its frequency.  ``None`` drops the constraint.
    freq_hz: float | None = None
    freq_tol: float = 0.02
    vstar: None = None
    perf_ref: list[float] | None = None
    coupling_ref: list[float] | None = None
    tip_ref: list[float] | None = None
    #: See :attr:`StatorFormulation.charge_efficiency`.
    charge_efficiency: tuple[np.ndarray, np.ndarray] | None = None
    constraint_names: tuple[str, ...] = ("freq_split", "patch_A", "patch_B", "support", "frequency")

    def __post_init__(self) -> None:
        from .field6 import node_solidity_operator  # late: field6 imports this module

        self._base = StatorFormulation(mesh=self.mesh, geometry=self.geometry,
                                       charge_efficiency=self.charge_efficiency)
        self._B = node_solidity_operator(self.mesh)
        xy = self.mesh.node_coords()
        g = self.geometry
        q = (xy[:, 0] <= 0.5 * g.lx + 1e-9) & (xy[:, 1] <= 0.5 * g.ly + 1e-9)
        p = g.pad
        tip_pad = (np.abs(xy[:, 0] - g.tip[0]) <= p) & (np.abs(xy[:, 1] - g.tip[1]) <= p)
        on_patch = np.zeros(len(xy), bool)
        for x0, y0, x1, y1 in (g.patch_a,) + tuple(g.patch_b):
            on_patch |= (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        self._quadrant = q & ~tip_pad & ~on_patch

    def _charge(self, s: np.ndarray, phi: np.ndarray):
        """``Q``, ``dQ/dphi`` and the uniformity ``u`` with ``du/dphi``."""
        u, Q, du = self._base._patch(s, phi)
        return Q, self._base._trace.T @ s, u, du

    def _support(self, phis, xbar):
        """Soft-min ``S``, its gradient per mode, and the hard minimum's location."""
        nd = self.mesh.ndof_per_node
        solidity = self._B @ xbar
        plate = solidity >= 0.5
        cand = np.flatnonzero(self._quadrant & (solidity >= 0.9))
        ws = [phi[0::nd] for phi in phis]
        msq = [float(np.mean(w[plate] ** 2)) for w in ws]
        m = sum(w[cand] ** 2 / q for w, q in zip(ws, msq))
        z = -self.support_beta * m
        zmax = z.max()
        e = np.exp(z - zmax)
        S = -(zmax + np.log(e.sum())) / self.support_beta
        prob = e / e.sum()
        grads = []
        n_plate = int(plate.sum())
        for w, q, phi in zip(ws, msq, phis):
            g = np.zeros_like(phi)
            g[cand * nd] += 2.0 * prob * w[cand] / q
            pull = float(prob @ (w[cand] ** 2)) / q**2
            g[np.flatnonzero(plate) * nd] -= pull * 2.0 * w[plate] / n_plate
            grads.append(g)
        k = cand[int(np.argmin(m))]
        worst = max(abs(w[k]) / np.sqrt(q) for w, q in zip(ws, msq))
        return S, grads, float(worst), self.mesh.node_coords()[k]

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        if len(modes) != 2:
            raise ValueError("the stator needs exactly two target modes: push, then drag")
        base = self._base
        n_dof = len(modes[0].phi_full)
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, 2, n_dof))
        dlam = np.zeros((n_resp, 2))
        dxbar = np.zeros((n_resp, len(design.xbar)))
        diag: dict[str, float] = {}

        first = self.perf_ref is None
        if first:
            self.perf_ref, self.coupling_ref, self.tip_ref = [], [], []
        perf = []
        for s, (mode, w_patch, dof, tag) in enumerate(
            zip(modes, base._patch_w, (base._tip_w, base._tip_tx), "AB")
        ):
            phi, lam = mode.phi_full, mode.value
            Q, dQ, u, du = self._charge(w_patch, phi)
            mtip = phi[dof]
            P = Q * mtip / lam
            if first:
                self.perf_ref.append(abs(P))
                self.coupling_ref.append(Q * Q / lam)
                self.tip_ref.append(base._tip(phi, dof)[0])
            # -ln|P| = -ln|Q| - ln|m| + ln(lambda)
            values[0] -= np.log(abs(P) / self.perf_ref[s])
            dphi[0, s] -= dQ / Q
            dphi[0, s, dof] -= 1.0 / mtip
            dlam[0, s] += 1.0 / lam
            values[2 + s] = 1.0 - u - self.kappa_patch
            dphi[2 + s, s] = -du
            perf.append(abs(P) / self.perf_ref[s])
            diag[f"perf_{tag}"] = perf[-1]
            diag[f"patch_uniformity_{tag}"] = u
            diag[f"coupling_{tag}"] = Q * Q / lam / self.coupling_ref[s]
            diag[f"tip_{tag}"] = base._tip(phi, dof)[0] / self.tip_ref[s]
            diag[f"band_ratio_{tag}"] = float("nan")
            diag[f"sign_agreement_{tag}"] = float("nan")
        diag["perf"] = perf[0] * perf[1]

        la, lb = modes[0].value, modes[1].value
        d = (lb - la) / (lb + la) - self.split_target
        sq = d**2 + self.split_floor**2
        values[1] = 0.5 * np.log(sq) - np.log(self.split)
        dlam[1] = d / sq * np.array([-2.0 * lb, 2.0 * la]) / (la + lb) ** 2
        diag["freq_split"] = float(d)

        S, gS, worst, where = self._support([m.phi_full for m in modes], design.xbar)
        values[4] = np.log(S) - np.log(self.support_max)
        for s in range(2):
            dphi[4, s] = gS[s] / S
        diag["support_soft"] = S
        diag["free_support"] = worst

        lam_bar = 0.5 * (la + lb)
        diag["mean_freq_hz"] = float(np.sqrt(lam_bar) / (2.0 * np.pi))
        if self.freq_hz is not None:
            from .field6 import log_band

            lam_star = (2.0 * np.pi * self.freq_hz) ** 2
            values[5], dv, e = log_band(lam_bar, lam_star, self.freq_tol)
            dlam[5] = 0.5 * dv
            diag["freq_error"] = float(np.sqrt(lam_bar / lam_star) - 1.0)
        else:
            values[5] = -1.0
        diag["support_x"], diag["support_y"] = float(where[0]), float(where[1])

        qa = base._trace @ modes[0].phi_full
        qb = base._trace @ modes[1].phi_full
        own = [abs(base._patch_w[0] @ qa), abs(base._patch_w[1] @ qb)]
        diag["crosstalk_A"] = abs(base._patch_w[0] @ qb) / max(own[0], 1e-300)
        diag["crosstalk_B"] = abs(base._patch_w[1] @ qa) / max(own[1], 1e-300)
        nd = self.mesh.ndof_per_node
        for mode, tag in zip(modes, "AB"):
            w = mode.phi_full[0::nd]
            rms = np.sqrt(float(w @ w) / len(w))
            diag[f"support_{tag}"] = float(np.abs(mode.phi_full[base._support_w]).max() / rms)
        diag["obj"] = float(values[0])
        diag["volume_fraction"] = design.volume_fraction
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values, dphi=dphi, dlam=dlam, dxbar=dxbar, diagnostics=diag,
        )


# -- piezo patches as laminated plate elements ----------------------------


@dataclass(frozen=True)
class PatchLaminate:
    """A piezo layer bonded under the plate on the patch footprints.

    Without it the plate model carries the patches only as charge weights,
    and the plate under them is bare metal.  A real patch adds stiffness and
    mass exactly where the drive acts.  Here each patch element is a two-layer
    section, the plate (``z`` in ``[-h/2, h/2]``) on a piezo layer of
    thickness ``t`` (``[-h/2 - t, -h/2]``), integrated through the thickness:

    * bending ``D = sum_i E_i C(nu_i) int (z - z_r)^2 dz`` about a reference
      surface ``z_r``, with ``C(nu)`` the plate's ``D / E`` matrix;
    * transverse shear ``kappa sum_i G_i t_i``;
    * mass ``sum_i rho_i t_i`` and rotary inertia ``sum_i rho_i int (z - z_r)^2 dz``.

    The section is unsymmetric, so bending and stretching couple, and the
    plate model has no in-plane unknowns to carry that coupling.
    ``reference`` picks one of the two limits: ``"neutral"`` bends the
    section about its own neutral surface, free to stretch (the reduced
    stiffness ``D - B^2 / A``, a lower bound); ``"plate"`` bends it about the
    plate's mid-plane, as if the surrounding plate held that surface (an
    upper bound).  For PZT-5A a quarter of the plate thick the two differ by
    5 % in ``D``.

    The defaults are the 3D check's patches (``tools/field6/usm_3d.py``):
    PZT-5A, short circuit, at model scale.

    Laminated plate theory assumes the layer strains with the plate
    everywhere.  A patch only one to three plate thicknesses across does so
    only away from its free edges, where its stress has to build up from
    zero over a shear-lag length ``l``: along a patch of length ``L`` the
    layer's strain is the plate face's times
    ``1 - cosh(x / l) / cosh(L / 2l)`` (``x`` from the patch centre; Crawley
    and de Luis's shear-lag profile for a perfect bond).  ``shear_lag = l``
    applies that profile across each patch footprint in ``x`` and ``y``:
    element by element, the layer's ``kappa_xx`` and ``kappa_yy`` stiffness
    and its charge (:attr:`StatorFormulation.charge_efficiency`) are scaled
    by the element's average ``eta_x`` and ``eta_y``, the coupling terms by
    ``sqrt(eta_x eta_y)``, the transverse shear by their mean; the mass is
    the layer's in full (:meth:`increments`).  ``efficiency`` instead scales
    the layer's modulus uniformly, for the stiffness only.
    """

    e: float = 61e9
    poisson: float = 0.35
    rho: float = 7750.0
    thickness: float = 0.05
    reference: str = "neutral"
    efficiency: float = 1.0
    shear_lag: float | None = None

    def efficiencies(self, mesh: StructuredQuadMesh, geometry: StatorGeometry):
        """Per-element ``(eta_x, eta_y)``: 0 off the patches, 1 on them without shear lag."""
        ex, ey = np.zeros(mesh.n_elem), np.zeros(mesh.n_elem)
        c = mesh.elem_centroids()
        for group in geometry.patch_groups():
            for rect in group.rects:
                on = _in_rect(c, rect)
                if self.shear_lag is None:
                    ex[on], ey[on] = 1.0, 1.0
                    continue
                x0, y0, x1, y1 = rect
                # The footprint as the cut mesh has it: the elements inside.
                xs, ys = c[on, 0], c[on, 1]
                for out, pos, d, lo, hi in ((ex, xs, mesh.dx, xs.min(), xs.max()),
                                            (ey, ys, mesh.dy, ys.min(), ys.max())):
                    a, b = lo - 0.5 * d, hi + 0.5 * d
                    out[on] = _shear_lag_average(pos - 0.5 * d, pos + 0.5 * d, a, b, self.shear_lag)
        return ex, ey

    def directional_terms(self, element, coords: np.ndarray):
        """Unit stiffness terms of a laminated element, ``(12, 12)`` each.

        ``"11"``, ``"22"``, ``"12"``, ``"66"``: ``int B^T C B`` for a bending
        matrix ``C`` with that one entry 1 (``"12"`` sets both off-diagonal
        entries); ``"shear"``: ``kappa int Bs^T Bs``.  An element adds
        ``sum_ij dD_ij k_ij + G_s k_shear`` for the section's increments
        :meth:`increments`.
        """
        from .elements.mindlin_q4 import _GAUSS_2X2, shape_functions

        basis = {"11": np.diag([1.0, 0.0, 0.0]), "22": np.diag([0.0, 1.0, 0.0]),
                 "12": np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                 "66": np.diag([0.0, 0.0, 1.0])}
        out = {key: np.zeros((12, 12)) for key in basis}
        for (xi, eta), weight in _GAUSS_2X2:
            _, dn = shape_functions(xi, eta)
            jac = dn @ coords
            b = element._b_bending(np.linalg.solve(jac, dn))
            for key, c in basis.items():
                out[key] += weight * np.linalg.det(jac) * (b.T @ c @ b)
        h, nu = element.thickness, element.poisson
        k0 = element.unit_matrices(coords)[0]
        bend = replace(element, shear_correction=0.0).unit_matrices(coords)[0]
        # k0 - bend = kappa h / (2 (1 + nu)) int Bs^T Bs
        out["shear"] = (k0 - bend) * (2.0 * (1.0 + nu) / h)
        return {key: 0.5 * (m + m.T) for key, m in out.items()}

    def increments(self, eta_x, eta_y, e: float, poisson: float, h: float):
        """What the layer adds to the section, per element: ``dD_11, dD_22, dD_12, dD_66, G_s``.

        The layer's in-plane stiffness is the piezo's with its ``xx`` and
        ``yy`` rows scaled by ``eta_x`` and ``eta_y`` (``Q' = S Q S``,
        ``S = diag(sqrt eta_x, sqrt eta_y, (eta_x eta_y)^(1/4))``).  About the
        plate's mid-plane the section has ``A``, ``B`` and ``D``; bent about its
        neutral surface, free to stretch (``reference="neutral"``), it has
        ``D - B A^-1 B``, else ``D``.  ``G_s = sum_i G_i t_i`` minus the plate's,
        with the layer's shear modulus scaled by the mean efficiency.
        """
        ex, ey = np.asarray(eta_x, float), np.asarray(eta_y, float)
        t, nu = self.thickness, self.poisson
        z0, z1 = -0.5 * h - t, -0.5 * h
        first, second = 0.5 * (z1**2 - z0**2), (z1**3 - z0**3) / 3.0
        qp = self.e / (1.0 - nu**2)
        qb = e / (1.0 - poisson**2)
        sx, sy = np.sqrt(ex), np.sqrt(ey)
        # orthotropic in-plane matrices: entries 11, 22, 12, 66, per element
        pzt = {"11": qp * ex, "22": qp * ey, "12": qp * nu * sx * sy,
               "66": qp * 0.5 * (1.0 - nu) * sx * sy}
        plate = {"11": qb, "22": qb, "12": qb * poisson, "66": qb * 0.5 * (1.0 - poisson)}
        dD = {k: v * second for k, v in pzt.items()}
        if self.reference == "neutral":
            # D* = D - B A^-1 B; A and B are block-diagonal: [[11, 12], [12, 22]] and 66.
            A = {k: plate[k] * h + pzt[k] * t for k in pzt}
            B = {k: pzt[k] * first for k in pzt}  # the plate's own first moment is 0
            det = A["11"] * A["22"] - A["12"] ** 2
            inv = {"11": A["22"] / det, "22": A["11"] / det, "12": -A["12"] / det}
            # (B A^-1 B) for the symmetric 2x2 blocks
            b11, b22, b12 = B["11"], B["22"], B["12"]
            m11 = b11 * inv["11"] + b12 * inv["12"]
            m12 = b11 * inv["12"] + b12 * inv["22"]
            m21 = b12 * inv["11"] + b22 * inv["12"]
            m22 = b12 * inv["12"] + b22 * inv["22"]
            dD["11"] = dD["11"] - (m11 * b11 + m12 * b12)
            dD["22"] = dD["22"] - (m21 * b12 + m22 * b22)
            dD["12"] = dD["12"] - (m11 * b12 + m12 * b22)
            dD["66"] = dD["66"] - B["66"] ** 2 / A["66"]
        elif self.reference != "plate":
            raise ValueError(f"unknown reference surface {self.reference!r}")
        g_s = self.e / (2.0 * (1.0 + nu)) * t * 0.5 * (ex + ey)
        return dD["11"], dD["22"], dD["12"], dD["66"], g_s

    def layers(self, e: float, poisson: float, rho: float, h: float):
        """``[(E, nu, rho, z0, z1)]`` for the plate and the piezo layer, and ``z_r``."""
        layers = [
            (e, poisson, rho, -0.5 * h, 0.5 * h),
            (self.efficiency * self.e, self.poisson, self.rho, -0.5 * h - self.thickness, -0.5 * h),
        ]
        if self.reference == "neutral":
            q = [ei / (1.0 - nui**2) for ei, nui, *_ in layers]
            first = sum(qi * 0.5 * (z1**2 - z0**2) for qi, (*_, z0, z1) in zip(q, layers))
            zero = sum(qi * (z1 - z0) for qi, (*_, z0, z1) in zip(q, layers))
            z_ref = first / zero
        elif self.reference == "plate":
            z_ref = 0.0
        else:
            raise ValueError(f"unknown reference surface {self.reference!r}")
        return layers, z_ref

    def element_matrices(self, element, e: float, rho: float, coords: np.ndarray):
        """``(k, m)`` of one laminated element, in absolute units.

        ``element`` is the plate's :class:`~chladni_topopt.elements.MindlinQ4`
        (thickness ``h``, the plate's Poisson's ratio); ``e`` and ``rho`` are
        the plate's modulus and density.  Bending and shear are split out of
        the element's own unit matrices, so the laminate shares its
        integration scheme (MITC4 shear) with the rest of the plate.
        """
        h, nu = element.thickness, element.poisson
        layers, z_ref = self.layers(e, nu, rho, h)
        second = [((z1 - z_ref) ** 3 - (z0 - z_ref) ** 3) / 3.0 for *_, z0, z1 in layers]
        k0, m0 = element.unit_matrices(coords)

        def bending(nu_i):  # (h^3 / 12) int B^T C(nu_i) B
            return replace(element, poisson=nu_i, shear_correction=0.0).unit_matrices(coords)[0]

        shear = k0 - bending(nu)  # kappa h / (2 (1 + nu)) int Bs^T Bs
        k = sum(ei * s / (h**3 / 12.0) * bending(nui)
                for (ei, nui, *_), s in zip(layers, second))
        k = k + shear * (2.0 * (1.0 + nu) / h) * sum(
            ei / (2.0 * (1.0 + nui)) * (z1 - z0) for ei, nui, _, z0, z1 in layers
        )
        w = np.zeros(m0.shape[0], bool)
        w[0::element.ndof_per_node] = True
        translation = np.where(np.outer(w, w), m0, 0.0)  # h int N^T N on w
        rotation = m0 - translation  # (h^3 / 12) int N^T N on the rotations
        mass = sum(ri * (z1 - z0) for _, _, ri, z0, z1 in layers)
        inertia = sum(ri * s for (_, _, ri, *_), s in zip(layers, second))
        m = translation * (mass / h) + rotation * (inertia / (h**3 / 12.0))
        return 0.5 * (k + k.T), 0.5 * (m + m.T)


def patch_elements(mesh: StructuredQuadMesh, geometry: StatorGeometry) -> np.ndarray:
    """Indices of the elements under any patch (centroid inside a footprint)."""
    on = np.zeros(mesh.n_elem, bool)
    for group in geometry.patch_groups():
        on |= group.weights(mesh) != 0.0
    return np.flatnonzero(on)


def laminated_assembler(assembler, elements: np.ndarray, laminate: PatchLaminate,
                        e: float, rho: float, geometry: StatorGeometry | None = None):
    """``assembler`` with ``laminate`` bonded under ``elements``.

    The patch elements must stay solid (``xbar = 1``): the stator's patches
    are frozen regions of the level set, and a cut design keeps them.  There
    the plate's material gives ``E k_0`` and ``rho m_0``, so each patch
    element adds a constant: ``k_lam - E k_0`` and ``m_lam - rho m_0``, or
    with ``laminate.shear_lag`` the layer's terms weighted by the element's
    efficiencies (which need the patch footprints, ``geometry``).  The design
    sensitivities need no change: ``dxbar / dPhi`` vanishes on the patches,
    and everywhere else ``K`` and ``M`` depend on the design as before.
    """
    mesh, element = assembler.mesh, assembler.element
    coords = mesh.node_coords()[mesh.connectivity()[0]]
    elements = np.asarray(elements, int)
    on = np.zeros(mesh.n_elem)
    on[elements] = 1.0
    k0, m0 = element.unit_matrices(coords)
    if laminate.shear_lag is None:
        k_lam, m_lam = laminate.element_matrices(element, e, rho, coords)
        k_terms = [(k_lam - e * k0, on)]
        m_lam_ = m_lam
    else:
        if geometry is None:
            raise ValueError("a shear-lag laminate needs the patch footprints (geometry)")
        ex, ey = laminate.efficiencies(mesh, geometry)
        terms = laminate.directional_terms(element, coords)
        d11, d22, d12, d66, g_s = laminate.increments(ex, ey, e, element.poisson, element.thickness)
        k_terms = [(terms["11"], d11 * on), (terms["22"], d22 * on), (terms["12"], d12 * on),
                   (terms["66"], d66 * on), (terms["shear"], g_s * on)]
        # the layer's mass in full, rotary inertia about the plate's mid-plane
        m_lam_ = replace(laminate, reference="plate", efficiency=0.0,
                         shear_lag=None).element_matrices(element, e, rho, coords)[1]
    m_terms = [(m_lam_ - rho * m0, on)]
    return LaminatedAssembler(mesh, element, assembler.dofs, elements=elements,
                              laminate=laminate, k_terms=k_terms, m_terms=m_terms)


@dataclass
class LaminatedAssembler(Assembler):
    """An :class:`~chladni_topopt.assembly.Assembler` with laminated patch elements.

    ``K`` and ``M`` gain constants on the patch elements: ``k_terms`` and
    ``m_terms`` list ``(12 x 12 matrix, per-element weight)``.  They are
    added to the stored entries, so the sparsity pattern (shared by ``K``
    and ``M``, which the adjoint relies on) is unchanged.  ``ke0`` and
    ``me0``, which the adjoint differentiates, stay the plate's.
    """

    elements: np.ndarray = field(default=None)
    laminate: PatchLaminate = field(default_factory=PatchLaminate)
    k_terms: list = field(default_factory=list)
    m_terms: list = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        n_elem, n_edof = self.element_dofs.shape
        red = self.dofs.reduced_index()
        rows = red[np.repeat(self.element_dofs, n_edof, axis=1).ravel()]
        cols = red[np.tile(self.element_dofs, (1, n_edof)).ravel()]
        keep = (rows >= 0) & (cols >= 0)
        n = self.n_free
        # The same slot numbering as Assembler.__post_init__.
        key = cols[keep].astype(np.int64) * n + rows[keep]
        slots, slot_of_entry = np.unique(key, return_inverse=True)
        local = np.tile(np.arange(n_edof * n_edof), n_elem)[keep]
        elem = np.repeat(np.arange(n_elem), n_edof * n_edof)[keep]

        def data(terms):
            out = np.zeros(len(slots))
            for mat, weight in terms:
                out += np.bincount(slot_of_entry, mat.ravel()[local] * np.asarray(weight)[elem],
                                   len(slots))
            return out

        self._k_data = data(self.k_terms)
        self._m_data = data(self.m_terms)

    def stiffness(self, youngs: np.ndarray) -> sp.csc_matrix:
        mat = super().stiffness(youngs)
        mat.data = mat.data + self._k_data
        return mat

    def mass(self, densities: np.ndarray) -> sp.csc_matrix:
        mat = super().mass(densities)
        mat.data = mat.data + self._m_data
        return mat


def _shear_lag_average(a: np.ndarray, b: np.ndarray, lo: float, hi: float, length: float) -> np.ndarray:
    """Mean over ``[a, b]`` of ``1 - cosh((x - c) / l) / cosh(L / 2l)``, patch ``[lo, hi]``."""
    c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    u = half / length
    # sinh / cosh ratios without overflow: divide through by cosh(u)
    def s(x):
        v = (x - c) / length
        return np.sign(v) * 0.5 * (np.exp(np.abs(v) - u) - np.exp(-np.abs(v) - u)) / (0.5 * (1.0 + np.exp(-2.0 * u)))
    return 1.0 - length * (s(b) - s(a)) / (b - a)
