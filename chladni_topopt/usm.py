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

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .formulations import SignedPatternFormulation
from .mesh import StructuredQuadMesh
from .state import DesignState, Responses, TargetMode

Rect = tuple[float, float, float, float]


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

    constraint_names: tuple[str, ...] = (
        "sign_A", "zone_A", "sign_B", "zone_B", "freq_split",
        "patch_A", "patch_B", "tip_A", "tip_B",
    )

    def __post_init__(self) -> None:
        for p in self.patterns:
            p.kappa, p.eta_min = self.kappa, self.eta_min
        self._trace = trace_curvature_operator(self.mesh)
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
    constraint_names: tuple[str, ...] = ("freq_split", "patch_A", "patch_B", "support", "frequency")

    def __post_init__(self) -> None:
        from .field6 import node_solidity_operator  # late: field6 imports this module

        self._base = StatorFormulation(mesh=self.mesh, geometry=self.geometry)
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
