"""Optimization formulations: Eq. (15) and the Appendix-A alternative, Eq. (21).

Both are written as a weighted sum over modes ``s`` so that the single-mode
case of Section 4.1 (one mode, ``w = 1``) and the multi-mode case of Section
4.2 share one code path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .indicators import AVERAGE, VARIANCE
from .state import DesignState, Responses, TargetMode


@runtime_checkable
class Formulation(Protocol):
    """Turns a modal state into objective/constraint values and partials."""

    #: Names of the constraints, in order.
    constraint_names: tuple[str, ...]

    def responses(
        self, modes: Sequence[TargetMode], design: DesignState
    ) -> Responses:
        ...


def _volume_response(
    design: DesignState, vstar: float
) -> tuple[float, np.ndarray]:
    """Normalised volume constraint ``V / V* - 1 <= 0`` and its gradient.

    The paper writes ``V - V* <= 0``; dividing through by ``V*`` leaves the
    feasible set unchanged but puts the constraint on the same scale as the
    others, which is what MMA's subproblem wants.

    ``V*`` itself is never stated in the paper.  0.55 is inferred from Fig.
    5(a), where Case 1's volume fraction climbs from 0.50 and then runs flat at
    the reported 0.5498 -- the signature of a binding cap -- while Appendix B's
    falls to 0.4286 well inside it.
    """
    total = design.volumes.sum()
    value = design.volumes @ design.xbar / (total * vstar) - 1.0
    grad = design.volumes / (total * vstar)
    return float(value), grad


@dataclass(frozen=True)
class ConstraintFormulation:
    """Eq. (15) -- minimise the surrounding amplitude's reciprocal.

    ::

        min  C  = sum_s w_s Avg(L~_s, phi0_s) / Avg(L~_s, phi_s)
        s.t. g1 = sum_s w_s Avg(L_s, phi_s)  / Avg(L_s, phi0_s)   <= eps
             g2 = sum_s w_s Var(L~_s, phi_s) / Var(L~_s, phi0_s)  <= tau
             g3 = V - V* <= 0

    ``g1`` keeps the amplitude on the target curve small, which is what makes
    the nodal line appear there; ``g2`` keeps the surrounding amplitude
    uniform, which makes the pattern crisp; the objective pushes that
    surrounding amplitude up.

    ``vstar=None`` drops ``g3``.  A material budget made sense for the paper's
    two-material plate; for a single-material plate whose boundary is the
    design, it only fights the pattern constraints.
    """

    eps: float = 0.01
    tau: float = 0.4
    vstar: float | None = 0.55

    @property
    def constraint_names(self) -> tuple[str, ...]:
        names = ("avg_shape", "var_surround")
        return names if self.vstar is None else names + ("volume",)

    def responses(
        self, modes: Sequence[TargetMode], design: DesignState
    ) -> Responses:
        n_dof = len(modes[0].phi_full)
        n_modes = len(modes)
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, n_modes, n_dof))
        dlam = np.zeros((n_resp, n_modes))
        dxbar = np.zeros((n_resp, len(design.xbar)))

        obj = g_shape = g_var = 0.0
        for s, mode in enumerate(modes):
            sel, ref, w = mode.selection, mode.reference, mode.weight
            phi = mode.phi_full

            a_sur = AVERAGE.value(sel.surround, phi)
            a_shp = AVERAGE.value(sel.shape, phi)
            v_sur = VARIANCE.value(sel.surround, phi)

            obj += w * ref.avg_surround / a_sur
            g_shape += w * a_shp / ref.avg_shape
            g_var += w * v_sur / ref.var_surround

            dphi[0, s] = -w * ref.avg_surround / a_sur**2 * AVERAGE.gradient(
                sel.surround, phi
            )
            dphi[1, s] = w / ref.avg_shape * AVERAGE.gradient(sel.shape, phi)
            dphi[2, s] = w / ref.var_surround * VARIANCE.gradient(sel.surround, phi)

        values[0] = obj
        values[1] = g_shape - self.eps
        values[2] = g_var - self.tau
        if self.vstar is not None:
            values[3], dxbar[3] = _volume_response(design, self.vstar)

        diagnostics = {
            "obj": obj,
            "avg_shape_ratio": g_shape,
            "avg_surround_ratio": 1.0 / obj if obj else np.inf,
            "var_surround_ratio": g_var,
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values,
            dphi=dphi,
            dlam=dlam,
            dxbar=dxbar,
            diagnostics=diagnostics,
        )


@dataclass(frozen=True)
class MultiObjectiveFormulation:
    """Eq. (21) -- the three indicators folded into one weighted objective.

    ::

        min  C = alpha sum_s w_s Avg(L_s, phi_s)  / Avg(L_s, phi0_s)
               + beta  sum_s w_s Avg(L~_s, phi0_s)/ Avg(L~_s, phi_s)
               + gamma sum_s w_s Var(L~_s, phi_s) / Var(L~_s, phi0_s)
        s.t. V - V* <= 0

    With ``alpha + beta + gamma = 1`` the objective starts at exactly 1, as the
    paper notes.  Appendix B uses ``(0.9801, 0.0099, 0.01)`` for the same
    single-mode letter-D problem.
    """

    alpha: float = 0.9801
    beta: float = 0.0099
    gamma: float = 0.01
    vstar: float = 0.55

    constraint_names: tuple[str, ...] = ("volume",)

    def __post_init__(self) -> None:
        total = self.alpha + self.beta + self.gamma
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"alpha + beta + gamma must be 1 for the objective to start at 1, got {total}"
            )

    def responses(
        self, modes: Sequence[TargetMode], design: DesignState
    ) -> Responses:
        n_dof = len(modes[0].phi_full)
        n_modes = len(modes)
        values = np.zeros(2)
        dphi = np.zeros((2, n_modes, n_dof))
        dlam = np.zeros((2, n_modes))
        dxbar = np.zeros((2, len(design.xbar)))

        obj = 0.0
        terms = np.zeros(3)
        for s, mode in enumerate(modes):
            sel, ref, w = mode.selection, mode.reference, mode.weight
            phi = mode.phi_full

            a_shp = AVERAGE.value(sel.shape, phi)
            a_sur = AVERAGE.value(sel.surround, phi)
            v_sur = VARIANCE.value(sel.surround, phi)

            t = np.array(
                [
                    a_shp / ref.avg_shape,
                    ref.avg_surround / a_sur,
                    v_sur / ref.var_surround,
                ]
            )
            terms += w * t
            obj += w * (self.alpha * t[0] + self.beta * t[1] + self.gamma * t[2])

            dphi[0, s] = w * (
                self.alpha / ref.avg_shape * AVERAGE.gradient(sel.shape, phi)
                - self.beta
                * ref.avg_surround
                / a_sur**2
                * AVERAGE.gradient(sel.surround, phi)
                + self.gamma
                / ref.var_surround
                * VARIANCE.gradient(sel.surround, phi)
            )

        vol, dvol = _volume_response(design, self.vstar)
        values[0] = obj
        values[1] = vol
        dxbar[1] = dvol

        diagnostics = {
            "obj": obj,
            "avg_shape_ratio": float(terms[0]),
            "avg_surround_ratio": 1.0 / float(terms[1]) if terms[1] else np.inf,
            "var_surround_ratio": float(terms[2]),
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values,
            dphi=dphi,
            dlam=dlam,
            dxbar=dxbar,
            diagnostics=diagnostics,
        )


@dataclass(frozen=True)
class MinMaxFormulation:
    """Quiet band and lively surround, as one unconstrained min-max.

    ::

        min  max( r / r0,  Avg(L~, phi0) / Avg(L~, phi) ),   r = Avg(L) / Avg(L~)

    Both terms are 1 for the initial design, so the larger one is whichever of
    the two has improved less.  The maximum is smoothed by a p-norm mean,
    ``((x1^p + x2^p) / 2)^(1/p)``.  ``combine="product"`` minimises
    ``x1 * x2 = Avg(L) / Avg(L~)^2`` (relative to the initial design) instead;
    ``combine="inverse"`` maximises the surround relative to the band, i.e.
    minimises ``-1 / x1 = -r0 / r``.  There are no constraints.
    """

    combine: str = "max"
    p: float = 16.0
    vstar: None = None
    constraint_names: tuple[str, ...] = ()

    def responses(
        self, modes: Sequence[TargetMode], design: DesignState
    ) -> Responses:
        n_dof = len(modes[0].phi_full)
        dphi = np.zeros((1, len(modes), n_dof))
        x = np.zeros(2)
        dx = np.zeros((2, len(modes), n_dof))
        shape_ratio = var_ratio = 0.0
        for s, mode in enumerate(modes):
            sel, ref, w, phi = mode.selection, mode.reference, mode.weight, mode.phi_full
            a, b = AVERAGE.value(sel.shape, phi), AVERAGE.value(sel.surround, phi)
            da, db = AVERAGE.gradient(sel.shape, phi), AVERAGE.gradient(sel.surround, phi)
            r0 = ref.avg_shape / ref.avg_surround
            x[0] += w * a / b / r0
            x[1] += w * ref.avg_surround / b
            dx[0, s] = w / r0 * (da / b - a / b**2 * db)
            dx[1, s] = -w * ref.avg_surround / b**2 * db
            shape_ratio += w * a / ref.avg_shape
            var_ratio += w * VARIANCE.value(sel.surround, phi) / ref.var_surround
        if self.combine == "product":
            value, weights = x[0] * x[1], x[::-1].copy()
        elif self.combine == "inverse":
            value, weights = -1.0 / x[0], np.array([1.0 / x[0] ** 2, 0.0])
        elif self.combine == "max":
            top = x.max()  # factored out so a large p cannot overflow
            value = top * float(np.mean((x / top) ** self.p) ** (1.0 / self.p))
            weights = 0.5 * (x / value) ** (self.p - 1.0)
        else:
            raise ValueError(f"unknown combine {self.combine!r}")
        dphi[0] = np.tensordot(weights, dx, axes=1)
        return Responses(
            names=("objective",),
            values=np.array([value]),
            dphi=dphi,
            dlam=np.zeros((1, len(modes))),
            dxbar=np.zeros((1, len(design.xbar))),
            diagnostics={
                "obj": float(value),
                "band_ratio": float(x[0]),
                "surround_inverse": float(x[1]),
                "avg_shape_ratio": shape_ratio,
                "avg_surround_ratio": 1.0 / x[1],
                "var_surround_ratio": var_ratio,
                "volume_fraction": design.volume_fraction,
            },
        )


@dataclass
class SignedPatternFormulation:
    """A loss that only a real nodal line along the target can satisfy.

    The paper's indicators compare each amplitude with its value for the
    initial design.  An optimizer can then meet ``Avg(L, phi)`` by making the
    whole neighbourhood of the target quiet -- pushing the mode onto a thin
    flap or up the spectrum -- without any line forming.  In this repository
    that is how most failed runs failed.  Every term here is unchanged by
    scaling the mode or flipping its sign, and together they leave no quiet
    way out::

        min  C  = || r_k / r_k0 ||_p,     r_k = Avg(L_k, phi) / Avg(L~_k, phi)
        s.t. g1 = || 1 - c_k ||_p - kappa <= 0
             g2 = eta_min - eta / eta0 <= 0
             g3 = Var(L~, phi) / Var(L~, phi0) - tau <= 0   (only if tau is set)
             g4 = V - V* <= 0        (only if vstar is set)

    The target is cut into ``segments`` pieces of equal length along its arc
    (see :attr:`~chladni_topopt.selection.SelectionVectors.position`), and
    ``L_k``, ``L~_k`` are the band and surround nodes nearest piece ``k``.
    ``||x_k||_p = (mean_k x_k^p)^(1/p)``: with ``p`` large it approaches the
    worst piece, so a short stretch where the line is missing -- an arm that
    closes off below the edge, a bottom that sits too high -- cannot hide in
    an average over the whole curve.  ``segments=1`` is the global loss.

    * ``r_k`` is the band amplitude *relative to* the surround.  A quiet
      neighbourhood lowers both, so it does not help.
    * ``a_k = sigma (sum_i s_i phi_i) / (sum_i |phi_i|)`` over the surround
      nodes of piece ``k``, where ``s_i = +-1`` is the node's side of the
      target and ``sigma`` the sign of the same sum over the whole surround.
      ``c_k = a_k |a_k|`` is 1 exactly when, in that piece, one side moves
      one way and the other side the opposite way, *in the same sense as the
      rest of the target*: a piece whose line has jumped to the wrong side
      scores -1.  With one piece ``c = (sum s phi)^2 / (sum |phi|)^2``.
    * ``eta`` is the share of the mode's transverse motion, ``sum phi_i^2``,
      that lies in the controlled zone (band plus surround).  Keeping it above
      ``eta_min`` times its initial value stops the mode escaping to a flap.
    * ``tau`` restores the paper's surround-variance constraint, Eq. (14),
      against the initial design.  Unlike the terms above it is not
      scale-free, so it is off by default.

    ``|phi_i|`` is smoothed as ``sqrt(phi_i^2 + delta^2)``; ``delta`` is tiny
    against the amplitudes of an M-normalised mode.  ``r_k0`` and ``eta0`` are
    recorded on the first call, i.e. for the initial design.  Mode weights
    ``w_s`` combine targets as in Eq. (15).
    """

    kappa: float = 0.05
    eta_min: float = 0.5
    vstar: float | None = None
    tau: float | None = None
    segments: int = 1
    p: float = 4.0
    #: Judge the band ratio piece by piece too.  ``False`` keeps the objective
    #: on the whole curve (one ratio) while the sign constraint stays
    #: piecewise: the sign then fixes the topology, the objective the position.
    piecewise_ratio: bool = True
    delta: float = 1e-9
    eta_ref: list[float] | None = None
    ratio_ref: list[np.ndarray] | None = None

    @property
    def constraint_names(self) -> tuple[str, ...]:
        names = ("sign_mismatch", "zone_energy")
        if self.tau is not None:
            names += ("var_surround",)
        return names if self.vstar is None else names + ("volume",)

    def _layout(self, sel, n_dof: int):
        """Per-piece band and surround DOFs, the surround sides, and the zone masks."""
        ndof = n_dof // len(sel.signed_distance)
        band, sur = np.flatnonzero(sel.shape), np.flatnonzero(sel.surround)
        transverse = sur[0] % ndof
        if sel.position is None or self.segments == 1:
            piece = np.zeros(len(sel.signed_distance), dtype=int)
        else:
            piece = np.minimum((sel.position * self.segments).astype(int), self.segments - 1)
        pieces = []
        for k in range(self.segments):
            b, c = band[piece[band // ndof] == k], sur[piece[sur // ndof] == k]
            if len(b) and len(c):
                pieces.append((b, c, np.sign(sel.signed_distance[c // ndof])))
        zone = (sel.shape + sel.surround) > 0
        trans = np.zeros(n_dof, dtype=bool)
        trans[transverse::ndof] = True
        return pieces, zone, trans

    def _pnorm(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """``(mean x^p)^(1/p)`` and its derivative with respect to each ``x_k``."""
        x = np.maximum(x, 1e-15)
        norm = float(np.mean(x**self.p) ** (1.0 / self.p))
        return norm, x ** (self.p - 1.0) * norm ** (1.0 - self.p) / len(x)

    def responses(
        self, modes: Sequence[TargetMode], design: DesignState
    ) -> Responses:
        n_dof = len(modes[0].phi_full)
        n_modes = len(modes)
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, n_modes, n_dof))
        dlam = np.zeros((n_resp, n_modes))
        dxbar = np.zeros((n_resp, len(design.xbar)))
        first = self.eta_ref is None
        if first:
            self.eta_ref, self.ratio_ref = [], []

        obj = mismatch = zone_short = 0.0
        shape_ratio = var_ratio = sign_agree = eta_ratio = 0.0
        worst_sign, worst_ratio = 1.0, 0.0
        for s, mode in enumerate(modes):
            sel, ref, w = mode.selection, mode.reference, mode.weight
            phi = mode.phi_full
            pieces, zone, trans = self._layout(sel, n_dof)

            # Per-piece band ratio r_k and sign agreement c_k, with their
            # gradients with respect to phi.
            # Overall orientation: which side moves which way, judged on the
            # whole surround, so a piece cannot agree with itself alone.
            sigma = np.sign(sum(side @ phi[sur] for _, sur, side in pieces)) or 1.0
            ratio, d_ratio, agree, d_agree = [], [], [], []
            for band, sur, side in pieces:
                a = float(phi[band] @ phi[band]) / len(band)
                b = float(phi[sur] @ phi[sur]) / len(sur)
                ratio.append(a / b)
                g = np.zeros(n_dof)
                g[band] = 2.0 * phi[band] / len(band) / b
                g[sur] -= a / b**2 * 2.0 * phi[sur] / len(sur)
                d_ratio.append(g)

                q = phi[sur]
                mag = np.sqrt(q**2 + self.delta**2)
                S, A = side @ q, mag.sum()
                a_k = sigma * S / A
                agree.append(a_k * abs(a_k))
                g = np.zeros(n_dof)
                g[sur] = 2.0 * abs(a_k) * sigma * (side / A - S / A**2 * q / mag)
                d_agree.append(g)
            ratio, agree = np.array(ratio), np.array(agree)
            if not self.piecewise_ratio:
                band = np.concatenate([b for b, _, _ in pieces])
                sur = np.concatenate([c for _, c, _ in pieces])
                a = float(phi[band] @ phi[band]) / len(band)
                b = float(phi[sur] @ phi[sur]) / len(sur)
                ratio = np.array([a / b])
                g = np.zeros(n_dof)
                g[band] = 2.0 * phi[band] / len(band) / b
                g[sur] -= a / b**2 * 2.0 * phi[sur] / len(sur)
                d_ratio = [g]
            if first:
                self.ratio_ref.append(ratio.copy())
            q_ratio = ratio / self.ratio_ref[s]

            norm, weights = self._pnorm(q_ratio)
            obj += w * norm
            dphi[0, s] = w * sum(
                wk / r0 * g for wk, r0, g in zip(weights, self.ratio_ref[s], d_ratio)
            )
            norm_m, weights_m = self._pnorm(1.0 - agree)
            mismatch += w * norm_m
            dphi[1, s] = -w * sum(wk * g for wk, g in zip(weights_m, d_agree))

            # Share of the transverse motion inside the controlled zone.
            Z = float(phi[zone] @ phi[zone])
            T = float(phi[trans] @ phi[trans])
            eta = Z / T
            if first:
                self.eta_ref.append(eta)
            eta0 = self.eta_ref[s]
            zone_short += w * (self.eta_min - eta / eta0)
            g = np.zeros(n_dof)
            g[trans] = -2.0 * phi[trans] * (zone[trans] * T - Z) / (T**2 * eta0)
            dphi[2, s] = w * g

            shape_ratio += w * AVERAGE.value(sel.shape, phi) / ref.avg_shape
            var_ratio += w * VARIANCE.value(sel.surround, phi) / ref.var_surround
            if self.tau is not None:
                dphi[3, s] = w / ref.var_surround * VARIANCE.gradient(sel.surround, phi)
            sign_agree += w * (1.0 - norm_m)
            eta_ratio += w * eta / eta0
            worst_sign = min(worst_sign, float(agree.min()))
            worst_ratio = max(worst_ratio, float(q_ratio.max()))

        values[0] = obj
        values[1] = mismatch - self.kappa
        values[2] = zone_short
        if self.tau is not None:
            values[3] = var_ratio - self.tau
        if self.vstar is not None:
            values[-1], dxbar[-1] = _volume_response(design, self.vstar)

        diagnostics = {
            "obj": obj,
            "band_ratio": obj,
            "sign_agreement": sign_agree,
            "worst_sign_agreement": worst_sign,
            "worst_band_ratio": worst_ratio,
            "zone_energy_ratio": eta_ratio,
            # The paper's indicators, for plots and comparison with Eq. (15) runs.
            "avg_shape_ratio": shape_ratio,
            "avg_surround_ratio": shape_ratio / obj if obj else np.inf,
            "var_surround_ratio": var_ratio,
            "volume_fraction": design.volume_fraction,
        }
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values,
            dphi=dphi,
            dlam=dlam,
            dxbar=dxbar,
            diagnostics=diagnostics,
        )
